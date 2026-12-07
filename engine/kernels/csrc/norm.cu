// RMSNorm variants. One pass over the row, fp32 accumulation, 16-byte loads.
#include "common.cuh"

namespace infer {

// x is kept in registers between the reduce and the scale so the row is read
// from global memory exactly once.
template <typename T, int VEC, int MAX_VEC_PER_THREAD>
__global__ void rms_norm_cached_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int hidden,
    float eps,
    float weight_offset) {
  using V = Vec<T, VEC>;
  const int64_t row = blockIdx.x;
  const int vectors = hidden / VEC;
  const V* __restrict__ xv = reinterpret_cast<const V*>(x + row * hidden);
  const V* __restrict__ wv = reinterpret_cast<const V*>(weight);
  V* __restrict__ ov = reinterpret_cast<V*>(out + row * hidden);

  V cached[MAX_VEC_PER_THREAD];
  float acc = 0.0f;
  int slot = 0;
  for (int i = threadIdx.x; i < vectors; i += blockDim.x, ++slot) {
    V value = xv[i];
    cached[slot] = value;
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float f = static_cast<float>(value.v[j]);
      acc += f * f;
    }
  }
  const float inv = rsqrtf(block_reduce_sum(acc) / static_cast<float>(hidden) + eps);
  slot = 0;
  for (int i = threadIdx.x; i < vectors; i += blockDim.x, ++slot) {
    V value = cached[slot];
    const V w = wv[i];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float scaled = static_cast<float>(value.v[j]) * inv;
      value.v[j] = static_cast<T>(scaled * (static_cast<float>(w.v[j]) + weight_offset));
    }
    ov[i] = value;
  }
}

// Fallback for rows too wide to cache in registers, and for hidden sizes that
// are not a multiple of the vector width.
template <typename T>
__global__ void rms_norm_scalar_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int hidden,
    float eps,
    float weight_offset) {
  const int64_t row = blockIdx.x;
  const T* __restrict__ row_x = x + row * hidden;
  T* __restrict__ row_o = out + row * hidden;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float f = static_cast<float>(row_x[i]);
    acc += f * f;
  }
  const float inv = rsqrtf(block_reduce_sum(acc) / static_cast<float>(hidden) + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float w = static_cast<float>(weight[i]) + weight_offset;
    row_o[i] = static_cast<T>(static_cast<float>(row_x[i]) * inv * w);
  }
}

// residual += x ; x = rms_norm(residual) * weight. Saves a full read/write of
// the hidden state per block compared with add-then-norm.
template <typename T, int VEC, int MAX_VEC_PER_THREAD>
__global__ void fused_add_rms_norm_kernel(
    T* __restrict__ x,
    T* __restrict__ residual,
    const T* __restrict__ weight,
    int hidden,
    float eps,
    float weight_offset) {
  using V = Vec<T, VEC>;
  const int64_t row = blockIdx.x;
  const int vectors = hidden / VEC;
  V* __restrict__ xv = reinterpret_cast<V*>(x + row * hidden);
  V* __restrict__ rv = reinterpret_cast<V*>(residual + row * hidden);
  const V* __restrict__ wv = reinterpret_cast<const V*>(weight);

  V cached[MAX_VEC_PER_THREAD];
  float acc = 0.0f;
  int slot = 0;
  for (int i = threadIdx.x; i < vectors; i += blockDim.x, ++slot) {
    V value = xv[i];
    const V res = rv[i];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      value.v[j] = static_cast<T>(
          static_cast<float>(value.v[j]) + static_cast<float>(res.v[j]));
      // Square what was stored, not the fp32 sum behind it. The residual is a
      // BF16 tensor either way, so norming the wider value would put this kernel
      // a fraction of an ulp off its own definition in every layer of every
      // model — the sort of standing difference that makes a later numerical bug
      // hard to bisect. Rounding first costs a register move.
      const float kept = static_cast<float>(value.v[j]);
      acc += kept * kept;
    }
    cached[slot] = value;
    rv[i] = value;
  }
  const float inv = rsqrtf(block_reduce_sum(acc) / static_cast<float>(hidden) + eps);
  slot = 0;
  for (int i = threadIdx.x; i < vectors; i += blockDim.x, ++slot) {
    V value = cached[slot];
    const V w = wv[i];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float scaled = static_cast<float>(value.v[j]) * inv;
      value.v[j] = static_cast<T>(scaled * (static_cast<float>(w.v[j]) + weight_offset));
    }
    xv[i] = value;
  }
}

template <typename T>
__global__ void fused_add_rms_norm_scalar_kernel(
    T* __restrict__ x,
    T* __restrict__ residual,
    const T* __restrict__ weight,
    int hidden,
    float eps,
    float weight_offset) {
  const int64_t row = blockIdx.x;
  T* __restrict__ row_x = x + row * hidden;
  T* __restrict__ row_r = residual + row * hidden;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    row_r[i] = static_cast<T>(
        static_cast<float>(row_x[i]) + static_cast<float>(row_r[i]));
    const float kept = static_cast<float>(row_r[i]);
    acc += kept * kept;
  }
  const float inv = rsqrtf(block_reduce_sum(acc) / static_cast<float>(hidden) + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float w = static_cast<float>(weight[i]) + weight_offset;
    row_x[i] = static_cast<T>(static_cast<float>(row_r[i]) * inv * w);
  }
}

// The gated norm the recurrent mixers need. Mamba-2 gates before the norm
// (RMS over x * silu(gate), per group), Gated DeltaNet gates after it. Either
// way the reference builds half a dozen fp32 temporaries the width of the
// hidden state, per layer, per token.
//
// The variance is per group, but the scale is per channel: Nemotron-H's eight
// groups share one `inter`-wide norm weight, so the weight has its own group
// index. `weight_groups == 1` is the case where every group scales alike.
// Vectorized single-pass gated RMS norm: reads x and gate once with 16-byte
// loads and evaluates silu(gate) once per element, caching results in registers.
template <typename T, int VEC, int MAX_VEC_PER_THREAD, bool GATE_FIRST>
__global__ void gated_rms_norm_cached_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gate,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int group,
    int weight_groups,
    float eps) {
  using V = Vec<T, VEC>;
  const int64_t row = blockIdx.x;
  const int vectors = group / VEC;
  const V* __restrict__ xv = reinterpret_cast<const V*>(x + row * group);
  const V* __restrict__ gv = reinterpret_cast<const V*>(gate + row * group);
  const V* __restrict__ wv = reinterpret_cast<const V*>(
      weight + (weight_groups > 1 ? (row % weight_groups) * group : 0));
  V* __restrict__ ov = reinterpret_cast<V*>(out + row * group);

  float val_c[MAX_VEC_PER_THREAD][VEC];
  float g_c[MAX_VEC_PER_THREAD][VEC];
  float acc = 0.0f;
  int slot = 0;
  for (int i = threadIdx.x; i < vectors; i += blockDim.x, ++slot) {
    const V xr = xv[i];
    const V gr = gv[i];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float xf = static_cast<float>(xr.v[j]);
      const float gf = silu(static_cast<float>(gr.v[j]));
      if constexpr (GATE_FIRST) {
        const float v = xf * gf;
        val_c[slot][j] = v;
        acc = fmaf(v, v, acc);
      } else {
        val_c[slot][j] = xf;
        g_c[slot][j] = gf;
        acc = fmaf(xf, xf, acc);
      }
    }
  }
  const float inv = rsqrtf(block_reduce_sum(acc) / static_cast<float>(group) + eps);
  slot = 0;
  for (int i = threadIdx.x; i < vectors; i += blockDim.x, ++slot) {
    const V wr = wv[i];
    V out_v;
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      float y = val_c[slot][j] * inv * static_cast<float>(wr.v[j]);
      if constexpr (!GATE_FIRST) {
        y *= g_c[slot][j];
      }
      out_v.v[j] = static_cast<T>(y);
    }
    ov[i] = out_v;
  }
}

template <typename T>
__global__ void gated_rms_norm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gate,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int group,
    int weight_groups,
    float eps,
    bool gate_first) {
  const int64_t row = blockIdx.x;
  const T* __restrict__ row_x = x + row * group;
  const T* __restrict__ row_g = gate + row * group;
  const T* __restrict__ row_w =
      weight + (weight_groups > 1 ? (row % weight_groups) * group : 0);
  T* __restrict__ row_o = out + row * group;

  float acc = 0.0f;
  for (int i = threadIdx.x; i < group; i += blockDim.x) {
    float value = static_cast<float>(row_x[i]);
    if (gate_first) {
      value *= silu(static_cast<float>(row_g[i]));
    }
    acc += value * value;
  }
  const float inv = rsqrtf(block_reduce_sum(acc) / static_cast<float>(group) + eps);
  for (int i = threadIdx.x; i < group; i += blockDim.x) {
    const float g = silu(static_cast<float>(row_g[i]));
    const float w = static_cast<float>(row_w[i]);
    float value = static_cast<float>(row_x[i]);
    if (gate_first) {
      value = value * g * inv * w;
    } else {
      value = value * inv * w * g;
    }
    row_o[i] = static_cast<T>(value);
  }
}

template <typename T, int VEC>
static void launch_gated_rms_norm(
    const at::Tensor& input,
    const at::Tensor& g,
    const at::Tensor& w,
    at::Tensor& out,
    int64_t rows,
    int group,
    int weight_groups,
    float eps_f,
    bool gate_first,
    cudaStream_t stream) {
  const T* x_ptr = input.data_ptr<T>();
  const T* g_ptr = g.data_ptr<T>();
  const T* w_ptr = w.data_ptr<T>();
  T* o_ptr = out.data_ptr<T>();
  if (vectorizable(input, group, VEC) && vectorizable(g, group, VEC) &&
      vectorizable(w, group, VEC) && vectorizable(out, group, VEC)) {
    const int vectors = group / VEC;
    const int threads = threads_for(vectors);
    const int per_thread = (vectors + threads - 1) / threads;
    if (per_thread <= 2) {
      if (gate_first) {
        gated_rms_norm_cached_kernel<T, VEC, 2, true><<<rows, threads, 0, stream>>>(
            x_ptr, g_ptr, w_ptr, o_ptr, group, weight_groups, eps_f);
      } else {
        gated_rms_norm_cached_kernel<T, VEC, 2, false><<<rows, threads, 0, stream>>>(
            x_ptr, g_ptr, w_ptr, o_ptr, group, weight_groups, eps_f);
      }
      return;
    }
  }
  const int threads = threads_for(group);
  gated_rms_norm_kernel<T><<<rows, threads, 0, stream>>>(
      x_ptr, g_ptr, w_ptr, o_ptr, group, weight_groups, eps_f, gate_first);
}

at::Tensor gated_rms_norm_cuda(
    const at::Tensor& x,
    const at::Tensor& gate,
    const at::Tensor& weight,
    double eps,
    int64_t group,
    bool gate_first) {
  const at::cuda::OptionalCUDAGuard guard(at::device_of(x));
  auto input = x.contiguous();
  auto g = gate.contiguous();
  auto w = weight.contiguous().view(-1);
  TORCH_CHECK(input.sizes() == g.sizes(), "gated_rms_norm: gate shape mismatch");
  TORCH_CHECK(group > 0 && input.numel() % group == 0, "gated_rms_norm: bad group");
  TORCH_CHECK(
      w.numel() % group == 0, "gated_rms_norm: weight must be a whole number of groups");
  TORCH_CHECK(input.scalar_type() == w.scalar_type(), "gated_rms_norm: dtype mismatch");
  auto out = at::empty_like(input);
  const int64_t rows = input.numel() / group;
  const int64_t weight_groups = w.numel() / group;
  TORCH_CHECK(
      rows % weight_groups == 0, "gated_rms_norm: rows do not divide by the weight groups");
  if (rows == 0) {
    return out;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  const int grp = static_cast<int>(group);
  const int wgrps = static_cast<int>(weight_groups);
  const float eps_f = static_cast<float>(eps);
  AT_DISPATCH_SWITCH(
      input.scalar_type(),
      "gated_rms_norm_cuda",
      AT_DISPATCH_CASE(at::kBFloat16, [&] {
        launch_gated_rms_norm<at::BFloat16, 8>(
            input, g, w, out, rows, grp, wgrps, eps_f, gate_first, stream);
      })
      AT_DISPATCH_CASE(at::kHalf, [&] {
        launch_gated_rms_norm<at::Half, 8>(
            input, g, w, out, rows, grp, wgrps, eps_f, gate_first, stream);
      })
      AT_DISPATCH_CASE(at::kFloat, [&] {
        launch_gated_rms_norm<float, 4>(
            input, g, w, out, rows, grp, wgrps, eps_f, gate_first, stream);
      }));
  AT_CUDA_CHECK(cudaGetLastError());
  return out;
}

#define INFER_LAUNCH_NORM(T, VEC)                                              \
  do {                                                                         \
    const int vectors = static_cast<int>(hidden / VEC);                        \
    const int threads = threads_for(vectors);                                  \
    const int per_thread = (vectors + threads - 1) / threads;                  \
    if (per_thread <= 4) {                                                      \
      rms_norm_cached_kernel<T, VEC, 4><<<rows, threads, 0, stream>>>(         \
          x_ptr, w_ptr, o_ptr, hidden, eps_f, offset_f);                        \
    } else if (per_thread <= 16) {                                              \
      rms_norm_cached_kernel<T, VEC, 16><<<rows, threads, 0, stream>>>(        \
          x_ptr, w_ptr, o_ptr, hidden, eps_f, offset_f);                        \
    } else {                                                                    \
      rms_norm_scalar_kernel<T><<<rows, threads, 0, stream>>>(                 \
          x_ptr, w_ptr, o_ptr, hidden, eps_f, offset_f);                        \
    }                                                                           \
  } while (0)

at::Tensor rms_norm_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    double weight_offset) {
  const at::cuda::OptionalCUDAGuard guard(at::device_of(x));
  auto input = x.contiguous();
  auto w = weight.contiguous().view(-1);
  TORCH_CHECK(input.size(-1) == w.numel(), "rms_norm: weight must match hidden dim");
  TORCH_CHECK(input.scalar_type() == w.scalar_type(), "rms_norm: dtype mismatch");
  auto out = at::empty_like(input);
  const int hidden = static_cast<int>(input.size(-1));
  const int64_t rows = input.numel() / hidden;
  if (rows == 0) {
    return out;
  }
  const float eps_f = static_cast<float>(eps);
  const float offset_f = static_cast<float>(weight_offset);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_SWITCH(
      input.scalar_type(),
      "rms_norm_cuda",
      AT_DISPATCH_CASE(at::kBFloat16, [&] {
        using T = at::BFloat16;
        const T* x_ptr = input.data_ptr<T>();
        const T* w_ptr = w.data_ptr<T>();
        T* o_ptr = out.data_ptr<T>();
        if (vectorizable(input, hidden, 8) && vectorizable(w, hidden, 8)) {
          INFER_LAUNCH_NORM(T, 8);
        } else {
          rms_norm_scalar_kernel<T><<<rows, 256, 0, stream>>>(
              x_ptr, w_ptr, o_ptr, hidden, eps_f, offset_f);
        }
      })
      AT_DISPATCH_CASE(at::kHalf, [&] {
        using T = at::Half;
        const T* x_ptr = input.data_ptr<T>();
        const T* w_ptr = w.data_ptr<T>();
        T* o_ptr = out.data_ptr<T>();
        if (vectorizable(input, hidden, 8) && vectorizable(w, hidden, 8)) {
          INFER_LAUNCH_NORM(T, 8);
        } else {
          rms_norm_scalar_kernel<T><<<rows, 256, 0, stream>>>(
              x_ptr, w_ptr, o_ptr, hidden, eps_f, offset_f);
        }
      })
      AT_DISPATCH_CASE(at::kFloat, [&] {
        using T = float;
        const T* x_ptr = input.data_ptr<T>();
        const T* w_ptr = w.data_ptr<T>();
        T* o_ptr = out.data_ptr<T>();
        if (vectorizable(input, hidden, 4) && vectorizable(w, hidden, 4)) {
          INFER_LAUNCH_NORM(T, 4);
        } else {
          rms_norm_scalar_kernel<T><<<rows, 256, 0, stream>>>(
              x_ptr, w_ptr, o_ptr, hidden, eps_f, offset_f);
        }
      }));
  AT_CUDA_CHECK(cudaGetLastError());
  return out;
}

#define INFER_LAUNCH_FUSED(T, VEC)                                             \
  do {                                                                         \
    const int vectors = static_cast<int>(hidden / VEC);                        \
    const int threads = threads_for(vectors);                                  \
    const int per_thread = (vectors + threads - 1) / threads;                  \
    if (per_thread <= 4) {                                                      \
      fused_add_rms_norm_kernel<T, VEC, 4><<<rows, threads, 0, stream>>>(      \
          x_ptr, r_ptr, w_ptr, hidden, eps_f, offset_f);                        \
    } else if (per_thread <= 16) {                                              \
      fused_add_rms_norm_kernel<T, VEC, 16><<<rows, threads, 0, stream>>>(     \
          x_ptr, r_ptr, w_ptr, hidden, eps_f, offset_f);                        \
    } else {                                                                    \
      fused_add_rms_norm_scalar_kernel<T><<<rows, threads, 0, stream>>>(       \
          x_ptr, r_ptr, w_ptr, hidden, eps_f, offset_f);                        \
    }                                                                           \
  } while (0)

void fused_add_rms_norm_cuda(
    at::Tensor& x,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps,
    double weight_offset) {
  const at::cuda::OptionalCUDAGuard guard(at::device_of(x));
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous(),
              "fused_add_rms_norm needs contiguous x and residual");
  TORCH_CHECK(x.sizes() == residual.sizes(), "fused_add_rms_norm shape mismatch");
  auto w = weight.contiguous().view(-1);
  const int hidden = static_cast<int>(x.size(-1));
  TORCH_CHECK(hidden == w.numel(), "fused_add_rms_norm: weight must match hidden dim");
  const int64_t rows = x.numel() / hidden;
  if (rows == 0) {
    return;
  }
  const float eps_f = static_cast<float>(eps);
  const float offset_f = static_cast<float>(weight_offset);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_SWITCH(
      x.scalar_type(),
      "fused_add_rms_norm_cuda",
      AT_DISPATCH_CASE(at::kBFloat16, [&] {
        using T = at::BFloat16;
        T* x_ptr = x.data_ptr<T>();
        T* r_ptr = residual.data_ptr<T>();
        const T* w_ptr = w.data_ptr<T>();
        if (vectorizable(x, hidden, 8) && vectorizable(residual, hidden, 8) &&
            vectorizable(w, hidden, 8)) {
          INFER_LAUNCH_FUSED(T, 8);
        } else {
          fused_add_rms_norm_scalar_kernel<T><<<rows, 256, 0, stream>>>(
              x_ptr, r_ptr, w_ptr, hidden, eps_f, offset_f);
        }
      })
      AT_DISPATCH_CASE(at::kHalf, [&] {
        using T = at::Half;
        T* x_ptr = x.data_ptr<T>();
        T* r_ptr = residual.data_ptr<T>();
        const T* w_ptr = w.data_ptr<T>();
        if (vectorizable(x, hidden, 8) && vectorizable(residual, hidden, 8) &&
            vectorizable(w, hidden, 8)) {
          INFER_LAUNCH_FUSED(T, 8);
        } else {
          fused_add_rms_norm_scalar_kernel<T><<<rows, 256, 0, stream>>>(
              x_ptr, r_ptr, w_ptr, hidden, eps_f, offset_f);
        }
      })
      AT_DISPATCH_CASE(at::kFloat, [&] {
        using T = float;
        T* x_ptr = x.data_ptr<T>();
        T* r_ptr = residual.data_ptr<T>();
        const T* w_ptr = w.data_ptr<T>();
        if (vectorizable(x, hidden, 4) && vectorizable(residual, hidden, 4) &&
            vectorizable(w, hidden, 4)) {
          INFER_LAUNCH_FUSED(T, 4);
        } else {
          fused_add_rms_norm_scalar_kernel<T><<<rows, 256, 0, stream>>>(
              x_ptr, r_ptr, w_ptr, hidden, eps_f, offset_f);
        }
      }));
  AT_CUDA_CHECK(cudaGetLastError());
}

// residual += x, then LayerNorm of the stored residual, written back over x.
// GPT-2's add and its following LayerNorm are this pair, and each one is a
// launch that moves a single token of hidden state. One pass does both.
template <typename T>
__global__ void fused_add_layer_norm_kernel(
    T* __restrict__ x,
    T* __restrict__ residual,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    int hidden,
    float eps) {
  const int64_t row = blockIdx.x;
  T* __restrict__ row_x = x + row * hidden;
  T* __restrict__ row_r = residual + row * hidden;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    row_r[i] = static_cast<T>(
        static_cast<float>(row_x[i]) + static_cast<float>(row_r[i]));
    sum += static_cast<float>(row_r[i]);
  }
  const float mean = block_reduce_sum(sum) / static_cast<float>(hidden);

  float var = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float diff = static_cast<float>(row_r[i]) - mean;
    var += diff * diff;
  }
  const float inv = rsqrtf(block_reduce_sum(var) / static_cast<float>(hidden) + eps);

  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float centered = (static_cast<float>(row_r[i]) - mean) * inv;
    float y = centered * static_cast<float>(weight[i]);
    if (bias != nullptr) {
      y += static_cast<float>(bias[i]);
    }
    row_x[i] = static_cast<T>(y);
  }
}

void fused_add_layer_norm_cuda(
    at::Tensor& x,
    at::Tensor& residual,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    double eps) {
  const at::cuda::OptionalCUDAGuard guard(at::device_of(x));
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous(),
              "fused_add_layer_norm needs contiguous x and residual");
  TORCH_CHECK(x.sizes() == residual.sizes(), "fused_add_layer_norm shape mismatch");
  auto w = weight.contiguous().view(-1);
  const int hidden = static_cast<int>(x.size(-1));
  TORCH_CHECK(hidden == w.numel(), "fused_add_layer_norm: weight must match hidden dim");
  TORCH_CHECK(w.scalar_type() == x.scalar_type(), "fused_add_layer_norm weight dtype");
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->scalar_type() == x.scalar_type(), "fused_add_layer_norm bias dtype");
  }
  const int64_t rows = x.numel() / hidden;
  if (rows == 0) {
    return;
  }
  const float eps_f = static_cast<float>(eps);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_SWITCH(
      x.scalar_type(),
      "fused_add_layer_norm_cuda",
      AT_DISPATCH_CASE(at::kBFloat16, [&] {
        using T = at::BFloat16;
        const T* bias_ptr = nullptr;
        at::Tensor bias_c;
        if (bias.has_value() && bias->defined()) {
          TORCH_CHECK(bias->numel() == hidden, "fused_add_layer_norm bias size");
          bias_c = bias->contiguous().view(-1);
          bias_ptr = bias_c.data_ptr<T>();
        }
        fused_add_layer_norm_kernel<T><<<rows, 256, 0, stream>>>(
            x.data_ptr<T>(), residual.data_ptr<T>(), w.data_ptr<T>(), bias_ptr, hidden, eps_f);
      })
      AT_DISPATCH_CASE(at::kHalf, [&] {
        using T = at::Half;
        const T* bias_ptr = nullptr;
        at::Tensor bias_c;
        if (bias.has_value() && bias->defined()) {
          TORCH_CHECK(bias->numel() == hidden, "fused_add_layer_norm bias size");
          bias_c = bias->contiguous().view(-1);
          bias_ptr = bias_c.data_ptr<T>();
        }
        fused_add_layer_norm_kernel<T><<<rows, 256, 0, stream>>>(
            x.data_ptr<T>(), residual.data_ptr<T>(), w.data_ptr<T>(), bias_ptr, hidden, eps_f);
      })
      AT_DISPATCH_CASE(at::kFloat, [&] {
        using T = float;
        const T* bias_ptr = nullptr;
        at::Tensor bias_c;
        if (bias.has_value() && bias->defined()) {
          TORCH_CHECK(bias->numel() == hidden, "fused_add_layer_norm bias size");
          bias_c = bias->contiguous().view(-1);
          bias_ptr = bias_c.data_ptr<T>();
        }
        fused_add_layer_norm_kernel<T><<<rows, 256, 0, stream>>>(
            x.data_ptr<T>(), residual.data_ptr<T>(), w.data_ptr<T>(), bias_ptr, hidden, eps_f);
      }));
  AT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace infer
