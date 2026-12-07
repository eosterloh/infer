// Fused Mamba-2 selective scan (prefill + decode) and single-step causal conv1d.
//
// The readable PyTorch version walks the sequence in Python and materializes
// [B, H, D, N] temporaries for dA, dB and dBx at every step — on a 30B hybrid
// that is hundreds of megabytes of traffic and tens of thousands of launches
// per prefill. Here the recurrent state lives in registers for the whole
// sequence, so it is read and written exactly once no matter how long the
// sequence is, and dA collapses to the scalar it actually is.
#include "common.cuh"

namespace infer {
namespace {

constexpr int kScanWarps = 8;
constexpr int kScanThreads = kScanWarps * kWarpSize;

__device__ __forceinline__ float softplus(float x) {
  // log1p(exp(x)) with the standard large-x shortcut.
  return x > 20.0f ? x : log1pf(expf(x));
}

// Read one per-head parameter (A_log, D, dt_bias) without forcing a host-side
// .float() cast kernel + allocation on every layer of every decode token.
// code: 0 = float32, 1 = bfloat16, 2 = float16.
__device__ __forceinline__ float load_head_param(const void* ptr, int idx, int code) {
  if (code == 0) {
    return reinterpret_cast<const float*>(ptr)[idx];
  }
  if (code == 1) {
    return static_cast<float>(reinterpret_cast<const at::BFloat16*>(ptr)[idx]);
  }
  return static_cast<float>(reinterpret_cast<const at::Half*>(ptr)[idx]);
}

inline int param_dtype_code(const at::Tensor& t) {
  if (t.scalar_type() == at::kFloat) return 0;
  if (t.scalar_type() == at::kBFloat16) return 1;
  if (t.scalar_type() == at::kHalf) return 2;
  TORCH_CHECK(false, "mamba2_scan: head parameter must be fp32, bf16, or fp16");
}

// kDPerWarp = head_dim / 8 and kNPerLane = state_size / 32 are compile time so
// the state array stays in registers instead of spilling to local memory.
// When kNPerLane == 4 (state_size == 128, Nemotron-3 Nano & Super), each lane
// owns four contiguous state slots and moves them with 128-bit float4 loads/stores.
template <typename scalar_t, int kDPerWarp, int kNPerLane>
__global__ void mamba2_scan_kernel(
    const scalar_t* __restrict__ x,      // [B, S, H, D]
    const scalar_t* __restrict__ dt_raw,  // [B, S, H]
    const void* __restrict__ dt_bias,     // [H]
    const void* __restrict__ a_log,       // [H]
    const scalar_t* __restrict__ b_mat,   // [B, S, G, N]
    const scalar_t* __restrict__ c_mat,   // [B, S, G, N]
    const void* __restrict__ d_skip,      // [H]
    int dt_bias_code,
    int a_log_code,
    int d_skip_code,
    float* __restrict__ state,            // [B, H, D, N]
    scalar_t* __restrict__ y,             // [B, S, H, D]
    int seq,
    int n_heads,
    int head_dim,
    int n_groups,
    int state_size,
    bool has_state,
    float dt_lo,
    float dt_hi) {
  const int head = blockIdx.x;
  const int batch = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int group = head / (n_heads / n_groups);

  extern __shared__ float smem[];
  float* s_b = smem;                       // [state_size]
  float* s_c = smem + state_size;          // [state_size]
  float* s_x = smem + 2 * state_size;      // [head_dim]

  const int64_t state_base =
      ((static_cast<int64_t>(batch) * n_heads + head) * head_dim) * state_size;

  float acc[kDPerWarp * kNPerLane];
#pragma unroll
  for (int r = 0; r < kDPerWarp * kNPerLane; ++r) {
    acc[r] = 0.0f;
  }
  if (has_state) {
#pragma unroll
    for (int i = 0; i < kDPerWarp; ++i) {
      const int d = warp + i * kScanWarps;
      if constexpr (kNPerLane == 4) {
        const float4 st4 = *reinterpret_cast<const float4*>(
            state + state_base + static_cast<int64_t>(d) * state_size + lane * 4);
        acc[i * 4 + 0] = st4.x;
        acc[i * 4 + 1] = st4.y;
        acc[i * 4 + 2] = st4.z;
        acc[i * 4 + 3] = st4.w;
      } else {
#pragma unroll
        for (int j = 0; j < kNPerLane; ++j) {
          const int n = lane + j * kWarpSize;
          acc[i * kNPerLane + j] =
              state[state_base + static_cast<int64_t>(d) * state_size + n];
        }
      }
    }
  }

  const float a_head = -expf(load_head_param(a_log, head, a_log_code));
  const float d_head = load_head_param(d_skip, head, d_skip_code);
  const float dt_b_head = load_head_param(dt_bias, head, dt_bias_code);

  for (int t = 0; t < seq; ++t) {
    const int64_t bc_off =
        ((static_cast<int64_t>(batch) * seq + t) * n_groups + group) * state_size;
    const int64_t x_off =
        ((static_cast<int64_t>(batch) * seq + t) * n_heads + head) * head_dim;
    for (int i = threadIdx.x; i < state_size; i += kScanThreads) {
      s_b[i] = static_cast<float>(b_mat[bc_off + i]);
      s_c[i] = static_cast<float>(c_mat[bc_off + i]);
    }
    for (int i = threadIdx.x; i < head_dim; i += kScanThreads) {
      s_x[i] = static_cast<float>(x[x_off + i]);
    }
    __syncthreads();

    float dt = static_cast<float>(dt_raw[(static_cast<int64_t>(batch) * seq + t) * n_heads + head]);
    dt = softplus(dt + dt_b_head);
    dt = fminf(fmaxf(dt, dt_lo), dt_hi);
    // dA depends on the head and the step only; the elementwise expansion the
    // reference builds is [B, H, D, N] of one repeated value.
    const float da = expf(dt * a_head);

    if constexpr (kNPerLane == 4) {
      const float4 bv = *reinterpret_cast<const float4*>(s_b + lane * 4);
      const float4 cv = *reinterpret_cast<const float4*>(s_c + lane * 4);
#pragma unroll
      for (int i = 0; i < kDPerWarp; ++i) {
        const int d = warp + i * kScanWarps;
        const float xv = s_x[d];
        const float dbx = dt * xv;
        const int base = i * 4;
        acc[base + 0] = fmaf(acc[base + 0], da, dbx * bv.x);
        acc[base + 1] = fmaf(acc[base + 1], da, dbx * bv.y);
        acc[base + 2] = fmaf(acc[base + 2], da, dbx * bv.z);
        acc[base + 3] = fmaf(acc[base + 3], da, dbx * bv.w);
        float partial = acc[base + 0] * cv.x + acc[base + 1] * cv.y +
                        acc[base + 2] * cv.z + acc[base + 3] * cv.w;
        partial = warp_reduce_sum(partial);
        if (lane == 0) {
          y[x_off + d] = static_cast<scalar_t>(partial + xv * d_head);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kDPerWarp; ++i) {
        const int d = warp + i * kScanWarps;
        const float xv = s_x[d];
        const float dbx = dt * xv;
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < kNPerLane; ++j) {
          const int n = lane + j * kWarpSize;
          const int r = i * kNPerLane + j;
          acc[r] = fmaf(acc[r], da, dbx * s_b[n]);
          partial = fmaf(acc[r], s_c[n], partial);
        }
        partial = warp_reduce_sum(partial);
        if (lane == 0) {
          y[x_off + d] = static_cast<scalar_t>(partial + xv * d_head);
        }
      }
    }
    if (t + 1 < seq) {
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < kDPerWarp; ++i) {
    const int d = warp + i * kScanWarps;
    if constexpr (kNPerLane == 4) {
      const float4 st4 = make_float4(
          acc[i * 4 + 0], acc[i * 4 + 1], acc[i * 4 + 2], acc[i * 4 + 3]);
      *reinterpret_cast<float4*>(
          state + state_base + static_cast<int64_t>(d) * state_size + lane * 4) = st4;
    } else {
#pragma unroll
      for (int j = 0; j < kNPerLane; ++j) {
        const int n = lane + j * kWarpSize;
        state[state_base + static_cast<int64_t>(d) * state_size + n] = acc[i * kNPerLane + j];
      }
    }
  }
}

// Single-token depthwise causal conv1d update: shifts conv_state[b, c, :] left
// by 1 in place, inserts x[b, c], applies the K-tap FIR + optional bias +
// optional SiLU in fp32 registers. Replaces 6-7 PyTorch launches per recurrent
// layer per decode token while keeping conv_state's address stable for graphs.
template <typename scalar_t>
__global__ void causal_conv1d_step_kernel(
    const scalar_t* __restrict__ x,          // [B, C]
    scalar_t* __restrict__ conv_state,       // [B, C, K]
    const scalar_t* __restrict__ weight,     // [C, K]
    const scalar_t* __restrict__ bias,       // [C] or null
    scalar_t* __restrict__ out,              // [B, C]
    int channels,
    int kernel_size,
    int64_t total,
    bool apply_silu) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       idx < total; idx += stride) {
    const int c = static_cast<int>(idx % channels);
    scalar_t* st = conv_state + idx * kernel_size;
    const scalar_t* w = weight + static_cast<int64_t>(c) * kernel_size;
    float acc = bias ? static_cast<float>(bias[c]) : 0.0f;
    for (int k = 0; k < kernel_size - 1; ++k) {
      const scalar_t v = st[k + 1];
      st[k] = v;
      acc = fmaf(static_cast<float>(v), static_cast<float>(w[k]), acc);
    }
    const scalar_t x_new = x[idx];
    st[kernel_size - 1] = x_new;
    acc = fmaf(static_cast<float>(x_new), static_cast<float>(w[kernel_size - 1]), acc);
    if (apply_silu) {
      acc = silu(acc);
    }
    out[idx] = static_cast<scalar_t>(acc);
  }
}

template <typename scalar_t>
void launch_scan(
    const at::Tensor& x,
    const at::Tensor& dt_raw,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    const at::Tensor& b_mat,
    const at::Tensor& c_mat,
    const at::Tensor& d_skip,
    int dt_bias_code,
    int a_log_code,
    int d_skip_code,
    at::Tensor& state,
    at::Tensor& y,
    int seq,
    int n_heads,
    int head_dim,
    int n_groups,
    int state_size,
    bool has_state,
    float dt_lo,
    float dt_hi) {
  const dim3 blocks(static_cast<unsigned>(n_heads), static_cast<unsigned>(x.size(0)));
  const size_t shared = (2 * state_size + head_dim) * sizeof(float);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int d_per_warp = head_dim / kScanWarps;
  const int n_per_lane = state_size / kWarpSize;

#define INFER_SCAN_LAUNCH(D_PER_WARP, N_PER_LANE)                             \
  mamba2_scan_kernel<scalar_t, D_PER_WARP, N_PER_LANE>                        \
      <<<blocks, kScanThreads, shared, stream>>>(                             \
          x.data_ptr<scalar_t>(), dt_raw.data_ptr<scalar_t>(),                \
          dt_bias.data_ptr(), a_log.data_ptr(),                               \
          b_mat.data_ptr<scalar_t>(), c_mat.data_ptr<scalar_t>(),             \
          d_skip.data_ptr(), dt_bias_code, a_log_code, d_skip_code,           \
          state.data_ptr<float>(), y.data_ptr<scalar_t>(), seq, n_heads,      \
          head_dim, n_groups, state_size, has_state, dt_lo, dt_hi);
#define INFER_SCAN_CASE(D_PER_WARP, N_PER_LANE)         \
  if (d_per_warp == (D_PER_WARP) && n_per_lane == (N_PER_LANE)) { \
    INFER_SCAN_LAUNCH(D_PER_WARP, N_PER_LANE)           \
    return;                                             \
  }

  // head_dim 8..128 by state_size 32/64/128, capped at 64 registers of state.
  INFER_SCAN_CASE(1, 1)
  INFER_SCAN_CASE(1, 2)
  INFER_SCAN_CASE(1, 4)
  INFER_SCAN_CASE(2, 1)
  INFER_SCAN_CASE(2, 2)
  INFER_SCAN_CASE(2, 4)
  INFER_SCAN_CASE(4, 1)
  INFER_SCAN_CASE(4, 2)
  INFER_SCAN_CASE(4, 4)
  INFER_SCAN_CASE(8, 1)
  INFER_SCAN_CASE(8, 2)
  INFER_SCAN_CASE(8, 4)
  INFER_SCAN_CASE(16, 1)
  INFER_SCAN_CASE(16, 2)
  INFER_SCAN_CASE(16, 4)
#undef INFER_SCAN_CASE
#undef INFER_SCAN_LAUNCH
  TORCH_CHECK(
      false, "mamba2_scan: unsupported head_dim ", head_dim, " / state_size ", state_size);
}

}  // namespace

at::Tensor mamba2_scan_cuda(
    const at::Tensor& x,
    const at::Tensor& dt_raw,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    const at::Tensor& b_mat,
    const at::Tensor& c_mat,
    const at::Tensor& d_skip,
    at::Tensor state,
    bool has_state,
    double dt_lo,
    double dt_hi) {
  TORCH_CHECK(x.is_cuda(), "mamba2_scan expects CUDA tensors");
  TORCH_CHECK(x.dim() == 4, "x must be [B, S, H, D]");
  TORCH_CHECK(b_mat.dim() == 4 && c_mat.dim() == 4, "B/C must be [B, S, G, N]");
  TORCH_CHECK(state.dim() == 4 && state.scalar_type() == at::kFloat, "state must be fp32 [B,H,D,N]");
  TORCH_CHECK(x.is_contiguous() && b_mat.is_contiguous() && c_mat.is_contiguous(),
              "mamba2_scan needs contiguous inputs");
  TORCH_CHECK(state.is_contiguous(), "state must be contiguous");

  const at::cuda::OptionalCUDAGuard guard(at::device_of(x));
  const int batch = static_cast<int>(x.size(0));
  const int seq = static_cast<int>(x.size(1));
  const int n_heads = static_cast<int>(x.size(2));
  const int head_dim = static_cast<int>(x.size(3));
  const int n_groups = static_cast<int>(b_mat.size(2));
  const int state_size = static_cast<int>(b_mat.size(3));
  TORCH_CHECK(head_dim % kScanWarps == 0, "head_dim must be a multiple of 8");
  TORCH_CHECK(state_size % kWarpSize == 0, "state_size must be a multiple of 32");
  TORCH_CHECK(n_heads % n_groups == 0, "heads must divide evenly into groups");
  // The state offset is built from x and b_mat, so a state of any other shape
  // is written past its end.
  TORCH_CHECK(
      state.size(0) == batch && state.size(1) == n_heads && state.size(2) == head_dim &&
          state.size(3) == state_size,
      "mamba2_scan: state must be [B, H, D, N]");
  TORCH_CHECK(
      dt_raw.numel() == static_cast<int64_t>(batch) * seq * n_heads,
      "mamba2_scan: dt_raw must be [B, S, H]");
  TORCH_CHECK(
      dt_bias.numel() == n_heads && a_log.numel() == n_heads && d_skip.numel() == n_heads,
      "mamba2_scan: dt_bias, a_log and d_skip are indexed per head");
  auto dt_b = dt_bias.contiguous();
  auto a_l = a_log.contiguous();
  auto d_s = d_skip.contiguous();
  const int dt_b_code = param_dtype_code(dt_b);
  const int a_l_code = param_dtype_code(a_l);
  const int d_s_code = param_dtype_code(d_s);

  auto y = at::empty_like(x);
  if (x.scalar_type() == at::kBFloat16) {
    launch_scan<at::BFloat16>(
        x, dt_raw, dt_b, a_l, b_mat, c_mat, d_s, dt_b_code, a_l_code, d_s_code,
        state, y, seq, n_heads, head_dim, n_groups, state_size, has_state,
        static_cast<float>(dt_lo), static_cast<float>(dt_hi));
  } else if (x.scalar_type() == at::kFloat) {
    launch_scan<float>(
        x, dt_raw, dt_b, a_l, b_mat, c_mat, d_s, dt_b_code, a_l_code, d_s_code,
        state, y, seq, n_heads, head_dim, n_groups, state_size, has_state,
        static_cast<float>(dt_lo), static_cast<float>(dt_hi));
  } else if (x.scalar_type() == at::kHalf) {
    launch_scan<at::Half>(
        x, dt_raw, dt_b, a_l, b_mat, c_mat, d_s, dt_b_code, a_l_code, d_s_code,
        state, y, seq, n_heads, head_dim, n_groups, state_size, has_state,
        static_cast<float>(dt_lo), static_cast<float>(dt_hi));
  } else {
    TORCH_CHECK(false, "mamba2_scan supports bf16, fp16 and fp32");
  }
  AT_CUDA_CHECK(cudaGetLastError());
  return y;
}

at::Tensor causal_conv1d_step_cuda(
    const at::Tensor& x,
    at::Tensor conv_state,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    bool apply_silu) {
  TORCH_CHECK(x.is_cuda() && conv_state.is_cuda() && weight.is_cuda(),
              "causal_conv1d_step expects CUDA tensors");
  TORCH_CHECK(x.dim() == 2, "causal_conv1d_step expects x [B, C]");
  TORCH_CHECK(conv_state.dim() == 3 && conv_state.is_contiguous(),
              "causal_conv1d_step expects contiguous conv_state [B, C, K]");
  const int64_t batch = x.size(0);
  const int64_t channels = x.size(1);
  const int64_t kernel_size = conv_state.size(2);
  TORCH_CHECK(kernel_size >= 1, "causal_conv1d_step needs kernel_size >= 1");
  TORCH_CHECK(conv_state.size(0) == batch && conv_state.size(1) == channels,
              "causal_conv1d_step conv_state shape mismatch");
  TORCH_CHECK(x.scalar_type() == conv_state.scalar_type() &&
                  weight.scalar_type() == x.scalar_type(),
              "causal_conv1d_step dtype mismatch");
  TORCH_CHECK(weight.numel() == channels * kernel_size,
              "causal_conv1d_step weight must have C * K elements");

  const at::cuda::OptionalCUDAGuard guard(at::device_of(x));
  auto xc = x.contiguous();
  auto wc = weight.contiguous().view({channels, kernel_size});
  at::Tensor bc;
  const bool has_bias = bias.has_value() && bias->defined();
  if (has_bias) {
    TORCH_CHECK(bias->numel() == channels && bias->scalar_type() == x.scalar_type(),
                "causal_conv1d_step bias mismatch");
    bc = bias->contiguous().view({channels});
  }
  auto out = at::empty({batch, channels}, xc.options());
  const int64_t total = batch * channels;
  if (total == 0) {
    return out;
  }
  const int threads = 256;
  const int64_t needed = (total + threads - 1) / threads;
  const int blocks = static_cast<int>(needed < 8192 ? needed : 8192);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_SWITCH(
      xc.scalar_type(),
      "causal_conv1d_step_cuda",
      AT_DISPATCH_CASE(at::kBFloat16, [&] {
        using T = at::BFloat16;
        causal_conv1d_step_kernel<T><<<blocks, threads, 0, stream>>>(
            xc.data_ptr<T>(), conv_state.data_ptr<T>(), wc.data_ptr<T>(),
            has_bias ? bc.data_ptr<T>() : nullptr, out.data_ptr<T>(),
            static_cast<int>(channels), static_cast<int>(kernel_size), total, apply_silu);
      })
      AT_DISPATCH_CASE(at::kHalf, [&] {
        using T = at::Half;
        causal_conv1d_step_kernel<T><<<blocks, threads, 0, stream>>>(
            xc.data_ptr<T>(), conv_state.data_ptr<T>(), wc.data_ptr<T>(),
            has_bias ? bc.data_ptr<T>() : nullptr, out.data_ptr<T>(),
            static_cast<int>(channels), static_cast<int>(kernel_size), total, apply_silu);
      })
      AT_DISPATCH_CASE(at::kFloat, [&] {
        using T = float;
        causal_conv1d_step_kernel<T><<<blocks, threads, 0, stream>>>(
            xc.data_ptr<T>(), conv_state.data_ptr<T>(), wc.data_ptr<T>(),
            has_bias ? bc.data_ptr<T>() : nullptr, out.data_ptr<T>(),
            static_cast<int>(channels), static_cast<int>(kernel_size), total, apply_silu);
      }));
  AT_CUDA_CHECK(cudaGetLastError());
  return out;
}

}  // namespace infer
