"""Pixel USB worker client, ADB device discovery, thermal watchdog, and worker pool.

Enables Android phones connected to DGX Spark over USB (via ``adb forward`` TCP
tunnels) to contribute to ``infer`` as:
  1. Speculative draft workers speaking the ``pixel-draft-server`` line protocol.
  2. Off-GPU HTTP workers for ``/v1/embeddings`` and lightweight helper completions
     that bypass ``SingleGpuScheduler`` while GB10 runs the primary model.

Safety: enforces a battery-temperature ceiling (default 45.0 C) with hysteresis so
phone workers automatically pause and fall back to Spark before getting hot.
"""

from __future__ import annotations

import http.client
import json
import re
import socket
import subprocess
import threading
import time
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


DEFAULT_MAX_BATTERY_TEMP_C = 45.0
DEFAULT_RESUME_BATTERY_TEMP_C = 41.0


@dataclass(frozen=True)
class PixelDevice:
    """One device line parsed from ``adb devices -l``."""

    serial: str
    state: str  # "device" | "unauthorized" | "offline" | "no permissions" | ...
    product: str | None = None
    model: str | None = None
    device: str | None = None
    transport_id: str | None = None
    usb: str | None = None

    @property
    def ready(self) -> bool:
        return self.state == "device"


def parse_adb_devices(output: str) -> list[PixelDevice]:
    """Parse stdout of ``adb devices -l`` into structured ``PixelDevice`` rows."""
    devices: list[PixelDevice] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("List of devices") or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial = parts[0]
        # Handle "no permissions (...)" which spans multiple tokens
        if parts[1] == "no" and len(parts) >= 3 and parts[2] == "permissions":
            state = "no permissions"
            kv_tokens = parts[3:]
        else:
            state = parts[1]
            kv_tokens = parts[2:]
        kv: dict[str, str] = {}
        for tok in kv_tokens:
            if ":" in tok:
                k, v = tok.split(":", 1)
                kv[k] = v
        devices.append(
            PixelDevice(
                serial=serial,
                state=state,
                product=kv.get("product"),
                model=kv.get("model"),
                device=kv.get("device"),
                transport_id=kv.get("transport_id"),
                usb=kv.get("usb"),
            )
        )
    return devices


def discover_adb_devices(adb_bin: str = "adb", *, timeout: float = 5.0) -> list[PixelDevice]:
    """Run ``adb devices -l`` and return all attached devices."""
    proc = subprocess.run(
        [adb_bin, "devices", "-l"],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return parse_adb_devices(proc.stdout)


_BATT_TEMP_RE = re.compile(r"^\s*temperature\s*:\s*(-?\d+)\s*$", re.MULTILINE)
_BATT_LEVEL_RE = re.compile(r"^\s*level\s*:\s*(\d+)\s*$", re.MULTILINE)


def parse_dumpsys_battery(output: str) -> tuple[float | None, int | None]:
    """Extract (battery_temp_c, battery_level_pct) from ``dumpsys battery`` output."""
    temp_c: float | None = None
    level: int | None = None
    m_temp = _BATT_TEMP_RE.search(output)
    if m_temp:
        # Android reports battery temperature in tenths of a degree C (e.g. 325 -> 32.5 C)
        temp_c = int(m_temp.group(1)) / 10.0
    m_level = _BATT_LEVEL_RE.search(output)
    if m_level:
        level = int(m_level.group(1))
    return temp_c, level


def read_adb_battery(
    serial: str,
    *,
    adb_bin: str = "adb",
    timeout: float = 3.0,
) -> tuple[float | None, int | None]:
    """Query battery temperature (C) and level (%) over ADB for one phone."""
    try:
        proc = subprocess.run(
            [adb_bin, "-s", serial, "shell", "dumpsys", "battery"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    if proc.returncode != 0:
        return None, None
    return parse_dumpsys_battery(proc.stdout)


class ThermalGuard:
    """Hysteresis thermal watchdog for a single phone worker.

    Pauses the worker once ``temp_c >= max_temp_c`` (default 45.0 C) and only
    resumes after cooling below ``resume_temp_c`` (default 41.0 C).
    """

    def __init__(
        self,
        *,
        max_temp_c: float = DEFAULT_MAX_BATTERY_TEMP_C,
        resume_temp_c: float | None = None,
        on_overheat: Callable[[float], None] | None = None,
    ) -> None:
        self.max_temp_c = float(max_temp_c)
        self.resume_temp_c = (
            float(resume_temp_c)
            if resume_temp_c is not None
            else max(25.0, self.max_temp_c - 4.0)
        )
        self._on_overheat = on_overheat
        self._lock = threading.Lock()
        self.paused = False
        self.last_temp_c: float | None = None
        self.peak_temp_c: float | None = None
        self.pause_count = 0

    def update(self, temp_c: float | None) -> bool:
        """Record a temperature reading and return True if safe to run."""
        if temp_c is None or temp_c < -50.0:
            return not self.paused
        trigger_cb = False
        with self._lock:
            self.last_temp_c = float(temp_c)
            if self.peak_temp_c is None or temp_c > self.peak_temp_c:
                self.peak_temp_c = float(temp_c)
            if not self.paused and temp_c >= self.max_temp_c:
                self.paused = True
                self.pause_count += 1
                trigger_cb = True
            elif self.paused and temp_c <= self.resume_temp_c:
                self.paused = False
            safe = not self.paused
        if trigger_cb and self._on_overheat is not None:
            try:
                self._on_overheat(float(temp_c))
            except Exception:
                pass
        return safe

    @property
    def is_safe(self) -> bool:
        with self._lock:
            return not self.paused

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "paused": self.paused,
                "last_temp_c": self.last_temp_c,
                "peak_temp_c": self.peak_temp_c,
                "max_temp_c": self.max_temp_c,
                "resume_temp_c": self.resume_temp_c,
                "pause_count": self.pause_count,
            }


class ExternalDraftProposer(Protocol):
    """Minimal draft-proposer surface consumed by external speculative decoding."""

    def reset(self, prompt_ids: Sequence[int]) -> float:
        """Prefill prompt token IDs into draft KV cache; returns server draft_ms."""
        ...

    def step(self, keep_pos: int, k: int, input_ids: Sequence[int]) -> tuple[list[int], float, float]:
        """Truncate draft KV to ``keep_pos``, feed ``input_ids``, draft ``k`` tokens.

        Returns ``(draft_token_ids, server_draft_ms, total_rtt_ms)``.
        """
        ...

    def is_available(self) -> bool:
        """Return False if thermally paused or disconnected (triggers Spark fallback)."""
        ...


class DraftWorkerError(RuntimeError):
    """Raised when communication with a ``pixel-draft-server`` fails."""


class DraftWorkerClient:
    """Persistent TCP client for ``pixel-draft-server`` over ``adb forward`` or LAN.

    Wire protocol (one UTF-8 line per request/response, TCP_NODELAY):
      - ``PING`` -> ``PONG <batt_mc>``
      - ``HEALTH`` -> ``OK model=... vocab=... n_ctx=... threads=... batt_mc=... kv_pos=...``
      - ``RESET <tok_0> ...`` -> ``OK <kv_pos> <prefill_us> <batt_mc>``
      - ``STEP <keep_pos> <k> <in_0> ...`` -> ``DRAFTS <draft_us> <batt_mc> <d_0> ...``
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout: float = 10.0,
        max_battery_temp_c: float = DEFAULT_MAX_BATTERY_TEMP_C,
        adb_serial: str | None = None,
        adb_bin: str = "adb",
        adb_poll_interval_s: float = 5.0,
        on_overheat: Callable[[float], None] | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self.adb_serial = adb_serial
        self.adb_bin = adb_bin
        self.adb_poll_interval_s = float(adb_poll_interval_s)
        self.thermal = ThermalGuard(
            max_temp_c=max_battery_temp_c,
            on_overheat=on_overheat,
        )
        self._sock: socket.socket | None = None
        self._rfile: Any = None
        self._lock = threading.Lock()
        self._last_adb_poll = 0.0
        self.last_batt_level: int | None = None
        self.total_steps = 0
        self.total_server_ms = 0.0
        self.total_rtt_ms = 0.0
        self.last_error: str | None = None

    @classmethod
    def from_endpoint(cls, endpoint: str, **kwargs: Any) -> DraftWorkerClient:
        """Parse ``host:port`` string into a ``DraftWorkerClient``."""
        raw = endpoint.strip()
        if "://" in raw:
            parsed = urllib.parse.urlsplit(raw)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or 50060
        else:
            host, sep, port_s = raw.rpartition(":")
            if not sep or not host:
                raise ValueError(f"draft worker endpoint must be host:port, got {endpoint!r}")
            port = int(port_s)
        return cls(host, port, **kwargs)

    def _connect_locked(self) -> None:
        if self._sock is not None:
            return
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        sock.settimeout(self.timeout)
        self._sock = sock
        self._rfile = sock.makefile("rb")

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._rfile is not None:
            try:
                self._rfile.close()
            except OSError:
                pass
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _maybe_poll_adb_thermal(self) -> None:
        if not self.adb_serial:
            return
        now = time.monotonic()
        if now - self._last_adb_poll < self.adb_poll_interval_s:
            return
        self._last_adb_poll = now
        temp_c, level = read_adb_battery(self.adb_serial, adb_bin=self.adb_bin)
        if level is not None:
            self.last_batt_level = level
        if temp_c is not None:
            self.thermal.update(temp_c)

    def _record_batt_mc(self, batt_mc_str: str) -> None:
        try:
            mc = int(batt_mc_str)
        except ValueError:
            return
        if mc >= 0:
            self.thermal.update(mc / 1000.0)

    def _request(self, line: str) -> tuple[str, float]:
        payload = (line + "\n").encode("ascii")
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    self._connect_locked()
                    assert self._sock is not None and self._rfile is not None
                    t0 = time.perf_counter()
                    self._sock.sendall(payload)
                    resp_bytes = self._rfile.readline()
                    rtt_ms = (time.perf_counter() - t0) * 1000.0
                    if not resp_bytes:
                        raise ConnectionError("EOF from pixel-draft-server")
                    self.last_error = None
                    return resp_bytes.decode("ascii").strip(), rtt_ms
                except (OSError, ConnectionError, UnicodeDecodeError) as exc:
                    last_exc = exc
                    self._close_locked()
                    if attempt == 1:
                        self.last_error = str(exc)
            raise DraftWorkerError(f"draft worker {self.host}:{self.port} failed: {last_exc}")

    def ping(self) -> float:
        """Measure single round-trip latency in milliseconds."""
        resp, rtt_ms = self._request("PING")
        parts = resp.split()
        if not parts or parts[0] != "PONG":
            raise DraftWorkerError(f"unexpected PING response: {resp!r}")
        if len(parts) >= 2:
            self._record_batt_mc(parts[1])
        self._maybe_poll_adb_thermal()
        return rtt_ms

    def health(self) -> dict[str, Any]:
        """Fetch server metadata and current thermal state."""
        resp, rtt_ms = self._request("HEALTH")
        parts = resp.split()
        if not parts or parts[0] != "OK":
            raise DraftWorkerError(f"unexpected HEALTH response: {resp!r}")
        info: dict[str, Any] = {"endpoint": f"{self.host}:{self.port}", "rtt_ms": round(rtt_ms, 3)}
        for tok in parts[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                if k == "batt_mc":
                    self._record_batt_mc(v)
                try:
                    info[k] = int(v)
                except ValueError:
                    info[k] = v
        self._maybe_poll_adb_thermal()
        info["thermal"] = self.thermal.snapshot()
        if self.last_batt_level is not None:
            info["battery_level_pct"] = self.last_batt_level
        return info

    def is_available(self) -> bool:
        self._maybe_poll_adb_thermal()
        return self.thermal.is_safe

    def reset(self, prompt_ids: Sequence[int]) -> float:
        if not self.is_available():
            raise DraftWorkerError("draft worker paused by thermal guard")
        ids_s = " ".join(str(int(t)) for t in prompt_ids)
        resp, _ = self._request(f"RESET {ids_s}" if ids_s else "RESET")
        parts = resp.split()
        if len(parts) < 3 or parts[0] != "OK":
            raise DraftWorkerError(f"RESET failed: {resp!r}")
        if len(parts) >= 4:
            self._record_batt_mc(parts[3])
        self._maybe_poll_adb_thermal()
        return int(parts[2]) / 1000.0

    def step(self, keep_pos: int, k: int, input_ids: Sequence[int]) -> tuple[list[int], float, float]:
        if not self.is_available():
            raise DraftWorkerError("draft worker paused by thermal guard")
        in_s = " ".join(str(int(t)) for t in input_ids)
        resp, rtt_ms = self._request(f"STEP {int(keep_pos)} {int(k)} {in_s}")
        parts = resp.split()
        if len(parts) < 4 or parts[0] != "DRAFTS":
            raise DraftWorkerError(f"STEP failed: {resp!r}")
        draft_ms = int(parts[1]) / 1000.0
        self._record_batt_mc(parts[2])
        drafts = [int(tok) for tok in parts[3:]]
        self.total_steps += 1
        self.total_server_ms += draft_ms
        self.total_rtt_ms += rtt_ms
        self._maybe_poll_adb_thermal()
        return drafts, draft_ms, rtt_ms

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "endpoint": f"{self.host}:{self.port}",
            "adb_serial": self.adb_serial,
            "available": self.thermal.is_safe,
            "thermal": self.thermal.snapshot(),
            "battery_level_pct": self.last_batt_level,
            "total_steps": self.total_steps,
            "avg_draft_ms": (
                round(self.total_server_ms / self.total_steps, 3) if self.total_steps else 0.0
            ),
            "avg_rtt_ms": (
                round(self.total_rtt_ms / self.total_steps, 3) if self.total_steps else 0.0
            ),
            "last_error": self.last_error,
        }


@dataclass
class HttpWorkerEndpoint:
    """One HTTP worker (e.g. ``llama-server`` running on a Pixel via ``adb forward``)."""

    name: str
    base_url: str
    role: str  # "helper" | "embed"
    timeout: float = 60.0
    adb_serial: str | None = None
    adb_bin: str = "adb"
    max_battery_temp_c: float = DEFAULT_MAX_BATTERY_TEMP_C
    adb_poll_interval_s: float = 5.0
    thermal: ThermalGuard = field(init=False)
    _last_adb_poll: float = field(default=0.0, init=False, repr=False)
    requests_served: int = field(default=0, init=False)
    errors: int = field(default=0, init=False)
    last_latency_ms: float | None = field(default=None, init=False)
    last_batt_level: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.thermal = ThermalGuard(max_temp_c=self.max_battery_temp_c)

    def _parsed(self) -> tuple[str, int, str]:
        u = urllib.parse.urlsplit(self.base_url)
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if u.scheme == "https" else 80)
        return host, port, u.path.rstrip("/")

    def is_safe(self) -> bool:
        if self.adb_serial:
            now = time.monotonic()
            if now - self._last_adb_poll >= self.adb_poll_interval_s:
                self._last_adb_poll = now
                temp_c, level = read_adb_battery(self.adb_serial, adb_bin=self.adb_bin)
                if level is not None:
                    self.last_batt_level = level
                if temp_c is not None:
                    self.thermal.update(temp_c)
        return self.thermal.is_safe

    def post_json(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not self.is_safe():
            raise RuntimeError(f"worker '{self.name}' thermally paused")
        host, port, prefix = self._parsed()
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
        t0 = time.perf_counter()
        try:
            conn.request(
                "POST",
                f"{prefix}{path}",
                body=payload,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            resp = conn.getresponse()
            raw = resp.read()
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            self.requests_served += 1
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
            return resp.status, parsed
        except Exception:
            self.errors += 1
            raise
        finally:
            conn.close()

    def probe_health(self) -> bool:
        host, port, prefix = self._parsed()
        conn = http.client.HTTPConnection(host, port, timeout=2.0)
        try:
            conn.request("GET", f"{prefix}/health")
            resp = conn.getresponse()
            resp.read()
            return 200 <= resp.status < 300
        except OSError:
            return False
        finally:
            conn.close()

    def snapshot(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "base_url": self.base_url,
            "adb_serial": self.adb_serial,
            "safe": self.is_safe(),
            "thermal": self.thermal.snapshot(),
            "battery_level_pct": self.last_batt_level,
            "requests_served": self.requests_served,
            "errors": self.errors,
            "last_latency_ms": (
                round(self.last_latency_ms, 2) if self.last_latency_ms is not None else None
            ),
        }


class WorkerPool:
    """Registry of off-GPU helper and embedding workers for ``engine.serve``."""

    def __init__(
        self,
        *,
        helpers: Sequence[HttpWorkerEndpoint] = (),
        embedders: Sequence[HttpWorkerEndpoint] = (),
        draft_worker: DraftWorkerClient | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.helpers: dict[str, list[HttpWorkerEndpoint]] = {}
        for w in helpers:
            self.helpers.setdefault(w.name, []).append(w)
        self.embedders: list[HttpWorkerEndpoint] = list(embedders)
        self.draft_worker = draft_worker
        self._rr_embed = 0
        self._rr_helper: dict[str, int] = {}

    @property
    def helper_model_ids(self) -> list[str]:
        return list(self.helpers.keys())

    def has_helper(self, model_id: str) -> bool:
        return model_id in self.helpers

    def pick_helper(self, model_id: str) -> HttpWorkerEndpoint | None:
        candidates = self.helpers.get(model_id)
        if not candidates:
            return None
        with self._lock:
            start = self._rr_helper.get(model_id, 0)
            for offset in range(len(candidates)):
                idx = (start + offset) % len(candidates)
                worker = candidates[idx]
                if worker.is_safe():
                    self._rr_helper[model_id] = (idx + 1) % len(candidates)
                    return worker
        return None

    def pick_embedder(self) -> HttpWorkerEndpoint | None:
        if not self.embedders:
            return None
        with self._lock:
            start = self._rr_embed
            for offset in range(len(self.embedders)):
                idx = (start + offset) % len(self.embedders)
                worker = self.embedders[idx]
                if worker.is_safe():
                    self._rr_embed = (idx + 1) % len(self.embedders)
                    return worker
        return None

    def snapshot(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "helpers": {
                name: [w.snapshot() for w in workers]
                for name, workers in self.helpers.items()
            },
            "embedders": [w.snapshot() for w in self.embedders],
        }
        if self.draft_worker is not None:
            out["draft"] = self.draft_worker.status_snapshot()
        return out


def parse_helper_spec(spec: str) -> tuple[str, str, str | None]:
    """Parse ``name=http://host:port[@adb_serial]`` CLI worker spec."""
    if "=" not in spec:
        raise ValueError(f"helper worker must be name=http://host:port, got {spec!r}")
    name, rest = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"empty helper worker name in {spec!r}")
    url, serial = _split_optional_serial(rest)
    return name, url, serial


def parse_endpoint_with_serial(spec: str) -> tuple[str, str | None]:
    """Parse ``endpoint[@adb_serial]`` where ``@adb_serial`` is optional."""
    return _split_optional_serial(spec)


def _split_optional_serial(raw: str) -> tuple[str, str | None]:
    raw = raw.strip()
    if "@" in raw and "://" in raw:
        # Only treat trailing @serial after the host:port part (never userinfo@host)
        scheme_end = raw.index("://") + 3
        slash = raw.find("/", scheme_end)
        tail_idx = raw.rfind("@")
        if tail_idx > (slash if slash != -1 else scheme_end):
            after = raw[tail_idx + 1 :].strip()
            before = raw[:tail_idx].strip()
            if after and ":" not in after:
                return before, after
    elif "@" in raw:
        before, after = raw.rsplit("@", 1)
        if before and after and ":" not in after:
            return before.strip(), after.strip()
    return raw, None
