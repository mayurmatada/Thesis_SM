"""Single-path GPU/CPU runtime, seeding, EMA, atomic checkpointing, and MLflow/progress logging."""

from __future__ import annotations

import atexit
import contextlib
import datetime as dt
import math
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def bootstrap_environment() -> None:
    """Apply WSL2/Windows CUDA and OpenMP environment guardrails before heavy PyTorch imports."""
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    home_dir = Path.home()
    triton_home = home_dir / ".triton"
    triton_writable = os.access(triton_home, os.W_OK) if triton_home.exists() else os.access(home_dir, os.W_OK)
    if not triton_writable:
        os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/thesis_sm_triton_cache")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/thesis_sm_inductor_cache")
    else:
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/thesis_sm_inductor_cache")


bootstrap_environment()

import numpy as np
import torch
import torch.nn as nn


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and configure CUDA matmul precision."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = not deterministic
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = not deterministic
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True


def get_device(device: str | torch.device | None = None) -> torch.device:
    """Return requested torch.device, defaulting to CUDA when available else CPU."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_amp_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp16", "float16"):
        return torch.float16
    if key in ("fp32", "float32"):
        return torch.float32
    if key == "auto":
        if torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    raise ValueError(f"Unsupported AMP dtype {dtype!r}")


def amp_autocast(
    device: torch.device,
    enabled: bool = True,
    dtype: str | torch.dtype = "fp16",
) -> contextlib.AbstractContextManager[Any]:
    """Return CUDA autocast context for `fp16` or `bf16` when enabled on CUDA, else a no-op context."""
    resolved = _resolve_amp_dtype(dtype)
    if enabled and device.type == "cuda" and resolved != torch.float32:
        return torch.amp.autocast("cuda", dtype=resolved, enabled=True)
    return contextlib.nullcontext()


@dataclass(frozen=True)
class HardwareProfile:
    """Hardware-adaptive batch, precision, RAM residency, and compile configuration."""

    name: str
    amp_dtype: str
    use_amp: bool
    use_grad_scaler: bool
    ram_resident: bool
    micro_batch_size: int
    grad_accum_steps: int
    eval_batch_size: int
    loader_threads: int
    use_compile: bool
    save_last_every_epochs: int = 1
    patch_buffer_epochs_ram: int = 2


def detect_hardware_profile(
    dataset_bytes: int = 0,
    override: str = "auto",
    avail_ram_gb: float | None = None,
    cuda_available: bool | None = None,
    vram_gb: float | None = None,
    gpu_name: str | None = None,
    bf16_supported: bool | None = None,
) -> HardwareProfile:
    """Detect or resolve the HardwareProfile for local 4GB/12GB or Colab T4/L4/A100/CPU."""
    ram_gb = float(avail_ram_gb) if avail_ram_gb is not None else get_available_ram_gb()
    ram_ok = (ram_gb * (1024.0 ** 3)) >= (2.2 * float(max(0, dataset_bytes)))
    has_cuda = bool(torch.cuda.is_available()) if cuda_available is None else bool(cuda_available)

    ov = str(override).strip().lower()
    if ov == "auto":
        if not has_cuda:
            ov = "cpu"
        else:
            if vram_gb is None:
                try:
                    props = torch.cuda.get_device_properties(0)
                    vram_gb = float(props.total_memory) / (1024.0 ** 3)
                    gpu_name = gpu_name or str(props.name)
                except Exception:
                    vram_gb = 4.0
            gname = (gpu_name or "").upper()
            if vram_gb < 8.0:
                ov = "rtx_4gb"
            elif vram_gb < 15.0:
                ov = "gpu_12gb"
            elif "T4" in gname or vram_gb < 20.0:
                ov = "colab_t4"
            elif vram_gb < 30.0 or "L4" in gname:
                ov = "colab_l4"
            else:
                ov = "colab_a100_g4"

    if bf16_supported is None:
        bf16_ok = bool(has_cuda and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
    else:
        bf16_ok = bool(bf16_supported)

    if ov == "cpu":
        return HardwareProfile("cpu", "fp32", False, False, False, 8, 2, 8, 2, False, 1, 2)
    if ov == "rtx_4gb":
        return HardwareProfile("rtx_4gb", "fp16", True, True, False, 16, 1, 24, 4, True, 1, 2)
    if ov == "gpu_12gb":
        dt_str = "bf16" if bf16_ok else "fp16"
        return HardwareProfile("gpu_12gb", dt_str, True, dt_str == "fp16", ram_ok, 32, 1, 64, 6, True, 2, 2)
    if ov == "colab_t4":
        return HardwareProfile("colab_t4", "fp16", True, True, ram_ok, 32, 1, 64, 4, True, 2, 2)
    if ov == "colab_l4":
        # Eager bf16 + channels_last + TF32 + cuDNN benchmark avoids ~140s/arch Inductor warmup
        # on 280K-1.2M U-Nets while running ~1-1.5s/epoch. eval_batch_size=64 saturates L4 SMs
        # (~3M px/batch) while halving pinned RAM & VRAM vs 128.
        return HardwareProfile("colab_l4", "bf16", True, False, ram_ok, 64, 1, 64, 8, False, 5, 2)
    if ov == "colab_a100_g4":
        return HardwareProfile("colab_a100_g4", "bf16", True, False, ram_ok, 64, 1, 96, 8, False, 5, 2)
    raise ValueError(
        f"Unknown hardware_profile {override!r}; expected auto, cpu, rtx_4gb, gpu_12gb, colab_t4, colab_l4, or colab_a100_g4"
    )


def scale_lr_for_batch(base_lr: float, effective_batch_size: int, ref_batch_size: int = 16) -> float:
    """Scale learning rate by sqrt(effective_batch_size / ref_batch_size)."""
    return float(base_lr) * math.sqrt(max(1, int(effective_batch_size)) / max(1, int(ref_batch_size)))


def scale_ema_decay_for_batch(base_decay: float, effective_batch_size: int, ref_batch_size: int = 16) -> float:
    """Scale EMA decay to preserve per-epoch half-life across batch sizes: `base_decay ** (bs / ref_bs)`."""
    d = float(base_decay)
    if d <= 0.0:
        return 0.0
    ratio = max(1, int(effective_batch_size)) / max(1, int(ref_batch_size))
    scaled = d ** ratio
    return float(min(0.9999, max(0.0, scaled)))


def sync_artifacts_to_drive(src_paths: Sequence[Path], drive_sync_dir: Path | None) -> list[Path]:
    """Incrementally & atomically sync artifact files/directories into `drive_sync_dir` (for Colab Drive backup)."""
    if drive_sync_dir is None:
        return []
    dst_root = Path(drive_sync_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    synced: list[Path] = []

    def _copy_file_atomic(src_f: Path, dst_f: Path) -> None:
        src_st = src_f.stat()
        if dst_f.exists():
            try:
                dst_st = dst_f.stat()
                if dst_st.st_size == src_st.st_size and dst_st.st_mtime >= src_st.st_mtime - 1e-3:
                    return
            except OSError:
                pass
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        tmp_f = dst_f.with_name(f".{dst_f.name}.tmp")
        shutil.copy2(src_f, tmp_f)
        os.replace(tmp_f, dst_f)

    for raw_src in src_paths:
        src = Path(raw_src)
        if not src.exists():
            continue
        if src.is_file():
            dst = dst_root / src.name
            _copy_file_atomic(src, dst)
            synced.append(dst)
        elif src.is_dir():
            dst_dir = dst_root / src.name
            for sub in src.rglob("*"):
                if sub.is_file():
                    rel = sub.relative_to(src)
                    _copy_file_atomic(sub, dst_dir / rel)
            synced.append(dst_dir)
    return synced


_DRIVE_SYNC_LOCK = threading.Lock()
_DRIVE_SYNC_EXEC: ThreadPoolExecutor | None = None
_DRIVE_SYNC_FUTURES: list[Future[Any]] = []


def flush_drive_sync() -> None:
    """Wait for all queued background Drive sync tasks to finish."""
    with _DRIVE_SYNC_LOCK:
        futs = list(_DRIVE_SYNC_FUTURES)
        _DRIVE_SYNC_FUTURES.clear()
    for fut in futs:
        try:
            fut.result()
        except Exception as exc:
            print(f"[DriveSync] Warning: background sync failed ({type(exc).__name__}: {exc})", flush=True)


def _shutdown_drive_sync() -> None:
    flush_drive_sync()
    global _DRIVE_SYNC_EXEC
    with _DRIVE_SYNC_LOCK:
        ex = _DRIVE_SYNC_EXEC
        _DRIVE_SYNC_EXEC = None
    if ex is not None:
        ex.shutdown(wait=True)


atexit.register(_shutdown_drive_sync)


def enqueue_fold_drive_sync(
    exp_name: str,
    cdir: Path,
    odir: Path,
    mlflow_db: Path | None,
    drive_sync_dir: Path | None,
    tensorboard_run_dir: Path | None = None,
) -> None:
    """Queue `sync_fold_to_drive` on a single background thread so the GPU starts the next fold immediately."""
    if drive_sync_dir is None:
        return
    global _DRIVE_SYNC_EXEC
    with _DRIVE_SYNC_LOCK:
        # Prune completed futures
        _DRIVE_SYNC_FUTURES[:] = [f for f in _DRIVE_SYNC_FUTURES if not f.done()]
        if _DRIVE_SYNC_EXEC is None:
            _DRIVE_SYNC_EXEC = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drive_sync")
        fut = _DRIVE_SYNC_EXEC.submit(
            sync_fold_to_drive,
            exp_name,
            Path(cdir),
            Path(odir),
            Path(mlflow_db) if mlflow_db is not None else None,
            Path(drive_sync_dir),
            Path(tensorboard_run_dir) if tensorboard_run_dir is not None else None,
        )
        _DRIVE_SYNC_FUTURES.append(fut)


def sync_fold_to_drive(
    exp_name: str,
    cdir: Path,
    odir: Path,
    mlflow_db: Path | None,
    drive_sync_dir: Path | None,
    tensorboard_run_dir: Path | None = None,
) -> list[Path]:
    """Sync fold checkpoints, outputs, MLflow DB, and TensorBoard events into `drive_sync_dir`."""
    if drive_sync_dir is None:
        return []
    dst_root = Path(drive_sync_dir)
    synced: list[Path] = []
    synced.extend(sync_artifacts_to_drive([cdir], dst_root / "Checkpoints" / exp_name))
    synced.extend(sync_artifacts_to_drive([odir], dst_root / "Outputs" / exp_name))
    if mlflow_db is not None:
        synced.extend(sync_artifacts_to_drive([mlflow_db], dst_root))
    if tensorboard_run_dir is not None and Path(tensorboard_run_dir).exists():
        synced.extend(sync_artifacts_to_drive([tensorboard_run_dir], dst_root / "tensorboard" / exp_name))
    return synced


def restore_fold_from_drive(
    exp_name: str,
    cdir: Path,
    odir: Path,
    drive_sync_dir: Path | None,
) -> bool:
    """Restore missing checkpoint/output files for a fold from `drive_sync_dir` if present."""
    if drive_sync_dir is None:
        return False
    dst_root = Path(drive_sync_dir)
    restored = False
    for src_sub, local_sub in (
        (dst_root / "Checkpoints" / exp_name / cdir.name, cdir),
        (dst_root / "Outputs" / exp_name / odir.name, odir),
    ):
        if not src_sub.is_dir():
            continue
        for item in src_sub.rglob("*"):
            if not item.is_file():
                continue
            rel = item.relative_to(src_sub)
            target = local_sub / rel
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(f".{target.name}.tmp")
                shutil.copy2(item, tmp)
                os.replace(tmp, target)
                restored = True
    return restored


def peak_vram_gb(device: torch.device | None = None) -> float:
    """Return peak CUDA memory allocated in GB (0.0 on CPU)."""
    if not torch.cuda.is_available():
        return 0.0
    if device is not None and device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / 1e9)


def get_available_ram_gb(default_gb: float = 4.0) -> float:
    """Return currently available host RAM in GiB from `/proc/meminfo` (or `default_gb` fallback)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return float(default_gb)


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying nn.Module if wrapped by torch.compile (_orig_mod)."""
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod  # type: ignore[assignment]
    return model


@torch.no_grad()
def sync_state_dict_inplace(src_state: dict[str, torch.Tensor], dst_model: nn.Module) -> None:
    """Copy `src_state` tensors into `dst_model` in-place, preserving tensor storage and layout."""
    dst_sd = unwrap_model(dst_model).state_dict()
    dst_fast: list[torch.Tensor] = []
    src_fast: list[torch.Tensor] = []
    for k, dst_t in dst_sd.items():
        if k not in src_state:
            continue
        src_t = src_state[k].detach()
        if (
            dst_t.device == src_t.device
            and dst_t.dtype == src_t.dtype
            and dst_t.is_floating_point()
        ):
            dst_fast.append(dst_t)
            src_fast.append(src_t)
        else:
            dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
    if dst_fast:
        torch._foreach_copy_(dst_fast, src_fast)


def maybe_compile_model(
    model: nn.Module,
    enabled: bool = True,
    smoke_test: bool = False,
    mode: str = "default",
) -> nn.Module:
    """Optionally wrap model with torch.compile, suppressing dynamo errors gracefully."""
    if not enabled or smoke_test or not hasattr(torch, "compile"):
        return model
    try:
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.suppress_errors = True
        if hasattr(torch, "_inductor") and hasattr(torch._inductor, "config"):
            # Scale Inductor compile threads adaptively with host RAM (cap at 4 on low-RAM WSL2 hosts)
            max_thr = 12 if get_available_ram_gb() >= 16.0 else 4
            torch._inductor.config.compile_threads = min(max_thr, max(1, os.cpu_count() or 2))
            if hasattr(torch._inductor.config, "fx_graph_cache"):
                torch._inductor.config.fx_graph_cache = True
        return torch.compile(model, mode=mode)
    except Exception:
        return model


def build_adamw(
    params: Iterable[Any],
    lr: float,
    weight_decay: float = 1e-4,
    device: torch.device | None = None,
) -> torch.optim.AdamW:
    """Create AdamW optimizer with fused=True on CUDA when supported."""
    use_fused = bool(
        device is not None
        and device.type == "cuda"
        and torch.cuda.is_available()
    )
    if use_fused:
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


class EMA:
    """Exponential Moving Average of model parameters with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        raw_sd = unwrap_model(model).state_dict()
        self.shadow: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in raw_sd.items()}
        self.float_keys: list[str] = [k for k, v in self.shadow.items() if v.dtype.is_floating_point]
        self.other_keys: list[str] = [k for k in self.shadow if k not in set(self.float_keys)]
        self._shadow_floats: list[torch.Tensor] = [self.shadow[k] for k in self.float_keys]
        self._cached_model_id: int | None = None
        self._cached_src_floats: list[torch.Tensor] = []
        self._cached_src_others: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._bind_model(model)

    def _bind_model(self, model: nn.Module) -> None:
        raw_mod = unwrap_model(model)
        mid = id(raw_mod)
        if self._cached_model_id == mid:
            return
        named_all: dict[str, torch.Tensor] = {}
        for k, p in raw_mod.named_parameters():
            named_all[k] = p
        for k, b in raw_mod.named_buffers():
            named_all[k] = b
        if all(
            k in named_all
            and named_all[k].device == self.shadow[k].device
            and named_all[k].dtype == self.shadow[k].dtype
            for k in self.float_keys
        ) and all(k in named_all for k in self.other_keys):
            self._cached_src_floats = [named_all[k].detach() for k in self.float_keys]
            self._cached_src_others = [(self.shadow[k], named_all[k].detach()) for k in self.other_keys]
            self._cached_model_id = mid
        else:
            self._cached_model_id = None
            self._cached_src_floats = []
            self._cached_src_others = []

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        raw_mod = unwrap_model(model)
        if self._cached_model_id != id(raw_mod):
            self._bind_model(model)
        if self._cached_model_id == id(raw_mod):
            if self._shadow_floats:
                torch._foreach_mul_(self._shadow_floats, d)
                torch._foreach_add_(self._shadow_floats, self._cached_src_floats, alpha=1.0 - d)
            for dst_t, src_t in self._cached_src_others:
                dst_t.copy_(src_t.to(device=dst_t.device))
            return
        sd = raw_mod.state_dict()
        if self.float_keys:
            src_floats = [sd[k].detach().to(device=self.shadow[k].device, dtype=self.shadow[k].dtype) for k in self.float_keys]
            torch._foreach_mul_(self._shadow_floats, d)
            torch._foreach_add_(self._shadow_floats, src_floats, alpha=1.0 - d)
        for k in self.other_keys:
            self.shadow[k].copy_(sd[k].detach().to(device=self.shadow[k].device))

    def copy_to(self, model: nn.Module) -> None:
        """Load EMA weights into `model` (strict state_dict load)."""
        unwrap_model(model).load_state_dict(self.shadow, strict=True)

    @contextlib.contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[nn.Module]:
        """Temporarily swap EMA weights into `model` for validation, restoring raw weights on exit."""
        target = unwrap_model(model)
        backup = {k: v.detach().clone() for k, v in target.state_dict().items()}
        try:
            target.load_state_dict(self.shadow, strict=True)
            yield model
        finally:
            target.load_state_dict(backup, strict=True)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        loaded_shadow: dict[str, torch.Tensor] = state["shadow"]
        for k, v in loaded_shadow.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=self.shadow[k].dtype))


def save_checkpoint_atomic(state: dict[str, Any], path: str | Path) -> Path:
    """Atomically write a PyTorch checkpoint via `<name>.tmp` and `os.replace`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    torch.save(state, tmp_path)
    os.replace(tmp_path, out_path)
    return out_path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint saved by `save_checkpoint_atomic`."""
    return torch.load(Path(path), map_location=map_location, weights_only=False)


@contextlib.contextmanager
def save_on_interrupt(save_fn: Callable[[], None]) -> Iterator[None]:
    """Invoke `save_fn()` atomically before propagating KeyboardInterrupt or SIGTERM."""
    prev_sigterm = None
    in_main = threading.current_thread() is threading.main_thread()
    if in_main and hasattr(signal, "SIGTERM"):
        def _handle_sigterm(signum: int, frame: Any) -> None:
            raise KeyboardInterrupt(f"Received signal {signum}")
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        yield
    except KeyboardInterrupt:
        save_fn()
        raise
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, prefix=key))
        elif isinstance(v, (list, tuple)):
            out[key] = str(v)
        else:
            out[key] = v
    return out


def _is_tcp_port_open(host: str, port: int, timeout: float = 0.2) -> bool:
    """Return True if a TCP service is accepting connections on `(host, port)`."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_mlflow_ui_running(
    tracking_db: str | Path,
    host: str = "127.0.0.1",
    port: int = 5000,
    wait_s: float = 8.0,
    ui_log_path: str | Path = Path("/tmp/thesis_sm_mlflow_ui.log"),
) -> dict[str, Any]:
    """Ensure an MLflow UI server is listening on `host:port`, auto-starting one in background if needed."""
    db_path = Path(tracking_db).resolve()
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    base_url = f"http://{host}:{int(port)}"
    log_p = Path(ui_log_path)

    venv_mlflow = Path(sys.executable).with_name("mlflow")
    if venv_mlflow.is_file() and os.access(venv_mlflow, os.X_OK):
        mlflow_cmd = [str(venv_mlflow)]
    else:
        which_mlflow = shutil.which("mlflow")
        if which_mlflow:
            mlflow_cmd = [which_mlflow]
        else:
            mlflow_cmd = [sys.executable, "-m", "mlflow"]

    cmd = [
        *mlflow_cmd,
        "ui",
        "--backend-store-uri",
        tracking_uri,
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--workers",
        "1",
    ]
    cmd_str = " ".join(cmd)

    if _is_tcp_port_open(host, int(port)):
        return {
            "status": "already_running",
            "url": base_url,
            "pid": None,
            "log_path": str(log_p),
            "command": cmd_str,
        }

    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        log_p.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        with log_p.open("a", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
    except Exception as exc:
        return {
            "status": "failed",
            "url": base_url,
            "pid": None,
            "log_path": str(log_p),
            "command": cmd_str,
            "error": str(exc),
        }

    deadline = time.monotonic() + max(0.0, float(wait_s))
    while time.monotonic() <= deadline:
        if _is_tcp_port_open(host, int(port)):
            return {
                "status": "started",
                "url": base_url,
                "pid": int(proc.pid),
                "log_path": str(log_p),
                "command": cmd_str,
            }
        rc = proc.poll()
        if rc is not None:
            return {
                "status": "failed",
                "url": base_url,
                "pid": int(proc.pid),
                "log_path": str(log_p),
                "command": cmd_str,
                "error": f"exited with code {rc}",
            }
        time.sleep(0.2)

    return {
        "status": "starting",
        "url": base_url,
        "pid": int(proc.pid),
        "log_path": str(log_p),
        "command": cmd_str,
    }


class MLflowRunLogger:
    """Context-managed MLflow SQLite logger that also writes a concise header to `/tmp/thesis_sm_progress.log`."""

    def __init__(
        self,
        tracking_db: str | Path,
        experiment_name: str,
        run_name: str,
        run_id: str | None = None,
        enabled: bool = True,
        progress_log_path: str | Path | None = Path("/tmp/thesis_sm_progress.log"),
        port: int = 5000,
    ) -> None:
        self.tracking_db = Path(tracking_db).resolve()
        self.tracking_uri = f"sqlite:///{self.tracking_db.as_posix()}"
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.run_id = run_id
        self.experiment_id: str | None = None
        self.enabled = bool(enabled)
        self.progress_log_path = Path(progress_log_path) if progress_log_path is not None else None
        self.ui_port = int(port)
        self._mlflow: Any = None
        self._active_run: Any = None

    def ui_command(self, port: int | None = None) -> str:
        """Return the CLI command to launch the MLflow tracking UI for this SQLite store."""
        p = self.ui_port if port is None else int(port)
        return f"mlflow ui --backend-store-uri {self.tracking_uri} --port {p}"

    def run_url(self, host: str = "127.0.0.1", port: int | None = None) -> str:
        """Return a clickable MLflow UI URL for the active run (or base UI URL if inactive)."""
        p = self.ui_port if port is None else int(port)
        if self.experiment_id is not None and self.run_id is not None:
            return f"http://{host}:{p}/#/experiments/{self.experiment_id}/runs/{self.run_id}"
        return f"http://{host}:{p}"

    def log_progress_line(self, message: str) -> None:
        """Append a single timestamped, flushed status line to `progress_log_path`."""
        if self.progress_log_path is None:
            return
        self.progress_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.progress_log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] {message}\n")
            f.flush()

    def __enter__(self) -> "MLflowRunLogger":
        if self.enabled:
            import mlflow

            from mlflow.exceptions import MlflowException

            self.tracking_db.parent.mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            self._mlflow = mlflow
            if self.run_id is not None:
                try:
                    self._active_run = mlflow.start_run(run_id=self.run_id)
                except MlflowException as exc:
                    print(
                        f"[MLflowRunLogger] Warning: could not resume run_id={self.run_id} ({exc}); starting a new run.",
                        flush=True,
                    )
                    self._active_run = mlflow.start_run(run_name=self.run_name)
            else:
                self._active_run = mlflow.start_run(run_name=self.run_name)
            self.run_id = str(self._active_run.info.run_id)
            self.experiment_id = str(self._active_run.info.experiment_id)

        if self.progress_log_path is not None:
            self.progress_log_path.parent.mkdir(parents=True, exist_ok=True)
            header = (
                f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] Starting {self.run_name} "
                f"(experiment={self.experiment_name}, run_id={self.run_id})\n"
                f"MLflow URL      : {self.run_url()}\n"
                f"Start MLflow UI : {self.ui_command()}\n"
            )
            self.progress_log_path.write_text(header, encoding="utf-8")

        return self

    def __exit__(self, exc_type: Any, exc_val: BaseException | None, exc_tb: Any) -> bool:
        if self._mlflow is not None and self._active_run is not None:
            status = "FAILED" if exc_val is not None else "FINISHED"
            try:
                self._mlflow.end_run(status=status)
            finally:
                self._active_run = None
        if self.progress_log_path is not None:
            state = f"FAILED ({type(exc_val).__name__}: {exc_val})" if exc_val is not None else "FINISHED"
            with self.progress_log_path.open("a", encoding="utf-8") as f:
                f.write(f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] {self.run_name} -> {state}\n")
                f.flush()
        return False

    def log_params(self, params: dict[str, Any]) -> None:
        if not self.enabled or self._mlflow is None:
            return
        flat = _flatten_dict(params)
        cleaned = {k: (str(v)[:500] if v is not None else "None") for k, v in flat.items()}
        items = list(cleaned.items())
        from mlflow.exceptions import MlflowException

        for i in range(0, len(items), 100):
            batch = dict(items[i : i + 100])
            try:
                self._mlflow.log_params(batch)
            except MlflowException:
                for k, v in batch.items():
                    try:
                        self._mlflow.log_param(k, v)
                    except MlflowException:
                        pass

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        finite = {k: float(v) for k, v in metrics.items() if v is not None and np.isfinite(float(v))}
        if finite:
            self._mlflow.log_metrics(finite, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        self._mlflow.log_artifact(str(path), artifact_path=artifact_path)


class TensorBoardRunLogger:
    """Context-managed TensorBoard logger with immediate epoch flushing for live Colab/VS Code viewing."""

    def __init__(
        self,
        log_dir: str | Path | None,
        enabled: bool = True,
        flush_secs: int = 5,
    ) -> None:
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.enabled = bool(enabled and self.log_dir is not None)
        self.flush_secs = max(1, int(flush_secs))
        self._writer: Any = None
        self.active: bool = False

    def __enter__(self) -> "TensorBoardRunLogger":
        if not self.enabled or self.log_dir is None:
            return self
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=self.flush_secs)
            self.active = True
        except Exception as exc:
            print(f"[TensorBoard] Disabled ({type(exc).__name__}: {exc})", flush=True)
            self._writer = None
            self.active = False
        return self

    def __exit__(self, exc_type: Any, exc_val: BaseException | None, exc_tb: Any) -> bool:
        if self._writer is not None:
            try:
                self._writer.flush()
                self._writer.close()
            finally:
                self._writer = None
                self.active = False
        return False

    def log_metrics(self, metrics: dict[str, float], step: int | None = None, flush: bool = True) -> None:
        if not self.active or self._writer is None:
            return
        wrote = False
        for k, v in metrics.items():
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                self._writer.add_scalar(str(k), fv, global_step=step)
                wrote = True
        if wrote and flush:
            self._writer.flush()

    def log_text(self, tag: str, text: str, step: int = 0) -> None:
        if not self.active or self._writer is None:
            return
        self._writer.add_text(str(tag), str(text), global_step=step)
        self._writer.flush()

    def log_image_file(self, tag: str, image_path: str | Path, step: int = 0) -> None:
        if not self.active or self._writer is None:
            return
        p = Path(image_path)
        if not p.exists():
            return
        try:
            from PIL import Image

            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            self._writer.add_image(str(tag), arr, global_step=step, dataformats="HWC")
            self._writer.flush()
        except Exception:
            pass

    def log_hparams(self, hparams: dict[str, Any], metrics: dict[str, float]) -> None:
        if not self.active or self._writer is None:
            return
        clean_hp: dict[str, Any] = {}
        for k, v in _flatten_dict(hparams).items():
            if isinstance(v, (bool, int, float, str)):
                clean_hp[str(k)] = v
            elif v is not None:
                clean_hp[str(k)] = str(v)[:200]
        clean_m = {f"hparam/{k}": float(v) for k, v in metrics.items() if v is not None and np.isfinite(float(v))}
        if clean_m:
            try:
                self._writer.add_hparams(clean_hp, clean_m)
                self._writer.flush()
            except Exception:
                pass


class FileProgressLogger:
    """Atomic-step flushed newline logger writing strictly to `/tmp/thesis_sm_progress.log`."""

    def __init__(
        self,
        job_name: str,
        total: int,
        log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
    ) -> None:
        self.job_name = job_name
        self.total = max(1, int(total))
        self.log_path = Path(log_path)
        self._start_t = time.monotonic()
        self._done = 0

    def __enter__(self) -> "FileProgressLogger":
        self._start_t = time.monotonic()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", encoding="utf-8") as f:
            f.write(f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] START {self.job_name} (total={self.total})\n")
            f.flush()
        return self

    def step(self, done: int | None = None, note: str = "") -> None:
        self._done = self._done + 1 if done is None else int(done)
        elapsed = max(1e-6, time.monotonic() - self._start_t)
        rate = self._done / elapsed
        rem = max(0, self.total - self._done)
        eta_s = rem / rate if rate > 0 else 0.0
        pct = min(100.0, 100.0 * self._done / self.total)
        suffix = f" | {note}" if note else ""
        line = f"[{self._done}/{self.total} | {pct:5.1f}%] {rate:.2f} it/s | ETA {eta_s:.1f}s{suffix}\n"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

    def finish(self, summary: str = "") -> None:
        elapsed = time.monotonic() - self._start_t
        msg = f"DONE {self.job_name} in {elapsed:.1f}s"
        if summary:
            msg += f" | {summary}"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] {msg}\n")
            f.flush()

    def __exit__(self, exc_type: Any, exc_val: BaseException | None, exc_tb: Any) -> bool:
        if exc_val is not None:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(f"[{dt.datetime.now(dt.timezone.utc).isoformat()}] FAILED {self.job_name}: {exc_val}\n")
                f.flush()
            return False
        self.finish()
        return False
