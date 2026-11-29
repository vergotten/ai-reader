"""Keep the video card below full load: after each step of a model the GPU rests for a share of that step.

Some cards (or their power supplies) shut the PC down under a long full load. At a limit of 60 % a step that
took 0.3 s is followed by 0.2 s of rest, so the card works about 60 % of the time and stays cooler.

The window sets the limit from Вид → Нагрузка на видеокарту and writes it to a small file in the data folder;
every process (reading, export, preparing recordings, training) re-reads that file every couple of seconds, so a
new choice applies at once, even to a training that is already running. AI_READER_GPU_LOAD overrides it.
"""

from __future__ import annotations

import os
import threading
import time

ENV = "AI_READER_GPU_LOAD"
DEFAULT = 60
CHOICES = (30, 40, 50, 60, 70, 80, 90, 100)
MAX_STEP = 60.0  # a longer gap between two steps is idle time, not GPU work (reading also calls idle())
REREAD = 2.0  # seconds between reads of the limit file

_state = threading.local()
_cache = {"value": None, "read": 0.0}


def _file():
    from .paths import data_dir

    return data_dir() / "gpu_load.txt"


def _clamp(value) -> int:
    return max(10, min(100, int(value)))


def limit() -> int:
    """The allowed load, 10–100 %."""
    if os.environ.get(ENV):
        try:
            return _clamp(os.environ[ENV])
        except ValueError:
            return DEFAULT
    now = time.monotonic()
    if _cache["value"] is None or now - _cache["read"] >= REREAD:
        try:
            _cache["value"] = _clamp(_file().read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            _cache["value"] = DEFAULT
        _cache["read"] = now
    return _cache["value"]


def set_limit(percent: int) -> None:
    """Applies to this process at once and to the other processes within REREAD seconds."""
    value = _clamp(percent)
    os.environ.pop(ENV, None)
    try:
        tmp = _file().with_suffix(".tmp")
        tmp.write_text(str(value), encoding="utf-8")
        tmp.replace(_file())
    except OSError:
        os.environ[ENV] = str(value)  # no data folder: at least this process and its children
    _cache.update(value=value, read=time.monotonic())


def _rest(module, _args) -> None:
    """Forward pre-hook: the time since the previous step started is how long the GPU just worked."""
    percent = limit()
    last = getattr(_state, "last", None)
    if percent < 100 and last is not None:
        import torch

        torch.cuda.synchronize()  # CUDA runs asynchronously: wait until the previous step really finished
        busy = time.perf_counter() - last
        if busy < MAX_STEP:
            time.sleep(busy * (100 - percent) / percent)
    _state.last = time.perf_counter()


def throttle(model, on_gpu: bool | None = None):
    """Make every forward pass of `model` (one sampling step, one training step) leave the GPU some rest.
    Does nothing for a model on the CPU; pass on_gpu=True for one that will be moved there later (training).
    Returns the model."""
    if on_gpu is None:
        try:
            on_gpu = next(model.parameters()).is_cuda
        except (StopIteration, AttributeError):
            on_gpu = False
    if on_gpu and not getattr(model, "_ai_reader_throttled", False):
        model.register_forward_pre_hook(_rest)
        model._ai_reader_throttled = True
    return model


def idle() -> None:
    """Call when a batch of work ends (a paragraph is read): the next step must not count the pause as work."""
    _state.last = None


# ------------------------------------------------------------------ power limit of an NVIDIA card

POWER_TASK = "AI Reader GPU power limit"


def power_limits() -> tuple[float, float, float] | None:
    """Current, default and minimal power limit of the first NVIDIA card in watts; None without nvidia-smi."""
    import shutil
    import subprocess

    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=power.limit,power.default_limit,power.min_limit", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.splitlines()[0]
        current, default, minimum = (float(x) for x in out.split(","))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    return current, default, minimum


def power_target(percent: int, default: float, minimum: float) -> int:
    return round(default if percent >= 100 else max(minimum, default * percent / 100))


def apply_power_limit(percent: int) -> int | None:
    """Limit the card's power in the driver: the load limit above only adds rests between steps, the card still
    works at full power during a step, and those peaks are what switches off a PC with a weak power supply.

    Needs administrator rights, so Windows asks once (UAC). A startup task re-applies the limit after a reboot;
    100 % restores the card's default and removes the task. Returns the watts asked for, None if not possible."""
    import base64
    import ctypes
    import shutil
    import sys

    limits = power_limits()
    if sys.platform != "win32" or limits is None:
        return None
    _current, default, minimum = limits
    target = power_target(percent, default, minimum)
    smi = shutil.which("nvidia-smi")
    if percent >= 100:
        script = f"& '{smi}' -pl {target}; Unregister-ScheduledTask -TaskName '{POWER_TASK}' -Confirm:$false"
    else:
        script = (
            f"& '{smi}' -pl {target}; "
            f"$a = New-ScheduledTaskAction -Execute '{smi}' -Argument '-pl {target}'; "
            "$t = New-ScheduledTaskTrigger -AtStartup; "
            "$p = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -RunLevel Highest; "
            f"Register-ScheduledTask -TaskName '{POWER_TASK}' -Action $a -Trigger $t -Principal $p -Force"
        )
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    result = ctypes.windll.shell32.ShellExecuteW(
        None, "runas", "powershell.exe", f"-NoProfile -WindowStyle Hidden -EncodedCommand {encoded}", None, 0
    )
    return target if result > 32 else None  # <= 32: the user declined, or it could not start
