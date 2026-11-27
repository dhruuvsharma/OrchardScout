"""GPU thermal guard: keep the GPU below a temperature limit by slowing the run down.

Every GPU job in this project (depth network, MuJoCo rendering) runs in a loop of short
steps, so the guard is called once per step and decides how long to wait before the next:

* below ``limit - soft_margin`` (default 62 C for a 70 C limit): no delay;
* between that and ``limit - hard_margin`` (66 C): a duty-cycle throttle. After each step
  the guard sleeps ``work * (1 / f - 1)``, where ``work`` is the time the step took and the
  duty fraction ``f`` falls linearly from 1 to ``min_duty`` (0.2) as the temperature rises;
* at or above ``limit - hard_margin``: pause until the GPU has cooled to ``resume_c``
  (60 C). The hard threshold sits 4 C below the limit: with four runs sharing the GPU, the
  temperature rose from below 68 C to 69 C between two reads 0.5 s apart (one step of
  work cannot be interrupted), so a 2 C margin was too thin.

Temperatures come from NVML (``nvml.dll`` / ``libnvidia-ml.so``, loaded with ctypes, so no
extra package is needed), or from ``nvidia-smi`` if NVML cannot be loaded. If neither works
the guard refuses to start rather than run unprotected (pass ``required=False`` to allow
that, e.g. on a machine without an NVIDIA GPU).

A hardware cap is a useful second layer: ``nvidia-smi -pl 125`` (administrator) limits the
board power, and with it the heat, of an RTX 2060 SUPER (default 175 W).
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field


class _NvmlReader:
    """GPU core temperature through NVML via ctypes."""

    def __init__(self, index: int = 0) -> None:
        names = ["nvml.dll"] if sys.platform == "win32" else ["libnvidia-ml.so.1",
                                                               "libnvidia-ml.so"]
        lib = None
        for n in names:
            try:
                lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if lib is None:
            raise OSError("NVML library not found")
        if lib.nvmlInit_v2() != 0:
            raise OSError("nvmlInit failed")
        self._lib = lib
        self._handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self._handle)) != 0:
            raise OSError(f"no NVIDIA GPU with index {index}")
        self.name = "nvml"

    def __call__(self) -> float:
        t = ctypes.c_uint()
        if self._lib.nvmlDeviceGetTemperature(self._handle, 0, ctypes.byref(t)) != 0:
            raise OSError("nvmlDeviceGetTemperature failed")
        return float(t.value)


class _SmiReader:
    """GPU core temperature by calling ``nvidia-smi`` (about 50-100 ms per call)."""

    def __init__(self, index: int = 0) -> None:
        self._exe = shutil.which("nvidia-smi")
        if self._exe is None:
            raise OSError("nvidia-smi not found")
        self._index = index
        self.name = "nvidia-smi"
        self()  # fail now, not in the middle of a run

    def __call__(self) -> float:
        out = subprocess.run(
            [self._exe, f"--id={self._index}", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True)
        return float(out.stdout.strip().splitlines()[0])


def default_reader(index: int = 0) -> Callable[[], float]:
    """NVML if it loads, else nvidia-smi. Raises OSError if neither works."""
    errors = []
    for cls in (_NvmlReader, _SmiReader):
        try:
            return cls(index)
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            errors.append(f"{cls.__name__}: {e}")
    raise OSError("cannot read the GPU temperature (" + "; ".join(errors) + ")")


@dataclass
class ThermalConfig:
    limit_c: float = 70.0  # never exceed
    soft_margin: float = 8.0  # start throttling at limit - soft_margin
    hard_margin: float = 4.0  # pause at limit - hard_margin
    resume_c: float = 60.0  # resume after a pause once at or below this
    min_duty: float = 0.2  # duty fraction just below the hard threshold
    max_sleep_s: float = 2.0  # cap on one throttle delay
    poll_s: float = 0.25  # minimum time between temperature reads
    pause_poll_s: float = 1.0  # read interval while paused
    log_every_s: float = 10.0  # temperature trace sampling for the run log


@dataclass
class ThermalStats:
    max_c: float = float("-inf")
    pauses: int = 0
    paused_s: float = 0.0
    throttled_s: float = 0.0
    trace: list[tuple[float, float]] = field(default_factory=list)  # (elapsed s, temp C)

    def to_dict(self) -> dict:
        return {"gpu_max_c": None if self.max_c == float("-inf") else self.max_c,
                "gpu_pauses": self.pauses, "gpu_paused_s": round(self.paused_s, 1),
                "gpu_throttled_s": round(self.throttled_s, 1)}


class GpuThermalGuard:
    """Call :meth:`step` once per loop iteration; it sleeps as needed to keep the GPU cool."""

    def __init__(
        self,
        config: ThermalConfig | None = None,
        reader: Callable[[], float] | None = None,
        required: bool = True,
        device: int = 0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] | None = print,
        enabled: bool = True,
    ) -> None:
        self.cfg = config or ThermalConfig()
        c = self.cfg
        if not (c.resume_c < c.limit_c - c.hard_margin and c.hard_margin < c.soft_margin):
            raise ValueError("need resume_c < limit_c - hard_margin and hard < soft margin")
        self._sleep, self._clock, self._log = sleep, clock, log
        self.stats = ThermalStats()
        self.enabled = enabled
        if not enabled:
            reader = reader or (lambda: float("nan"))
        elif reader is None:
            try:
                reader = default_reader(device)
            except OSError as e:
                if required:
                    raise
                self._say(f"thermal guard disabled: {e}")
                self.enabled = False
        self._read = reader
        self.source = getattr(reader, "name", "custom")
        self._t0 = clock()
        self._last_step = None
        self._last_read = -float("inf")
        self._last_log = -float("inf")
        self.temp = float("nan")
        if self.enabled:
            self._poll(force=True)
            self._say(f"thermal guard on ({self.source}): GPU {self.temp:.0f} C, limit "
                      f"{c.limit_c:.0f} C (throttle from {c.limit_c - c.soft_margin:.0f} C, "
                      f"pause at {c.limit_c - c.hard_margin:.0f} C until {c.resume_c:.0f} C)")

    def _say(self, msg: str) -> None:
        if self._log is not None:
            self._log(msg)

    def _poll(self, force: bool = False) -> float:
        now = self._clock()
        if force or now - self._last_read >= self.cfg.poll_s:
            self.temp = float(self._read())
            self._last_read = now
            self.stats.max_c = max(self.stats.max_c, self.temp)
            if now - self._last_log >= self.cfg.log_every_s:
                self.stats.trace.append((round(now - self._t0, 1), self.temp))
                self._last_log = now
        return self.temp

    def duty(self, temp: float) -> float:
        """Allowed fraction of time spent working, at this temperature."""
        c = self.cfg
        soft, hard = c.limit_c - c.soft_margin, c.limit_c - c.hard_margin
        if temp <= soft:
            return 1.0
        if temp >= hard:
            return 0.0
        return 1.0 - (1.0 - c.min_duty) * (temp - soft) / (hard - soft)

    def step(self) -> float:
        """Throttle or pause as needed; returns the seconds spent waiting."""
        now = self._clock()
        work = 0.0 if self._last_step is None else now - self._last_step
        if not self.enabled:
            self._last_step = now
            return 0.0
        c = self.cfg
        temp = self._poll()
        waited = 0.0
        if temp >= c.limit_c - c.hard_margin:
            self.stats.pauses += 1
            self._say(f"GPU {temp:.0f} C: pausing until {c.resume_c:.0f} C")
            t_start = self._clock()
            while temp > c.resume_c:
                self._sleep(c.pause_poll_s)
                temp = self._poll(force=True)
            waited = self._clock() - t_start
            self.stats.paused_s += waited
            self._say(f"GPU {temp:.0f} C: resuming after {waited:.0f} s")
        else:
            f = self.duty(temp)
            if f < 1.0 and work > 0.0:
                delay = min(work * (1.0 / f - 1.0), c.max_sleep_s)
                self._sleep(delay)
                waited = delay
                self.stats.throttled_s += delay
        self._last_step = self._clock()
        return waited


def add_thermal_args(ap) -> None:
    """Command-line options shared by the run scripts."""
    ap.add_argument("--gpu-temp-limit", type=float, default=70.0,
                    help="GPU temperature (C) never to exceed: throttle, then pause (default 70)")
    ap.add_argument("--no-thermal-guard", action="store_true",
                    help="run without the GPU temperature guard")


def guard_from_args(args, log: Callable[[str], None] | None = print) -> GpuThermalGuard:
    if args.no_thermal_guard:
        return GpuThermalGuard(enabled=False, log=None)
    return GpuThermalGuard(ThermalConfig(limit_c=args.gpu_temp_limit), log=log)
