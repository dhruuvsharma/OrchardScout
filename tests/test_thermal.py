"""GPU thermal guard: throttle and pause logic, with a fake temperature sensor and clock."""

import pytest

from orchardscout.thermal import GpuThermalGuard, ThermalConfig


class FakeGpu:
    """Temperature that rises while working and falls while the guard sleeps."""

    def __init__(self, temp: float) -> None:
        self.temp, self.now = temp, 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s
        self.temp = max(40.0, self.temp - 2.0 * s)  # cools 2 C per second idle

    def work(self, s: float, heat: float) -> None:
        self.now += s
        self.temp += heat * s


def make(gpu: FakeGpu, **kw) -> GpuThermalGuard:
    return GpuThermalGuard(ThermalConfig(poll_s=0.0, **kw), reader=lambda: gpu.temp,
                           sleep=gpu.sleep, clock=gpu.clock, log=None)


def test_no_delay_when_cool():
    gpu = FakeGpu(50.0)
    g = make(gpu)
    for _ in range(10):
        gpu.work(0.1, 0.0)
        assert g.step() == 0.0


def test_duty_falls_between_soft_and_hard_thresholds():
    g = make(FakeGpu(50.0))
    assert g.duty(60.0) == 1.0
    assert g.duty(62.0) == 1.0
    assert 0.2 < g.duty(64.0) < 1.0
    assert g.duty(64.0) > g.duty(65.0)
    assert g.duty(66.0) == 0.0


def test_throttle_sleeps_in_proportion_to_work():
    gpu = FakeGpu(64.0)
    g = make(gpu)
    g.step()
    gpu.work(0.1, 0.0)
    f = g.duty(64.0)
    assert g.step() == pytest.approx(0.1 * (1.0 / f - 1.0))


def test_pause_until_cool_and_never_above_limit():
    gpu = FakeGpu(55.0)
    g = make(gpu)
    peak = 0.0
    for _ in range(3000):  # 0.1 s steps that heat the GPU by 1 C each
        gpu.work(0.1, 10.0)
        peak = max(peak, gpu.temp)
        g.step()
    assert peak < 68.0
    assert g.stats.pauses > 0 or g.stats.throttled_s > 0
    assert g.stats.max_c < 68.0


def test_disabled_guard_never_waits():
    g = GpuThermalGuard(enabled=False, log=None)
    assert g.step() == 0.0 and g.step() == 0.0


def test_bad_config_is_rejected():
    with pytest.raises(ValueError):
        GpuThermalGuard(ThermalConfig(resume_c=69.0), reader=lambda: 50.0, log=None)
