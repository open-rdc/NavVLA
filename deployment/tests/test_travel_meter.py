"""進んだ距離を数える(deployment/navvla/travel_meter.py)のテスト。"""

from __future__ import annotations

import pytest

from deployment.navvla.travel_meter import TravelMeter


def test_integrates_previous_speed_with_scale():
    m = TravelMeter(scale=0.5)
    m.on_cmd(0.0, 1.0)
    m.on_cmd(0.2, 1.0)
    m.on_cmd(0.4, 0.0)
    assert m.moved == pytest.approx(0.2)  # 1.0 m/s × 0.4 s × 0.5


def test_stopped_does_not_accumulate():
    m = TravelMeter()
    for i in range(50):
        m.on_cmd(i * 0.1, 0.0)
    assert m.moved == 0.0
    assert not m.take(0.25)


def test_gap_is_capped():
    m = TravelMeter(scale=1.0, max_dt=0.5)
    m.on_cmd(0.0, 1.0)
    m.on_cmd(10.0, 1.0)  # 指令が 10 秒途切れても 0.5 秒ぶんだけ
    assert m.moved == pytest.approx(0.5)


def test_take_resets_after_threshold():
    m = TravelMeter(scale=1.0)
    m.on_cmd(0.0, 1.0)
    m.on_cmd(0.2, 1.0)
    assert not m.take(0.25)  # 0.2 m
    m.on_cmd(0.3, 1.0)
    assert m.take(0.25)      # 0.3 m
    assert m.moved == 0.0
    assert not m.take(0.25)


def test_zero_threshold_always_advances():
    m = TravelMeter()
    assert m.take(0.0)
    assert m.take(-1.0)


def test_reverse_counts_as_distance():
    m = TravelMeter(scale=1.0)
    m.on_cmd(0.0, -0.5)
    m.on_cmd(0.4, 0.0)
    assert m.moved == pytest.approx(0.2)  # 後ろへ 0.5 m/s × 0.4 s も進んだ距離に数える
