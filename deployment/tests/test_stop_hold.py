"""止まる予測を保つ(deployment/navvla/stop_hold.py)のテスト。"""

from __future__ import annotations

from deployment.navvla.stop_hold import StopHold

DT = 0.2  # navigation.py の周期(interval_ms 200)


def run(sh: StopHold, preds: list[bool]) -> list[bool]:
    return [sh.update(i * DT, p) for i, p in enumerate(preds)]


def test_disabled_passes_through():
    sh = StopHold(0.0, 0.0)
    preds = [False, True, False, True, False]
    assert run(sh, preds) == preds


def test_flicker_stays_stopped():
    # 11/07 の前のロボットの場面: 止まると進むが 1 秒ほどで行き来する -> ずっと止まる
    sh = StopHold(1.5, 1.0)
    preds = ([True] * 2 + [False] * 4) * 5
    assert all(run(sh, preds))


def test_resumes_after_go_continues():
    sh = StopHold(1.5, 1.0)
    out = run(sh, [True] + [False] * 15)
    # 最後の止まる予測(0 秒)から 1.5 秒 かつ 進むが 1.0 秒続くまでは止める -> 0.2 秒周期では 1.6 秒で動き出す
    first_go = out.index(False)
    assert abs(first_go * DT - 1.6) < 1e-9
    assert not any(out[first_go:])


def test_go_confirm_longer_than_hold():
    sh = StopHold(0.4, 1.0)
    out = run(sh, [True] + [False] * 10)
    # 進む予測は 0.2 秒から続く -> 1.2 秒で動き出す
    assert abs(out.index(False) * DT - 1.2) < 1e-9


def test_never_stopped_moves_freely():
    sh = StopHold(1.5, 1.0)
    assert not any(run(sh, [False] * 20))


def test_reset_clears_hold():
    sh = StopHold(1.5, 1.0)
    sh.update(0.0, True)
    sh.reset()
    assert sh.update(0.2, False) is False
