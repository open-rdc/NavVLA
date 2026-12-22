"""yaw_rate_control.py の試験(2026-12-02)。PYTHONPATH に作業ツリーの根(と OmniVLA のある NavVLA)を入れて pytest で。"""
import math

import cv2
import numpy as np
import pytest

from deployment.navvla.yaw_rate_control import RAD_PER_PX, VisualGyro, YawRateController, strip_of, washed


def textured_strip(seed=0, w=640, h=80):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 255, (h, w // 8)).astype(np.float32)
    return cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)


def test_visual_gyro_sign_and_scale():
    """景色が右へ k px ずれたら左回り(正)に k*RAD_PER_PX/dt"""
    big = textured_strip(1, w=800)
    a = big[:, 80:720].copy()
    b = big[:, 74:714].copy()  # 中身が右へ 6 px
    g = VisualGyro()
    assert g.update(0.0, a) is None  # 1 枚目は測れない
    w = g.update(0.2, b)
    assert w == pytest.approx(6 * RAD_PER_PX / 0.2, rel=0.1)


def test_visual_gyro_rejects_bad_dt_and_washed():
    s = textured_strip(2)
    g = VisualGyro()
    g.update(0.0, s)
    assert g.update(0.0, s) is None      # 同じ画像(時刻が進んでいない)
    assert g.update(1.0, s) is None      # 間があきすぎ
    white = np.full_like(s, 203.0)
    assert washed(white)
    g.update(1.2, white)
    assert g.update(1.4, s) is None      # 前の帯が白飛び


def test_strip_of_resizes():
    im = np.zeros((240, 320, 3), np.uint8)
    assert strip_of(im).shape == (80, 320)


def test_wheel_priority_slows_down_only_when_needed():
    c = YawRateController(kp=0, ki=0, wheel_max=0.98, tread=0.4615)
    v, w = c.step(1.0, 0.0, None, 0.2)
    assert (v, w) == (pytest.approx(0.98), 0.0)
    v, w = c.step(1.0, 0.4, None, 0.2)
    assert w == pytest.approx(0.4)
    assert v + abs(w) * 0.4615 / 2 == pytest.approx(0.98)
    v, w = c.step(0.5, 0.4, None, 0.2)
    assert v == pytest.approx(0.5)       # 余裕があれば下げない


def test_integral_cancels_constant_drift():
    """回る速さ = 0.7*u + 流れ のロボットで，目標 0 のとき PI が流れを打ち消す"""
    c = YawRateController(kp=1.0, ki=0.5, wheel_max=0)
    drift = math.radians(6)
    u_prev = 0.0
    for _ in range(300):  # 60 秒
        meas = 0.7 * u_prev + drift
        _, u_prev = c.step(1.0, 0.0, meas, 0.2)
    assert 0.7 * u_prev + drift == pytest.approx(0.0, abs=math.radians(0.2))


def test_reset_on_stop_and_hold_when_unmeasured():
    c = YawRateController(kp=1.0, ki=0.5, wheel_max=0)
    c.step(1.0, 0.0, None, 0.2)
    c.step(1.0, 0.0, -0.1, 0.2)          # 右へ回っている → 左へ足す
    assert c.i > 0
    i0 = c.i
    _, w = c.step(1.0, 0.0, None, 0.2)   # 測れない: I は保ち，P は足さない
    assert c.i == i0 and w == pytest.approx(i0)
    c.step(0.0, 0.0, None, 0.2)          # 止まる: 捨てる
    assert c.i == 0.0


def test_integral_and_output_are_clipped():
    c = YawRateController(kp=1.0, ki=10.0, i_max=0.3, err_max=math.radians(15), w_max=1.0, wheel_max=0)
    c.step(1.0, 0.0, None, 0.2)
    for _ in range(50):
        _, w = c.step(1.0, 0.9, -5.0, 0.2)
    assert c.i == pytest.approx(0.3)
    assert w == pytest.approx(1.0)


def test_visual_gyro_does_not_modify_strips():
    """位相相関が入力を書き換えない(OpenCV は大きさによって窓を掛けて書き換える)"""
    a = textured_strip(3); b = textured_strip(4)
    a0, b0 = a.copy(), b.copy()
    g = VisualGyro()
    g.update(0.0, a); g.update(0.2, b)
    assert np.array_equal(a, a0) and np.array_equal(b, b0)


def test_not_moving_discards_integral():
    """2026-12-22: 進む指令なのに実際は止まっている間は I をためず，モデルの ω をそのまま出す"""
    c = YawRateController(kp=0.5, ki=1.0, i_max=0.3)
    for _ in range(50):  # 10 秒止まったまま(回っていない)
        v, u = c.step(0.8, 0.15, 0.0, 0.2, moving=False)
        assert u == pytest.approx(0.15)
        assert c.i == 0.0
    v, u = c.step(0.8, 0.15, 0.0, 0.2, moving=True)  # 動き出した最初の周期
    assert u < 0.15 + 0.1
    # 動いていれば従来どおり積む
    for _ in range(10):
        c.step(0.8, 0.15, 0.0, 0.2, moving=True)
    assert c.i > 0.0
    # moving を渡さない(測れない)ときは従来どおり
    c2 = YawRateController()
    for _ in range(20):
        c2.step(0.8, 0.15, 0.0, 0.2)
    assert c2.i == pytest.approx(0.3)


def test_odom_speed():
    from deployment.navvla.yaw_rate_control import OdomSpeed
    o = OdomSpeed(window=0.5, stale=1.0)
    assert o.speed(0.0) is None
    for k in range(11):  # 10 Hz・0.8 m/s
        o.update(k * 0.1, 0.08 * k, 0.0)
    assert o.speed(1.0) == pytest.approx(0.8, rel=0.05)
    assert o.speed(2.5) is None  # 古い
    s = OdomSpeed()
    for k in range(11):  # 止まっている
        s.update(k * 0.1, 1.0, 2.0)
    assert s.speed(1.0) == pytest.approx(0.0)
