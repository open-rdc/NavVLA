"""カメラだけで回る速さを測り，傾斜で流される分と車輪の頭打ちを補う(2026-12-02)。

背景(vla-nav-experiments の EXPERIMENT_LOG，2026-12-02):
  - つくばのスタート直後の道は左へ傾いていて，右へ 6〜9°/s 当て続けてやっと直進する
  - 指令の約半分しか回らない主因は外輪の頭打ち(ドライバの linear_max.vel 1.0 で，v+|ω|T/2 が 1.0 を超えた分が切られる)。
    頭打ちが無ければ回る割合はほぼ一定(約 0.70)
対策(どれも設定で切れる。指令に倍率を掛ける補正は使わない方針(本人 2026-12-02)):
  1. ω 優先の減速: 外輪の指令 v+|ω|T/2 が wheel_max を超えないよう v を下げる(頭打ちを起こさない)
  2. 回る速さの PI 制御: カメラで測った回る速さと目標の差に P 項と I 項を掛けて足す。
     I 項が傾斜の一定の流れと回り不足の定常分を，P 項が曲がり中の遅れを受け持つ。
     ゲインは Kp 0.5・Ki 1.0(実走行の再生試験で，回る割合 0.6〜1.0・遅れ 0.1〜0.35 秒のどれでも安定。
     Kp 1.0 は割合 0.85 以上で振動する。遅れ合わせ・スミス予測・外乱オブザーバ・速いループ・場所ごとの先回りはこれを上回らなかった)
回る速さは，画像の帯(640x480 に直した白黒の中央 320 列・行 190〜270)を前回の帯と位相相関して横ずれから出す(左を向くと景色は右へずれる)。
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np

# 640x480 のときの帯。中央 320 列・行 190〜270(全幅・行 170〜250 より誤差の 90% 値 1.67→1.37°/s，5 秒続く偏り 1.22→0.64°/s。
# 端は前へ進むときの景色の流れが大きく，景色が左右で違うと回転に読まれる)
STRIP_ROWS = (190, 270)
STRIP_COLS = (160, 480)
STRIP_W, STRIP_H = 640, 480
# 横ずれ 1 px あたりの向き[rad]。LIO の回る速さに当てはめた値(11/29 の 3 本，上の帯で 1.320〜1.325)。
# LIO が壊れた区間の経路を埋めるのに使った 1.575/365 は位置の誤差で決めた値で，回る速さとしては 17% 大きい
RAD_PER_PX = 1.32 / 365.0


def strip_of(image_bgr: np.ndarray) -> np.ndarray:
    """画像から向きを測る帯を切り出す(640x480 以外は 640x480 に直してから)。float32 の白黒"""
    if image_bgr.shape[1] != STRIP_W or image_bgr.shape[0] != STRIP_H:
        image_bgr = cv2.resize(image_bgr, (STRIP_W, STRIP_H), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(image_bgr[STRIP_ROWS[0]:STRIP_ROWS[1], STRIP_COLS[0]:STRIP_COLS[1]], cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32)


def washed(strip: np.ndarray) -> bool:
    """白飛び(一様に 203 前後)。convert_1129.py と同じ判定"""
    return bool((np.abs(strip - 203.0) <= 6).mean() > 0.6)


class VisualGyro:
    """前回の帯との位相相関で回る速さ[rad/s，左が正]を出す。測れないときは None"""

    def __init__(self, min_resp: float = 0.2, min_dt: float = 0.1, max_dt: float = 0.5):
        self.min_resp, self.min_dt, self.max_dt = min_resp, min_dt, max_dt
        self.prev: Optional[Tuple[float, np.ndarray]] = None
        self.win: Optional[np.ndarray] = None
        self.last_resp = 0.0

    def reset(self) -> None:
        self.prev = None

    def update(self, t: float, strip: np.ndarray) -> Optional[float]:
        prev, self.prev = self.prev, (t, strip)
        if prev is None:
            return None
        dt = t - prev[0]
        if not (self.min_dt <= dt <= self.max_dt) or prev[1].shape != strip.shape:
            return None
        if washed(prev[1]) or washed(strip):
            return None
        if self.win is None or self.win.shape != strip.shape:
            self.win = cv2.createHanningWindow((strip.shape[1], strip.shape[0]), cv2.CV_32F)
        # phaseCorrelate は大きさが FFT 向き(640x80 など)のとき，渡した配列に窓を掛けて書き換える。
        # 次の周期に同じ帯をもう一度使うので，必ず複製を渡す(書き換えられると前の帯だけ窓が 2 回掛かる)
        (du, _dv), resp = cv2.phaseCorrelate(prev[1].copy(), strip.copy(), self.win)
        self.last_resp = float(resp)
        if resp < self.min_resp:
            return None
        return du * RAD_PER_PX / dt


class YawRateController:
    """モデルの (v, ω) を，ω 優先の減速と回る速さの PI 制御で直して送る値にする"""

    def __init__(self, kp: float = 0.5, ki: float = 1.0, i_max: float = 0.3,
                 err_max: float = math.radians(15.0), wheel_max: float = 0.98, tread: float = 0.4615,
                 w_max: float = 1.0, stop_v: float = 0.05):
        self.kp, self.ki, self.i_max, self.err_max = kp, ki, i_max, err_max
        self.wheel_max, self.tread, self.w_max, self.stop_v = wheel_max, tread, w_max, stop_v
        self.i = 0.0
        self.p = 0.0
        self.w_ref_prev: Optional[float] = None  # 前回の目標(測った回る速さは前回の周期の動き)

    def reset(self) -> None:
        self.i = 0.0
        self.p = 0.0
        self.w_ref_prev = None

    def step(self, v: float, w: float, w_meas: Optional[float], dt: float,
             moving: Optional[bool] = None) -> Tuple[float, float]:
        """v, w: モデルからの目標。w_meas: カメラで測った直前の周期の回る速さ(None は測れない)。dt: 周期[s]。
        moving: 実際に進んでいるか(オドメトリで測る)。False なら PI を使わない。None は測れない(従来どおり)"""
        if v < self.stop_v:  # 止まっている・その場で回る間は積まず，ためた分も捨てる(止まる→動き出しで残さない)
            self.reset()
            return v, max(-self.w_max, min(self.w_max, w))
        if moving is False:
            # 2026-12-22: 進む指令を出しているのに実際は止まっている(非常停止・モーターの電源など)間は，回っていないのは
            # 回り不足ではないので積まず，ためた分も捨てる。12/22 津田沼の bag で 25 秒止まっている間に I 項が上限 0.3 まで
            # たまり，動き出した瞬間にモデルの 3〜4 倍の ω 0.6〜0.78 で左へ 63° 回った(2 回)
            self.reset()
            u = max(-self.w_max, min(self.w_max, w))
            if self.wheel_max > 0:
                v = max(0.0, min(v, self.wheel_max - abs(u) * self.tread / 2.0))
            return v, u
        if w_meas is not None and self.w_ref_prev is not None:
            e = max(-self.err_max, min(self.err_max, self.w_ref_prev - w_meas))
            self.i = max(-self.i_max, min(self.i_max, self.i + self.ki * e * dt))
            self.p = self.kp * e
        else:
            self.p = 0.0  # 測れないときは P を足さない(I はためた分を保つ)
        self.w_ref_prev = w
        u = max(-self.w_max, min(self.w_max, w + self.p + self.i))
        if self.wheel_max > 0:
            v = max(0.0, min(v, self.wheel_max - abs(u) * self.tread / 2.0))
        return v, u


class OdomSpeed:
    """オドメトリ(/Odometry の位置)から直近 window 秒の進んだ速さ[m/s]を出す(2026-12-22)。
    最後の受信から stale 秒より古い・まだ window 秒ぶん無いときは None(測れない)"""

    def __init__(self, window: float = 0.5, stale: float = 1.0):
        self.window, self.stale = window, stale
        self.buf = []  # (受信時刻, x, y)

    def update(self, t: float, x: float, y: float) -> None:
        self.buf.append((t, x, y))
        while len(self.buf) > 2 and self.buf[1][0] <= t - self.window:
            self.buf.pop(0)

    def speed(self, now: float) -> Optional[float]:
        if not self.buf or now - self.buf[-1][0] > self.stale:
            return None
        t0, x0, y0 = self.buf[0]
        t1, x1, y1 = self.buf[-1]
        if t1 - t0 < self.window * 0.5:
            return None
        return math.hypot(x1 - x0, y1 - y0) / (t1 - t0)
