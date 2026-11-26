"""止まる予測を保つ(2026-11-26)。

11/07 のつくばの実機走行で，前に他のロボットがいる所では予測(4.8 秒先)が「止まる(0.04 m)」と「進む(約 4 m)」を
1 秒ほどで行き来し，止まりきらずに少し減速するだけだった。止まる予測が一度出たら止まり続け，
進む予測が続いたときだけ動き出すようにする。

- 止まる予測が出たら，少なくとも hold_sec 秒は止める
- 動き出すのは，進む予測が go_confirm_sec 秒以上続けて出て，かつ最後の止まる予測から hold_sec 秒経ったとき
どちらも 0 なら何もしない(従来どおり)。
"""
from __future__ import annotations


class StopHold:
    def __init__(self, hold_sec: float = 0.0, go_confirm_sec: float = 0.0) -> None:
        self.hold_sec = float(hold_sec)
        self.go_confirm_sec = float(go_confirm_sec)
        self.reset()

    @property
    def enabled(self) -> bool:
        return self.hold_sec > 0 or self.go_confirm_sec > 0

    def reset(self) -> None:
        self.holding = False
        self.last_stop = None  # 最後に止まる予測が出た時刻[s]
        self.go_since = None   # 進む予測が続いている始まりの時刻[s]

    def update(self, now: float, stop_pred: bool) -> bool:
        """今の予測が止まる(stop_pred)かを受け取り，止めるべきなら True を返す"""
        if not self.enabled:
            return stop_pred
        if stop_pred:
            self.holding = True
            self.last_stop = now
            self.go_since = None
            return True
        if not self.holding:
            return False
        if self.go_since is None:
            self.go_since = now
        if now - self.last_stop >= self.hold_sec and now - self.go_since >= self.go_confirm_sec:
            self.holding = False
            self.go_since = None
            return False
        return True
