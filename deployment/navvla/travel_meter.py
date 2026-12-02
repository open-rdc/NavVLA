"""/cmd_vel の速さを積分して，ロボットが進んだ距離を数える(2026-12-02)。

位置推定(toponav)を「進んだ距離に応じてだけ前へ進める」ために使う。LIO は壊れることがある
(11/29 の手動の記録 10 本中 4 本)ので，速度指令の積分にする。自律でも手動でも /cmd_vel に出ている。
実際の速さは指令の約 0.935 倍(11/29 の bag で LIO と比べて当てはめた，vla-nav-experiments EXPERIMENT_LOG 32)。
"""
from __future__ import annotations


class TravelMeter:
    def __init__(self, scale: float = 0.935, max_dt: float = 0.5) -> None:
        self.scale = float(scale)
        self.max_dt = float(max_dt)  # 指令が途切れたときに前の速さで積みすぎない
        self.moved = 0.0
        self.last_t = None
        self.last_v = 0.0

    def on_cmd(self, t: float, linear_x: float) -> None:
        """時刻 t[s] に速度指令 linear_x[m/s] が届いた。前の指令がそこまで続いたとみなして距離を足す"""
        if self.last_t is not None and t > self.last_t:
            self.moved += abs(self.last_v) * min(t - self.last_t, self.max_dt) * self.scale
        self.last_t = t
        self.last_v = float(linear_x)

    def take(self, threshold: float) -> bool:
        """前に True を返してから threshold[m] 以上進んだら True を返し，数え直す。threshold <= 0 なら常に True"""
        if threshold <= 0:
            return True
        if self.moved >= threshold:
            self.moved = 0.0
            return True
        return False
