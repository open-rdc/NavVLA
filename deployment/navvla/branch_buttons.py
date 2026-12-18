"""分岐路の実験用(2026-12-18): コントローラの十字キーで左・直進・右を選び，Y で位置推定をその場でやり直す。

- 十字キー 左/上/右 → /branch_choice に "L"/"S"/"R"。navigation が今の推定ノードで学習データによく使われた左・直進・右の指示に替える
  (表は config/tsudanuma_branch_prompts.json，data_tools/tsudanuma/topomap_prompts/make_branch_prompts.py で作る)
- Y(buttons[3]) の /toponav_reset(位置推定をその場でやり直す)は ros2-controller が送るので，ここでは送らない(button_reset 既定 -1)。
  ros2-controller を立ち上げずに使うときだけ button_reset:=3 にする(両方で送ると 1 回押すごとに 2 回やり直す)
十字キーは /joy の axes[6](左右，左が +1)・axes[7](上下，上が +1)。ros2-controller の Axes::left_and_right / up_and_down と同じ番号。
    ros2 launch navvla navigation.launch.py nav_config:=<nav_tsudanuma_branch.yaml> use_branch_buttons:=true
"""

import rclpy
import rclpy.executors
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Empty, String


class BranchButtons(Node):
    def __init__(self) -> None:
        super().__init__("branch_buttons")
        self.axis_lr = int(self.declare_parameter("axis_left_right", 6).value)
        self.axis_ud = int(self.declare_parameter("axis_up_down", 7).value)
        self.button_reset = int(self.declare_parameter("button_reset", -1).value)
        self.pressed = None  # 押しっぱなしの間は 1 回だけ送る
        self.reset_down = False
        self.choice_pub = self.create_publisher(String, "/branch_choice", 10)
        self.reset_pub = self.create_publisher(Empty, "/toponav_reset", 10)
        self.create_subscription(Joy, "/joy", self.joy_callback, 10)
        self.get_logger().info("十字キー 左/上/右 = 分岐の左/直進/右" + (f"，buttons[{self.button_reset}] = 位置推定をやり直す" if self.button_reset >= 0 else "(位置推定のやり直しは ros2-controller の Y)"))

    def joy_callback(self, msg: Joy) -> None:
        lr = msg.axes[self.axis_lr] if len(msg.axes) > self.axis_lr else 0.0
        ud = msg.axes[self.axis_ud] if len(msg.axes) > self.axis_ud else 0.0
        key = "L" if lr > 0.5 else "R" if lr < -0.5 else "S" if ud > 0.5 else None
        if key is not None and key != self.pressed:
            self.choice_pub.publish(String(data=key))
            self.get_logger().info(f"/branch_choice <- {key}")
        self.pressed = key
        if 0 <= self.button_reset < len(msg.buttons):
            down = bool(msg.buttons[self.button_reset])
            if down and not self.reset_down:
                self.reset_pub.publish(Empty())
                self.get_logger().info("/toponav_reset")
            self.reset_down = down


def main() -> None:
    rclpy.init()
    node = BranchButtons()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
