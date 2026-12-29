#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import math
import re
import sys
from pathlib import Path
from typing import Tuple
import time
from ament_index_python.packages import get_package_share_directory

# 起動が長いので段階ごとにログを出す(2026-11-28)。ノードができる前は rclpy のロガーが使えないので print
_T0 = time.monotonic()
print("[navigation] 起動 1/4: torch / CLIP / OmniVLA を import 中…", flush=True)

import clip
import cv2
import numpy as np
import torch
from PIL import Image as PILImage

from OmniVLA.inference.utils_policy import (
    load_model,
    transform_images_PIL_mask,
)
from .preprocess import build_mask, build_omnivla_edge_inputs, image_to_cv2, load_yaml
from .stop_hold import StopHold
from .toponav import TopologicalNavigator
from .travel_meter import TravelMeter
from .yaw_rate_control import OdomSpeed, VisualGyro, YawRateController, strip_of
from .visualize import render_debug_image, to_image_msg

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as NavPath
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Empty, Float32, Float32MultiArray, Int32, String


print(f"[navigation] 起動 1/4: import 完了 ({time.monotonic() - _T0:.1f}s)", flush=True)

STOP_RE = re.compile(r"\bstop\b", re.I)  # 止まれの指示("Stop at the white line" など言い回しは自由)


class OmniVLANavigationNode(Node):
    def __init__(
        self,
        nav_config_path: Path,
        preprocess_config_path: Path,
        package_share_dir: Path,
    ) -> None:
        super().__init__("navigation")

        self.autonomous_flag = False
        self.context_queue = []
        self.frame_history = []
        self.obs_image = None
        self.obs_image_bgr = None
        self.obs_image_stamp = None  # 画像のヘッダの時刻[s](カメラで回る速さを測るのに使う)
        self.last_linear_vel = None
        # 止まれ: 自律走行中に止まれの指示("stop" を含む指示)が一度出たら /cross までその指示を保持する
        # (停止ノードは見た目がほぼ同じで、止まりきる前に位置推定が区間を抜けると走り抜けてしまうため)。
        # 保持するのは指示の文だけで、動くかどうかはモデルが決める(白線で前のロボットに続いて詰める)
        self.stop_latched = False
        self.latched_prompt = None
        self.latched_end = None    # 保持した止まれの区間の最後のノード(トポマップ)
        self.latched_next = None   # その区間の次の指示
        # /cross: 保持した止まれの区間の次の指示(横断歩道を渡る指示など)に切り替える。
        # 位置推定が止まれの区間を抜けたら(トポマップが無いときは止まれ以外が cross_release_sec 続いたら)地図の指示に戻す
        self.cross_override = False
        self.cross_prompt = None
        self.cross_until = None
        self.crossed_end = -1      # /cross で渡った止まれの区間の最後のノード。推定が戻ってもその区間では保持し直さない
        self.crossed_next = None   # その区間の次の指示(推定が戻ったときもこちらを出す)
        self.cross_moving_sec = 0.0  # /cross の後に動いていた時間[s](止まって待っている間は数えない)
        self.prev_toponav_index = None
        self.toponav_reset_pending = False  # /toponav_reset の直後は止まっていても 1 回推定する
        self.non_stop_since = None
        self.encoded_prompt = None
        self.package_share_dir = package_share_dir
        self.nav_config_path = Path(nav_config_path)
        self.preprocess_config_path = Path(preprocess_config_path)
        self.weights_info = {}

        self.nav_cfg = load_yaml(nav_config_path)
        self.preprocess_cfg = load_yaml(preprocess_config_path)

        self.init_params()
        t = time.monotonic()
        self.get_logger().info(f"起動 2/4: モデルと重みを読み込み中… ({self.nav_cfg.get('weights_path', '')})")
        self.init_model()
        self.init_model_modality()
        self.get_logger().info(f"起動 2/4: モデル読み込み完了 ({time.monotonic() - t:.1f}s, device={self.device})")
        t = time.monotonic()
        if bool(self.nav_cfg.get("use_toponav", False)):
            self.get_logger().info("起動 3/4: トポマップ(位置推定)を読み込み中…")
        self.init_toponav()
        if self.toponav is not None:
            self.get_logger().info(f"起動 3/4: トポマップ読み込み完了 ({time.monotonic() - t:.1f}s)")
        else:
            self.get_logger().info("起動 3/4: トポマップは使わない(use_toponav: false)")
        self.first_image_logged = False
        self.history_logged = False
        self.first_path_logged = False

        self.image_sub = self.create_subscription(Image, "/image_raw", self.image_callback, 10)
        self.autonomous_sub = self.create_subscription(Bool, "/autonomous", self.autonomous_callback, 10)
        self.prompt_sub = self.create_subscription(String, "/prompt", self.prompt_callback, 10)
        self.cross_sub = self.create_subscription(Empty, "/cross", self.cross_callback, 10)
        # 2026-11-28: コントローラのボタン(buttons[3])で位置推定をその場でやり直す
        self.toponav_reset_sub = self.create_subscription(Empty, "/toponav_reset", self.toponav_reset_callback, 10)
        # 2026-12-18: 分岐路の実験。/branch_choice("L"/"S"/"R"，十字キーの branch_buttons から)で，
        # 今の推定ノードでよく使われる左・直進・右の指示(branch_prompts_path の表)に替える
        self.branch_sub = self.create_subscription(String, "/branch_choice", self.branch_choice_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.path_pub = self.create_publisher(NavPath, "/path", 10)
        self.debug_image_pub = self.create_publisher(Image, "/debug_image", 10)
        # トポマップで決めた指示を音声案内(voice_node)にも流す
        self.prompt_pub = self.create_publisher(String, "/prompt", 10)
        # バグ取り用(2026-11-06): 位置推定のノード番号・スコア(min_score 未満も毎回)と，実際にモデルに渡している指示(止まれの保持・ボタン後の指示を反映)
        self.toponav_node_pub = self.create_publisher(Int32, "/toponav_node", 10)
        self.toponav_score_pub = self.create_publisher(Float32, "/toponav_score", 10)
        self.effective_prompt_pub = self.create_publisher(String, "/effective_prompt", 10)

        # 解析用(2026-12-04): 起動時の設定一式を JSON で流す(後から記録を始めても入るよう transient_local，10 秒ごとにも流し直す)と，
        # 推論ごとの制御の中身(CONTROL_FIELDS の順)。bag だけでどの設定・重み・地図で走ったか，PI と止まる予測の保持が何をしたかを追える
        self.config_pub = self.create_publisher(
            String, "/navvla/config", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        )
        self.control_pub = self.create_publisher(Float32MultiArray, "/navvla/control", 10)
        self.config_msg = String(data=json.dumps(self.build_config_info(), ensure_ascii=False, default=str))
        self.config_pub.publish(self.config_msg)
        self.config_timer = self.create_timer(10.0, lambda: self.config_pub.publish(self.config_msg))

        self.timer = self.create_timer(self.interval_ms / 1000.0, self.timer_callback)
        self.get_logger().info(
            f"起動 4/4: 準備完了 (起動から {time.monotonic() - _T0:.1f}s)。/image_raw と /autonomous を待っています"
        )

    def init_params(self) -> None:
        self.context_size = self.nav_cfg.get("context_size", 5)
        self.waypoint_spacing = self.nav_cfg.get("metric_waypoint_spacing", 0.1)
        self.waypoint_select = self.nav_cfg.get("waypoint_select", 4)
        self.linear_max_vel = self.nav_cfg.get("linear_max_vel", 0.3)
        self.angular_max_vel = self.nav_cfg.get("angular_max_vel", 0.3)
        # 予測点への方位角から出した角速度に掛ける倍率。1.0 で従来どおり。
        # 方位角 θ の点を弧で通るには向きが 2θ 変わる(×2)、ロボットは指令 ω の約 0.57 倍しか回らない(11/07 bag)
        self.angular_gain = float(self.nav_cfg.get("angular_gain", 1.0))
        # 2026-12-02: ω をモデルが出した点の向きの変化から出す(向きの変化 / その点までの時間)。true のとき angular_gain は使わない。
        # 方位から出す式は，学習の位置(LIO のセンサー)が車軸より前にあって回ると横へ振られるため，
        # 必要な向きの変化に対して 0.15〜0.4 m/s で 3 倍，1 m/s で 1.5 倍の ω を出していた(11/29 の手動の周回，EXPERIMENT_LOG)
        self.omega_from_heading = bool(self.nav_cfg.get("omega_from_heading", False))
        # 2026-12-12: その場で回る予測を捨てない向きの変化のしきい値[deg](0 で切)。action_to_waypoints_and_cmd_vel を参照
        self.spin_min_deg = float(self.nav_cfg.get("spin_min_deg", 0.0))
        # 2026-12-18: Pure Pursuit の先読み距離[m]。0 で使わない(従来どおり omega_from_heading など)
        self.pp_lookahead_m = float(self.nav_cfg.get("pp_lookahead_m", 0.0))
        # 2026-12-18: false なら位置推定はするが，指示は地図から決めない(分岐路の実験: 指示は /branch_choice だけ)
        self.toponav_prompt_from_map = bool(self.nav_cfg.get("toponav_prompt_from_map", True))
        self.branch_prompts = None
        if self.nav_cfg.get("branch_prompts_path"):
            bp = self.package_share_dir / str(self.nav_cfg["branch_prompts_path"])
            self.branch_prompts = json.load(open(bp, encoding="utf-8"))["nodes"]
            self.get_logger().info(f"分岐の指示の表: {bp} ({len(self.branch_prompts)} ノード)")
        # 2026-12-18: 十字キーで場所によらない決まった指示にする({L: ..., S: ..., R: ...})。あれば branch_prompts_path の表より優先し，位置推定を待たない
        self.branch_fixed_prompts = {str(k).upper(): str(v) for k, v in (self.nav_cfg.get("branch_fixed_prompts") or {}).items()}
        if self.branch_fixed_prompts:
            self.get_logger().info(f"十字キーの指示(固定): {self.branch_fixed_prompts}")
        # 2026-12-05: ω を 1 点目だけでなく先の点からも出し，いちばん大きく曲がるものを使う(1 で従来どおり 1 点目だけ)。
        # 12/05 12:19 の左折で経路は 4.8 秒先で 50〜70° 曲がるのに，1 点目(0.6 秒先)の向きは 3〜10° で ω 0.1〜0.3 rad/s しか出ず大回りした。
        # 場面ごとに合う点が違う(曲がり始めは先の点，曲がっている最中は手前の点)ので，点を決め打ちせず最大を取る
        self.omega_lookahead_points = int(self.nav_cfg.get("omega_lookahead_points", 1))
        # 2026-12-05: 経路の向きの変化(先の curve_lookahead_points 点のうち最大)が curve_slow_deg を超えたら減速する。
        # 速さの上限 = linear_max_vel x curve_slow_deg / 向きの変化(下限 curve_min_vel)。0 で無効
        self.curve_slow_deg = float(self.nav_cfg.get("curve_slow_deg", 0.0))
        self.curve_min_vel = float(self.nav_cfg.get("curve_min_vel", 0.4))
        self.curve_lookahead_points = int(self.nav_cfg.get("curve_lookahead_points", 8))
        # 2026-12-02: ω 優先の減速＋カメラで測った回る速さの PI(yaw_rate_control.py)。false で従来どおり
        self.yaw_ctrl = None
        if bool(self.nav_cfg.get("yaw_ctrl_enable", False)):
            self.yaw_ctrl = YawRateController(
                kp=float(self.nav_cfg.get("yaw_ctrl_kp", 0.5)),
                ki=float(self.nav_cfg.get("yaw_ctrl_ki", 1.0)),
                i_max=float(self.nav_cfg.get("yaw_ctrl_i_max", 0.3)),
                err_max=math.radians(float(self.nav_cfg.get("yaw_ctrl_err_max_deg", 15.0))),
                wheel_max=float(self.nav_cfg.get("yaw_ctrl_wheel_max", 0.98)),
                tread=float(self.nav_cfg.get("yaw_ctrl_tread", 0.4615)),
                w_max=float(self.nav_cfg.get("angular_max_vel", 1.0)),
            )
            self.visual_gyro = VisualGyro(min_resp=float(self.nav_cfg.get("yaw_ctrl_min_resp", 0.2)))
            # 2026-12-22: /Odometry(FAST-LIO)で直近 0.5 秒の速さがこれ未満なら「実際は止まっている」として PI を使わない(I もためない)。
            # 非常停止などで止まっている間に I 項が上限までたまり，動き出しで大きく回るのを防ぐ。0 で無効。/Odometry が無い・1 秒来ないときは従来どおり
            self.yaw_ctrl_min_move_vel = float(self.nav_cfg.get("yaw_ctrl_min_move_vel", 0.05))
            self.odom_speed = OdomSpeed(window=0.5, stale=1.0)
            self.not_moving_logged = False
            self.odom_sub = self.create_subscription(Odometry, "/Odometry", self.odom_callback, 10)
        self.path_frame_id = self.nav_cfg.get("path_frame_id", "base_link")
        self.modality_id = self.nav_cfg.get("modality_id", 3)
        self.interval_ms = self.nav_cfg.get("interval_ms", 100)
        # 学習の waypoint_spacing と同じ値。過去画像も予測点も interval_ms の何周期おきかを表す
        self.context_spacing = int(self.nav_cfg.get("context_spacing", 1))
        # /cross から渡る指示を出すのは、動いている時間でこの秒数まで(止まって待っている間は数えない)。
        # 推定が止まれの区間を超えないままだと次の止まれを保持できず走り抜けるので、超えたら地図の指示に戻す
        # (まだ止まれの区間なら止まり直す)。2026-11-05 本人と 20 秒に
        self.cross_max_sec = float(self.nav_cfg.get("cross_max_sec", 20.0))
        # 2026-12-05: /cross の後，この距離[m]進むまでは推定が止まれの区間を抜けても渡る指示を解除しない(0 で従来どおり)。
        # 12/05 11:35 の bag で /cross の 1 秒後に推定が 347→2228 へ飛び，解除→その先の止まれ(367)を保持して同じ横断歩道で 2 回押した
        self.cross_min_move_m = float(self.nav_cfg.get("cross_min_move_m", 0.0))
        # 止まれの区間が続く(白線→横断歩道)ときも 1 回の /cross でまとめて渡る。false で従来どおり区間ごとに 1 回
        self.cross_merge_stops = bool(self.nav_cfg.get("cross_merge_stops", False))
        self.cross_travel = TravelMeter(scale=float(self.nav_cfg.get("cmd_distance_scale", 0.935)))
        # 停止以外の指示がこの秒数続いたら横断の上書きを解除する(トポマップを使わないとき)
        self.cross_release_sec = float(self.nav_cfg.get("cross_release_sec", 3.0))
        # 予測点(waypoint_select)までの距離[m]がこれ未満なら止める。0 で無効
        self.stop_distance = float(self.nav_cfg.get("stop_distance", 0.0))
        # 予測した経路(全点)が今の位置からこの距離[m]以内なら止める。0 で無効。
        # 4.8 秒(8 点 x 0.6 秒)で 0.3 m = 平均 0.06 m/s 以下のじわじわ進む経路を採用しない(学習の zero_stop_m と同じ考え方)
        self.stop_path_m = float(self.nav_cfg.get("stop_path_m", 0.0))
        # 止まる予測を保つ(2026-11-26，stop_hold.py)。止まる予測が出たら stop_hold_sec 秒は止め，
        # 進む予測が go_confirm_sec 秒以上続いたときだけ動き出す。どちらも 0 で無効
        self.stop_hold = StopHold(
            float(self.nav_cfg.get("stop_hold_sec", 0.0)), float(self.nav_cfg.get("go_confirm_sec", 0.0))
        )

        modality_to_flags = {
            0: (False, False, False),  # satellite only
            1: (True, False, False),   # pose + satellite
            2: (False, True, False),   # image + satellite
            3: (True, True, True),     # all
            4: (True, False, False),   # pose only
            5: (True, True, False),    # pose + image
            6: (False, True, False),   # image only
            7: (False, False, True),   # language only
            8: (True, False, True),    # language + pose
        }
        self.use_goal_pose, self.use_goal_image, self.use_prompt = modality_to_flags[self.modality_id]

    def init_model(self) -> None:
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        obs_size = self.preprocess_cfg.get("obs_image_size", [96, 96])
        goal_size = self.preprocess_cfg.get("goal_image_size", [96, 96])
        clip_size = self.preprocess_cfg.get("clip_image_size", [224, 224])

        self.obs_size = (obs_size[0], obs_size[1])
        self.goal_size = (goal_size[0], goal_size[1])
        self.clip_size = (clip_size[0], clip_size[1])

        use_mask = self.preprocess_cfg.get("use_mask", False)
        raw_mask_path = str(self.preprocess_cfg.get("mask_path", ""))
        if raw_mask_path:
            mask_path_obj = self.package_share_dir / Path(raw_mask_path)
            mask_path = str(mask_path_obj)
        else:
            mask_path = ""

        self.mask_obs = build_mask(self.obs_size, use_mask, mask_path)
        self.mask_goal = build_mask(self.goal_size, use_mask, mask_path)
        self.mask_clip = build_mask(self.clip_size, use_mask, mask_path)

        weights_path = self.package_share_dir / Path(str(self.nav_cfg.get("weights_path", "")))
        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {weights_path}")

        model_params = {
            "model_type": self.nav_cfg.get("model_type", "omnivla-edge"),
            "len_traj_pred": self.nav_cfg.get("len_traj_pred", 8),
            "learn_angle": self.nav_cfg.get("learn_angle", True),
            "context_size": self.context_size,
            "obs_encoder": self.nav_cfg.get("obs_encoder", "efficientnet-b0"),
            "obs_encoding_size": self.nav_cfg.get("obs_encoding_size", 1024),
            "late_fusion": self.nav_cfg.get("late_fusion", False),
            "mha_num_attention_heads": self.nav_cfg.get("mha_num_attention_heads", 4),
            "mha_num_attention_layers": self.nav_cfg.get("mha_num_attention_layers", 4),
            "mha_ff_dim_factor": self.nav_cfg.get("mha_ff_dim_factor", 4),
            "clip_type": self.preprocess_cfg.get("clip_model", "ViT-B/32"),
        }

        self.model, self.text_encoder, _ = load_model(str(weights_path), model_params, self.device)
        self.model = self.model.to(self.device).eval()
        self.text_encoder = self.text_encoder.to(self.device).eval()
        # どの重みで動いているかを取り違えないよう，名前だけでなく大きさ・更新日時・md5 の先頭も出す(2026-12-03)
        st = weights_path.stat()
        with weights_path.open("rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        self.get_logger().info(
            f"重み: {weights_path.name} (model_type={self.nav_cfg.get('model_type', '')}，{st.st_size / 1e6:.0f} MB，"
            f"更新 {time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))}，md5 {md5[:8]}…) 場所 {weights_path}"
        )
        self.weights_info = {
            "path": str(weights_path), "size": st.st_size, "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            "md5": md5,
        }

    def init_model_modality(self) -> None:
        if self.use_goal_image:
            goal_image_path = self.package_share_dir / Path(
                str(self.nav_cfg.get("goal_image_path", "OmniVLA/inference/goal_img.jpg"))
            )
            goal_pil = PILImage.open(goal_image_path).convert("RGB").resize(self.goal_size)
        else:
            goal_pil = PILImage.new("RGB", self.goal_size, color=(0, 0, 0))

        if self.use_goal_pose:
            raw_goal_pose = self.nav_cfg.get("goal_pose", [0.0, 0.0, 1.0, 0.0])
            goal_pose = [float(v) for v in raw_goal_pose]
        else:
            goal_pose = [0.0, 0.0, 1.0, 0.0]

        self.latest_prompt = "Stop at the white line"
        self.update_text_feature()

        self.satellite_current = PILImage.new("RGB", (352, 352), color=(0, 0, 0))
        self.satellite_goal = PILImage.new("RGB", (352, 352), color=(0, 0, 0))

        self.goal_image_tensor = transform_images_PIL_mask(goal_pil, self.mask_goal).to(self.device)
        self.goal_pose_tensor = torch.tensor([goal_pose], dtype=torch.float32, device=self.device)
        self.modality_tensor = torch.tensor([self.modality_id], dtype=torch.long, device=self.device)

    def autonomous_callback(self, msg: Bool) -> None:
        self.autonomous_flag = bool(msg.data)
        self.get_logger().info(f"Autonomous mode: {self.autonomous_flag}")
        self.stop_hold.reset()  # 自律を入れ直したら前の停止を持ち越さない
        if self.yaw_ctrl is not None:  # 回る速さの制御のためた分・前の画像も持ち越さない
            self.yaw_ctrl.reset()
            self.visual_gyro.reset()
        if not self.autonomous_flag and (self.stop_latched or self.cross_override):
            # 手動に切り替えたら保持・横断をやめる(人が動かすので)
            self.stop_latched = False
            self.cross_override = False
            self.get_logger().info("Stop latch / cross cleared (manual mode)")
            if self.use_prompt:
                self.update_text_feature()

    def init_toponav(self) -> None:
        # トポマップ(PlaceNet 特徴)上のベイズフィルタで現在ノードを推定し、そのノードの指示を言語指示にする
        self.toponav = None
        self.toponav_index = None
        if not bool(self.nav_cfg.get("use_toponav", False)):
            return
        share = self.package_share_dir
        self.toponav = TopologicalNavigator(
            topomap_path=share / str(self.nav_cfg["topomap_path"]),
            image_dir=share / str(self.nav_cfg["topomap_image_dir"]),
            weight_path=share / str(self.nav_cfg["placenet_weight_path"]),
            device=self.device,
            image_size=self.goal_size,
            crop_size=int(self.nav_cfg.get("toponav_crop_size", 0)),
            delta=float(self.nav_cfg.get("toponav_delta", 5.0)),
            window_lower=int(self.nav_cfg.get("toponav_window_lower", 0)),
            window_upper=int(self.nav_cfg.get("toponav_window_upper", 2)),
            window_radius=int(self.nav_cfg.get("toponav_window_radius", 2)),
            search_radius=int(self.nav_cfg.get("toponav_search_radius", 0)),
        )
        self.toponav_min_score = float(self.nav_cfg.get("toponav_min_score", 0.4))
        # 2026-12-02: 位置推定を前へ進めるのは，前に進めてから toponav_advance_m 以上進んだ更新だけにする(観測は毎回)。
        # 0 なら従来どおり毎回進める。進んだ距離は /cmd_vel(自律でも手動でも出ている)の積分。
        # 11/29 の実機で屋根付きの道の人の列で推定だけ 12 ノード先へ進み「Turn left and stop」が早く出た対策。
        # オフライン評価(vla-nav-experiments EXPERIMENT_LOG 33)で 0.25 を選んだ。
        self.toponav_advance_m = float(self.nav_cfg.get("toponav_advance_m", 0.0))
        self.travel = TravelMeter(scale=float(self.nav_cfg.get("cmd_distance_scale", 0.935)))
        self.cmd_sub = self.create_subscription(Twist, "/cmd_vel", self.cmd_vel_callback, 10)
        self.get_logger().info(
            f"Toponav loaded: nodes={len(self.toponav.nodes)}, advance every {self.toponav_advance_m:.2f} m"
            + (" (従来どおり毎回)" if self.toponav_advance_m <= 0 else ""))

    def cmd_vel_callback(self, msg: Twist) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        self.travel.on_cmd(now, msg.linear.x)
        self.cross_travel.on_cmd(now, msg.linear.x)

    def update_toponav(self) -> None:
        index, score = self.toponav.estimate_current_node(
            self.obs_image_bgr, advance=self.travel.take(self.toponav_advance_m))
        self.toponav_node_pub.publish(Int32(data=int(index)))
        self.toponav_score_pub.publish(Float32(data=float(score)))
        if score < self.toponav_min_score:
            return  # 推定が定まるまでは指示を変えない
        if index != self.toponav_index:
            self.toponav_index = index
            self.get_logger().info(f"Toponav node={index} score={score:.2f}", throttle_duration_sec=2.0)
        if not self.toponav_prompt_from_map:
            return  # 分岐路の実験: 指示は /branch_choice で替える
        prompt = self.toponav.nodes[index].prompt
        if prompt != self.latest_prompt:
            self.prompt_pub.publish(String(data=prompt))
        self.set_prompt(prompt)

    def branch_choice_callback(self, msg: String) -> None:
        """十字キー: branch_fixed_prompts があればその決まった指示に，無ければ今の推定ノードで学習データによく使われた左(L)・直進(S)・右(R)の指示に替える"""
        c = str(msg.data).strip().upper()[:1]
        if c not in ("L", "S", "R"):
            self.get_logger().warn(f"/branch_choice: '{msg.data}' は L/S/R ではない")
            return
        if self.branch_fixed_prompts.get(c):
            prompt = self.branch_fixed_prompts[c]
            self.get_logger().info(f"分岐 {c}: '{prompt}'(固定)")
            self.prompt_pub.publish(String(data=prompt))
            self.set_prompt(prompt)
            return
        if self.branch_prompts is None or self.toponav_index is None:
            self.get_logger().warn(f"/branch_choice {c}: 位置推定がまだ(表 {'なし' if self.branch_prompts is None else 'あり'})。Y で位置推定してから押す")
            return
        row = self.branch_prompts[min(int(self.toponav_index), len(self.branch_prompts) - 1)]
        prompt = str(row.get(c, ""))
        if not prompt:
            self.get_logger().warn(f"/branch_choice {c}: ノード {self.toponav_index} の近くでは学習データにこの向きの指示が無い。指示は替えない")
            return
        self.get_logger().info(f"分岐 {c} @ノード {self.toponav_index}: '{prompt}'({row.get('n' + c)} 枚/{row.get('laps' + c)} 周)")
        self.prompt_pub.publish(String(data=prompt))
        self.set_prompt(prompt)

    def toponav_reset_callback(self, msg: Empty) -> None:
        """位置推定をその場でやり直す。信念を捨て，次の画像で全ノードとの近さから推定し直す"""
        if self.toponav is None:
            self.get_logger().info("/toponav_reset ignored: use_toponav is false")
            return
        prev = self.toponav_index
        self.toponav.reset()
        self.toponav_index = None
        self.prev_toponav_index = None  # 前の推定からの飛び越し判定(止まれの区間)をしない
        self.toponav_reset_pending = True
        self.get_logger().info(f"Toponav reset: node {prev} -> 次の画像で推定し直します")

    def prompt_callback(self, msg: String) -> None:
        if self.toponav is not None:
            return  # 指示はトポマップから決める(自分が流した /prompt も届くので無視する)
        self.set_prompt(str(msg.data))

    @staticmethod
    def is_stop(prompt: str) -> bool:
        return bool(STOP_RE.search(prompt or ""))

    def stop_block(self, index):
        """index のノードから同じ指示が続く区間の最後のノードと、その次の指示。トポマップが無ければ (None, None)"""
        if self.toponav is None or index is None:
            return None, None
        nodes = self.toponav.nodes
        end = index
        while end + 1 < len(nodes) and nodes[end + 1].prompt == nodes[index].prompt:
            end += 1
        return end, (nodes[end + 1].prompt if end + 1 < len(nodes) else None)

    def set_prompt(self, prompt: str) -> None:
        self.latest_prompt = prompt
        if self.cross_override:
            if self.cross_until is not None:
                # 位置推定が保持した止まれの区間を抜けたら地図の指示に戻す
                if (
                    self.toponav_index is not None
                    and self.toponav_index > self.cross_until
                    and self.cross_travel.moved >= self.cross_min_move_m
                ):
                    self.cross_override = False
                    self.get_logger().info(
                        f"Cross released: passed the stop section (node {self.toponav_index}, moved {self.cross_travel.moved:.1f} m)")
            else:
                now = self.get_clock().now().nanoseconds * 1e-9
                if self.is_stop(prompt):
                    self.non_stop_since = None
                elif self.non_stop_since is None:
                    self.non_stop_since = now
                elif now - self.non_stop_since >= self.cross_release_sec:
                    self.cross_override = False
                    self.non_stop_since = None
                    self.get_logger().info("Cross released")
        index, prev = self.toponav_index, self.prev_toponav_index
        self.prev_toponav_index = index
        passed = index is not None and index <= self.crossed_end
        can_latch = self.autonomous_flag and not self.cross_override and not self.stop_latched
        if self.is_stop(prompt) and can_latch and not passed:
            self.latch(index, prompt)
        elif can_latch and self.toponav is not None and index is not None and prev is not None and index > prev + 1:
            # 推定が止まれの区間を飛び越した(止まれを一度も出さずに先へ進んだ)ときも、その区間の止まれを保持する
            for k in range(max(prev + 1, self.crossed_end + 1), index):
                if self.is_stop(self.toponav.nodes[k].prompt):
                    self.get_logger().info(f"Stop section skipped by localization ({prev}->{index}): latch node {k}")
                    self.latch(k, self.toponav.nodes[k].prompt)
                    break
        if self.use_prompt:
            self.update_text_feature()

    def latch(self, index, prompt: str) -> None:
        self.stop_latched = True
        self.latched_prompt = prompt
        self.latched_end, self.latched_next = self.stop_block(index)
        self.get_logger().info(f"Stop latched: '{prompt}' until /cross (next: '{self.latched_next}')")

    def cross_callback(self, msg: Empty) -> None:
        if not self.stop_latched:
            self.get_logger().info("/cross ignored: no stop instruction is held")
            return
        index = self.toponav_index
        if (
            self.latched_end is not None
            and index is not None
            and index > self.latched_end
            and self.is_stop(self.toponav.nodes[index].prompt)
        ):
            # 保持していた止まれより先の止まれの区間に推定がいる(推定が遅れて保持が古いまま残った)ときは、今いる区間を渡る
            self.get_logger().info(f"Latched section {self.latched_end} is behind the estimate {index}: use the current stop section")
            self.latch(index, self.toponav.nodes[index].prompt)
        if self.cross_merge_stops:
            # 2026-12-05(本人: 1 つの横断歩道で /cross は 1 回): 次も止まれ(白線の次の横断歩道など)なら，続く止まれの区間を
            # まとめて 1 回で渡る。渡る指示は続く止まれの区間の次の指示
            while self.latched_end is not None and self.latched_next is not None and self.is_stop(self.latched_next):
                end, nxt = self.stop_block(self.latched_end + 1)
                self.get_logger().info(f"Cross: merge next stop section {self.latched_end + 1}-{end} '{self.latched_next}'")
                self.latched_end, self.latched_next = end, nxt
        if self.latched_end is not None and self.latched_next is not None and self.is_stop(self.latched_next):
            # 次も止まれ(白線の次の横断歩道など): 渡る指示にはせず、次の止まれの区間をそのまま保持する(時間でも場所でも戻さない)
            self.crossed_end = self.latched_end
            self.crossed_next = None
            self.get_logger().info(f"Cross: '{self.latched_prompt}' -> hold next stop '{self.latched_next}'")
            self.latch(self.latched_end + 1, self.latched_next)
            if self.use_prompt:
                self.update_text_feature()
            return
        self.cross_override = True
        self.cross_prompt = self.latched_next or "No language instruction"
        self.cross_until = self.latched_end
        self.cross_moving_sec = 0.0
        self.cross_travel.moved = 0.0
        if self.latched_end is not None:
            self.crossed_end = self.latched_end
            self.crossed_next = self.cross_prompt
        self.non_stop_since = None
        self.stop_latched = False
        self.get_logger().info(f"Cross: '{self.latched_prompt}' -> '{self.cross_prompt}'")
        if self.use_prompt:
            self.update_text_feature()

    def check_cross_timeout(self) -> None:
        """/cross の後、動いている時間で cross_max_sec 経っても渡る指示のままなら地図の指示に戻す(止まれの区間ならもう一度保持する)"""
        if not self.cross_override:
            return
        if self.last_linear_vel:  # 止まって待っている間は数えない
            self.cross_moving_sec += self.interval_ms / 1000.0
        if self.cross_moving_sec < self.cross_max_sec:
            return
        self.cross_override = False
        # 2026-12-05: 前は crossed_end = -1 にして，推定が遅れて止まれの区間に残っていると保持し直していた(同じ横断歩道で 2 回押す)。
        # 動いて cross_max_sec 経てば渡っているので，渡った区間(crossed_end まで)は保持し直さない。その先の止まれは今までどおり保持する
        self.get_logger().info(f"Cross timed out ({self.cross_max_sec:.0f}s moving): back to the map instruction")
        self.set_prompt(self.latest_prompt)

    def effective_prompt(self) -> str:
        if self.cross_override:
            return self.cross_prompt
        if self.stop_latched:
            return self.latched_prompt
        if (
            self.crossed_next is not None
            and self.toponav_index is not None
            and self.toponav_index <= self.crossed_end
            and self.is_stop(self.latest_prompt)
        ):
            return self.crossed_next  # 渡った区間に推定が少し戻っても止まれは出さない
        return self.latest_prompt

    def image_callback(self, msg: Image) -> None:
        if not self.first_image_logged:
            self.first_image_logged = True
            self.get_logger().info(f"/image_raw を受信 ({msg.width}x{msg.height})")
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape((int(msg.height), int(msg.width), 3))
        self.obs_image_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.obs_image_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        cv_image = image_to_cv2(msg, self.clip_size)
        self.obs_image = PILImage.fromarray(cv_image[:, :, ::-1])
        debug_img = render_debug_image(cv_image, self.effective_prompt())
        self.debug_image_pub.publish(to_image_msg(debug_img, msg.header.stamp))


    def timer_callback(self) -> None:
        # 位置推定は自律走行していない間も回す(スタート地点まで手で動かす間に推定を収束させる)。
        # 自律走行で止めている間は進めない(遷移モデルで信念が前に流れ、停止ノードを抜けて勝手に走り出さないように)
        stopped = self.autonomous_flag and self.last_linear_vel == 0.0
        self.check_cross_timeout()  # 止まっていて位置推定を進めない間も時間は見る
        if self.toponav is not None and self.obs_image_bgr is not None and (not stopped or self.toponav_reset_pending):
            self.toponav_reset_pending = False
            self.update_toponav()
        if self.encoded_prompt is not None:
            self.effective_prompt_pub.publish(String(data=self.encoded_prompt))
        if not self.autonomous_flag or self.obs_image is None:
            return

        # 学習と同じく context_spacing 周期おきの過去画像を使う(5Hz・spacing 3 なら 0.6 秒おき)
        history_len = self.context_size * self.context_spacing + 1
        self.frame_history.append(self.obs_image.resize(self.obs_size))
        if len(self.frame_history) > history_len:
            self.frame_history.pop(0)
        if len(self.frame_history) < history_len:
            if not self.history_logged:
                self.history_logged = True
                wait = (history_len - len(self.frame_history)) * self.interval_ms / 1000.0
                self.get_logger().info(f"過去画像を集めています({history_len} 枚，あと約 {wait:.1f}s で /path を出し始めます)")
            return
        self.context_queue = self.frame_history[:: self.context_spacing]

        obs_images, map_images, cur_large_img = build_omnivla_edge_inputs(
            context_queue=self.context_queue,
            current_image=self.obs_image,
            mask_obs=self.mask_obs,
            mask_clip=self.mask_clip,
            satellite_current=self.satellite_current,
            satellite_goal=self.satellite_goal,
            clip_size=self.clip_size,
            device=self.device,
        )

        with torch.no_grad():
            action_pred, _, _ = self.model(
                obs_images,
                self.goal_pose_tensor,
                map_images,
                self.goal_image_tensor,
                self.modality_tensor,
                self.feat_text,
                cur_large_img,
            )

        waypoints, linear_vel, angular_vel = self.action_to_waypoints_and_cmd_vel(action_pred)
        v_model, w_model = linear_vel, angular_vel
        stop_pred = linear_vel == 0.0 and angular_vel == 0.0
        held = False
        if self.stop_hold.update(self.get_clock().now().nanoseconds * 1e-9, stop_pred) and not stop_pred:
            linear_vel, angular_vel = 0.0, 0.0  # 進む予測だが，止まる予測を保っている間は止める
            held = True

        self.last_w_meas = None
        if self.yaw_ctrl is not None:
            linear_vel, angular_vel = self.apply_yaw_ctrl(linear_vel, angular_vel)
        self.publish_control(v_model, w_model, stop_pred, held, linear_vel, angular_vel)

        self.publisher_path(waypoints)
        self.publisher_command_velocity(linear_vel, angular_vel)
        if not self.first_path_logged:
            self.first_path_logged = True
            self.get_logger().info(f"最初の /path を出しました (v={linear_vel:.2f} m/s, w={angular_vel:+.2f} rad/s)")


    def measure_yaw_rate(self):
        """カメラ画像の帯の横ずれから，前回の周期からの回る速さ[rad/s]を出す(測れないときは None)"""
        if self.yaw_ctrl is None or self.obs_image_bgr is None or self.obs_image_stamp is None:
            return None
        return self.visual_gyro.update(self.obs_image_stamp, strip_of(self.obs_image_bgr))

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.odom_speed.update(self.get_clock().now().nanoseconds * 1e-9, p.x, p.y)

    def robot_moving(self, linear_vel: float):
        """実際に進んでいるか(/Odometry の速さ)。測れない・無効のときは None"""
        if self.yaw_ctrl_min_move_vel <= 0:
            return None
        s = self.odom_speed.speed(self.get_clock().now().nanoseconds * 1e-9)
        if s is None:
            return None
        moving = s >= self.yaw_ctrl_min_move_vel
        stuck = not moving and linear_vel >= self.yaw_ctrl.stop_v
        if stuck and not self.not_moving_logged:
            self.get_logger().warn(f"進む指令 {linear_vel:.2f} m/s なのに止まっている(/Odometry {s:.2f} m/s): 回る速さの PI を止めます")
        elif not stuck and self.not_moving_logged:
            self.get_logger().info(f"動き出した(/Odometry {s:.2f} m/s): 回る速さの PI を戻します")
        self.not_moving_logged = stuck
        return moving

    def apply_yaw_ctrl(self, linear_vel: float, angular_vel: float) -> Tuple[float, float]:
        w_meas = self.measure_yaw_rate()
        self.last_w_meas = w_meas
        if linear_vel == 0.0 and angular_vel == 0.0:
            self.yaw_ctrl.reset()  # 止まる予測: そのまま止める
            return 0.0, 0.0
        return self.yaw_ctrl.step(linear_vel, angular_vel, w_meas, self.interval_ms / 1000.0,
                                  moving=self.robot_moving(linear_vel))

    # /navvla/control の中身の順(Float32MultiArray.data)。測れなかった値は NaN
    CONTROL_FIELDS = (
        "v_model", "w_model",      # モデルの経路から出した指令(保持・PI の前)
        "stop_pred", "held",       # 止まる予測か(1/0)，進む予測を保持で止めたか(1/0)
        "w_meas",                  # カメラで測った回る速さ[rad/s](直前の周期)
        "p", "i",                  # PI の P 項・I 項[rad/s]
        "v_out", "w_out",          # 送った /cmd_vel
    )

    def publish_control(self, v_model, w_model, stop_pred, held, v_out, w_out) -> None:
        nan = float("nan")
        yc = self.yaw_ctrl
        w_meas = getattr(self, "last_w_meas", None)
        vals = [v_model, w_model, float(stop_pred), float(held),
                nan if w_meas is None else w_meas,
                nan if yc is None else yc.p, nan if yc is None else yc.i,
                v_out, w_out]
        self.control_pub.publish(Float32MultiArray(data=[float(x) for x in vals]))

    def build_config_info(self) -> dict:
        """/navvla/config に流す起動時の設定一式"""
        def md5_of(path):
            try:
                with open(path, "rb") as f:
                    return hashlib.md5(f.read()).hexdigest()
            except OSError:
                return None

        def git_info():
            # ソースの場所: import 元，なければ install の隣の NavVLA
            for d in (Path(__file__).resolve().parent, self.package_share_dir.resolve().parents[3] / "NavVLA"):
                try:
                    run = lambda *a: subprocess.run(["git", "-C", str(d), *a], capture_output=True, text=True, timeout=5)
                    head = run("rev-parse", "HEAD")
                    if head.returncode != 0:
                        continue
                    return {"dir": str(d), "commit": head.stdout.strip(),
                            "branch": run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip(),
                            "dirty": run("status", "--porcelain", "--untracked-files=no").stdout.split("\n")[:-1]}
                except Exception:  # noqa: BLE001
                    continue
            return None

        topomap = self.nav_cfg.get("topomap_path")
        topomap_abs = None
        if topomap:
            q = Path(topomap)
            topomap_abs = q if q.is_absolute() else self.package_share_dir / q
        return {
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "nav_config_path": str(self.nav_config_path),
            "nav_config": self.nav_cfg,
            "preprocess_config_path": str(self.preprocess_config_path),
            "preprocess_config": self.preprocess_cfg,
            "weights": self.weights_info,
            "topomap": None if topomap_abs is None else {
                "path": str(topomap_abs), "md5": md5_of(topomap_abs),
                "nodes": None if self.toponav is None else len(self.toponav.nodes)},
            "control_fields": list(self.CONTROL_FIELDS),
            "git": git_info(),
        }

    def publisher_path(self, waypoints: np.ndarray) -> None:
        msg = NavPath()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.path_frame_id

        for wp in waypoints:
            pose = PoseStamped()
            pose.header = msg.header
            x = float(wp[0]) * self.waypoint_spacing
            y = float(wp[1]) * self.waypoint_spacing
            yaw = math.atan2(float(wp[3]), float(wp[2]))

            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            msg.poses.append(pose)
        
        self.path_pub.publish(msg)

    def publisher_command_velocity(self, linear_vel: float, angular_vel: float) -> None:
        self.last_linear_vel = float(linear_vel)
        twist = Twist()
        twist.linear.x = float(linear_vel)
        twist.angular.z = float(angular_vel)
        self.cmd_pub.publish(twist)

    def action_to_waypoints_and_cmd_vel(self, action_pred: np.ndarray) -> Tuple[np.ndarray, float, float]:
        waypoints = action_pred.float().cpu().numpy()[0]
        selected = max(0, min(self.waypoint_select, waypoints.shape[0] - 1))

        dx, dy, hx, hy = [float(v) for v in waypoints[selected]]
        dt_point = None  # 選んだ点までの時間(向きから ω を出すとき)
        dx *= self.waypoint_spacing
        dy *= self.waypoint_spacing

        eps = 0.1
        # 予測点の間隔は context_spacing 周期。spacing 1 のときの 0.2 秒と同じ関係を保つ
        dt = (self.interval_ms / 1000.0) * self.context_spacing

        # 2026-12-12: その場で回る予測(位置はほぼ動かず，向きだけ変わる)を止まる予測として捨てない(12/11 津田沼の U ターン)。
        # 選んだ点が eps 未満でも，どこかの点の向きが spin_min_deg 以上変わっていれば，並進 0・向きの変化をその点までの時間で割った ω で回る。
        # 止まる判定(stop_distance・stop_path_m)より先に見る。spin_min_deg 0 で切(従来どおり)
        spin_w = None
        if self.pp_lookahead_m <= 0 and self.omega_from_heading and self.spin_min_deg > 0 and abs(dx) < eps and abs(dy) < eps:
            psi = np.arctan2(waypoints[:, 3], waypoints[:, 2])
            k = int(np.argmax(np.abs(psi)))
            if abs(float(psi[k])) >= math.radians(self.spin_min_deg):
                spin_w = float(psi[k]) / (dt * (k + 1))

        if spin_w is None:
            if math.hypot(dx, dy) < self.stop_distance:
                return waypoints, 0.0, 0.0
            if self.stop_path_m > 0 and float(np.hypot(waypoints[:, 0], waypoints[:, 1]).max()) * self.waypoint_spacing <= self.stop_path_m:
                return waypoints, 0.0, 0.0

        # 2026-11-28: 選んだ点が eps 未満でも，経路がその先へ伸びていれば(stop_path_m を超えていれば)止めず，
        # 経路でいちばん遠い点を目指す(速度はその点までの時間で割る)。11/28 の bag で，経路は 0.8〜2.7 m 先まで
        # 伸びているのに 0.6 秒先の点が 0.08 m しかなく，ここで止まり続ける区間があった。
        # 止まっている間の予測は止まった所から加速する形(横断歩道で /cross の後: 0.03,0.04,0.07,0.16,…,0.95 m)なので，
        # 手前の点では 0.07 m/s にしかならず，止まっている限りずっとその形が出る。遠い点なら平均の速さ(0.2 m/s)で動き出す。
        # 止まれの指示の間はしない(横断歩道前の止まる予測が 4.8 秒で 0.4〜1.0 m 進む形で，先読みすると止まらない)
        if spin_w is None and abs(dx) < eps and abs(dy) < eps and not self.is_stop(self.effective_prompt()):
            dist = np.hypot(waypoints[:, 0], waypoints[:, 1]) * self.waypoint_spacing
            k = int(np.argmax(dist))
            if k > selected and dist[k] >= eps:
                dx = float(waypoints[k][0]) * self.waypoint_spacing
                dy = float(waypoints[k][1]) * self.waypoint_spacing
                hx, hy = float(waypoints[k][2]), float(waypoints[k][3])
                dt *= (k + 1) / (selected + 1)

        if self.pp_lookahead_m > 0 and spin_w is None and not (abs(dx) < eps and abs(dy) < eps):
            # 2026-12-18: Pure Pursuit(本人)。予測した経路(原点から各点を結ぶ折れ線)に沿って pp_lookahead_m 先の点へ向かう円弧。
            # 経路に沿った長さで取るので，予測が円なら曲率はそのまま出る。速さは選んだ点(waypoint_select)まで。
            # 閉ループ再生(sim_navvla/closedloop_sim.py --control pp --lookahead 2.5)と同じ式。PP のときは spin_min_deg の回転は使わない(再生と同じ)
            P = np.vstack([[0.0, 0.0], np.asarray(waypoints[:, :2], dtype=float) * self.waypoint_spacing])
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
            L = min(self.pp_lookahead_m, float(s[-1]))
            lx = float(np.interp(L, s, P[:, 0]))
            ly = float(np.interp(L, s, P[:, 1]))
            linear_vel = max(float(waypoints[selected][0]) * self.waypoint_spacing, 0.0) / dt
            angular_vel = linear_vel * 2.0 * ly / max(lx * lx + ly * ly, 1e-6)
        elif spin_w is not None:
            linear_vel = 0.0
            angular_vel = spin_w
        elif self.omega_from_heading and not (abs(dx) < eps and abs(dy) < eps):
            # 剛体の回転はどの点で見ても同じなので，予測した向きの変化をその点までの時間で割ればよい(倍率なし)
            linear_vel = max(dx, 0.0) / dt
            angular_vel = math.atan2(hy, hx) / dt
            if self.omega_lookahead_points > 1:
                dt_pt = (self.interval_ms / 1000.0) * self.context_spacing  # 予測点 1 つぶんの時間
                for k in range(selected + 1, min(waypoints.shape[0], self.omega_lookahead_points)):
                    w_k = math.atan2(float(waypoints[k][3]), float(waypoints[k][2])) / (dt_pt * (k + 1))
                    if abs(w_k) > abs(angular_vel):
                        angular_vel = w_k
        elif abs(dx) < eps and abs(dy) < eps:
            linear_vel = 0.0
            angular_vel = 0.0
        elif abs(dx) < eps:
            linear_vel = 0.0
            angular_vel = math.copysign(math.pi / (2.0 * dt), dy)
        else:
            linear_vel = dx / dt
            angular_vel = self.angular_gain * math.atan(dy / dx) / dt

        linear_vel = float(np.clip(linear_vel, 0.0, 1.0))
        angular_vel = float(np.clip(angular_vel, -1.0, 1.0))

        if self.curve_slow_deg > 0 and linear_vel > 0:
            n_pts = min(waypoints.shape[0], max(1, self.curve_lookahead_points))
            turn = max(abs(math.atan2(float(waypoints[k][3]), float(waypoints[k][2]))) for k in range(n_pts))
            th = math.radians(self.curve_slow_deg)
            if turn > th:
                # 速さだけ落とす(ω はそのまま = 小さく回る)
                linear_vel = min(linear_vel, max(self.curve_min_vel, float(self.linear_max_vel) * th / turn))

        maxv = float(self.linear_max_vel)
        maxw = float(self.angular_max_vel)
        if abs(linear_vel) <= maxv:
            if abs(angular_vel) <= maxw:
                linear_vel_limit = linear_vel
                angular_vel_limit = angular_vel
            else:
                rd = linear_vel / angular_vel
                linear_vel_limit = maxw * math.copysign(1.0, linear_vel) * abs(rd)
                angular_vel_limit = maxw * math.copysign(1.0, angular_vel)
        else:
            if abs(angular_vel) <= 0.001:
                linear_vel_limit = maxv * math.copysign(1.0, linear_vel)
                angular_vel_limit = 0.0
            else:
                rd = linear_vel / angular_vel
                if abs(rd) >= maxv / maxw:
                    linear_vel_limit = maxv * math.copysign(1.0, linear_vel)
                    angular_vel_limit = maxv * math.copysign(1.0, angular_vel) / abs(rd)
                else:
                    linear_vel_limit = maxw * math.copysign(1.0, linear_vel) * abs(rd)
                    angular_vel_limit = maxw * math.copysign(1.0, angular_vel)

        return waypoints, float(linear_vel_limit), float(angular_vel_limit)

    def update_text_feature(self) -> None:
        prompt = self.effective_prompt() if self.use_prompt else "No language instruction"
        if prompt == self.encoded_prompt:
            return  # 指示が変わっていなければエンコードし直さない
        self.encoded_prompt = prompt
        token = clip.tokenize(prompt, truncate=True).to(self.device)
        with torch.no_grad():
            self.feat_text = self.text_encoder.encode_text(token)


def main() -> int:
    package_share_dir = Path(get_package_share_directory("navvla"))
    config_dir = package_share_dir / "config"

    # launch の nav_config / preprocess_config を受け取る。ファイル名だけなら share/navvla/config から探す
    # (nav_config:=nav_tsudanuma.yaml で津田沼の設定にする)
    parser = argparse.ArgumentParser()
    parser.add_argument("--nav-config", default=str(config_dir / "nav.yaml"))
    parser.add_argument("--preprocess-config", default=str(config_dir / "preprocess.yaml"))
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])

    def resolve(path: str) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute() and not p.exists() and (config_dir / p).exists():
            p = config_dir / p
        if not p.exists():
            raise FileNotFoundError(f"config not found: {path}")
        return p

    nav_config_path = resolve(args.nav_config)
    preprocess_config_path = resolve(args.preprocess_config)

    rclpy.init()
    node = OmniVLANavigationNode(nav_config_path, preprocess_config_path, package_share_dir)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
