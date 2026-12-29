from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image as PILImage
from torchvision import transforms


@dataclass(frozen=True)
class TopologicalNode:
    node_id: int
    image_name: str
    feature: np.ndarray
    edges: Tuple[Dict[str, object], ...]
    prompt: str = "No language instruction"


class TopologicalNavigator:
    def __init__(
        self,
        topomap_path: Path,
        image_dir: Path,
        weight_path: Path,
        device: torch.device,
        image_size: Tuple[int, int],
        crop_size: int = 288,
        delta: float = 5.0,
        window_lower: int = 0,
        window_upper: int = 2,
        window_radius: int = 2,
        search_radius: int = 0,
    ) -> None:
        self.topomap_path = Path(topomap_path)
        self.image_dir = Path(image_dir)
        self.weight_path = Path(weight_path)
        self.device = device
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.crop_size = int(crop_size)
        # windowed mass（ピーク±window_radius ノードの確率質量）算出用の半径
        self.window_radius = int(window_radius)
        # 2026-12-05: 今の推定から ±search_radius ノードの外の信念を 0 にする(0 で無効 = 従来どおり地図全体)。
        # 止まって同じ画像を見続けると，似た遠くのノード(横断歩道どうし・スタートとゴール前)の信念が観測のたびに掛け算で
        # 膨らみ，最後に逆転して 1,800 ノード先へ飛んでいた(12/05 11:35 の bag: 0→1785, 347→2228)
        self.search_radius = int(search_radius)

        # Bayesian filter パラメータ
        self.delta = float(delta)
        self.window_lower = int(window_lower)
        self.window_upper = int(window_upper)
        # 遷移モデル：ウィンドウ内の移動を等確率とする一様分布
        self.transition = np.ones(self.window_upper - self.window_lower, dtype=np.float32)

        # 信念・lambdaは最初のフレームで初期化
        self.belief: Optional[np.ndarray] = None
        self.lambda1: float = 0.0

        self.nodes = self._load_topomap(self.topomap_path)
        self.node_index_by_id = {node.node_id: idx for idx, node in enumerate(self.nodes)}
        self.feature_matrix = np.stack([node.feature for node in self.nodes], axis=0)
        self.model = torch.jit.load(str(self.weight_path), map_location=self.device).eval()
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((85, 85), antialias=True),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @staticmethod
    def _cache_path(topomap_path: Path) -> Path:
        return topomap_path.with_name(topomap_path.name + ".cache.npz")

    @staticmethod
    def _cache_key(topomap_path: Path) -> str:
        st = topomap_path.stat()
        return f"{st.st_size}:{st.st_mtime_ns}"

    @classmethod
    def _load_topomap(cls, topomap_path: Path) -> List[TopologicalNode]:
        """トポマップを読む(2026-11-28)。

        特徴量を YAML に数値で書いているので(つくばは 31 MB・2,430 ノード x 512 次元)，yaml.safe_load(Python 実装)で 65 秒，
        C 実装(CSafeLoader)でも 20 秒かかる。初回に読んだ結果を topomap.yaml.cache.npz に保存し，次からはそれを読む。
        YAML の大きさか更新時刻が変わったら読み直す。
        """
        if not topomap_path.exists():
            raise FileNotFoundError(f"Topomap file not found: {topomap_path}")

        cache_path = cls._cache_path(topomap_path)
        key = cls._cache_key(topomap_path)
        if cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as c:
                    if str(c["key"]) == key:
                        edges_all = json.loads(str(c["edges"]))
                        return [
                            TopologicalNode(
                                node_id=int(i), image_name=str(img), feature=feat, edges=tuple(e), prompt=str(p)
                            )
                            for i, img, feat, e, p in zip(c["ids"], c["images"], c["features"], edges_all, c["prompts"])
                        ]
            except Exception:
                pass  # 壊れたキャッシュは読み直して作り直す

        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        with topomap_path.open("r", encoding="utf-8") as f:
            topomap = yaml.load(f, Loader=loader) or {}
        nodes = cls._parse_nodes(topomap)

        try:
            tmp = cache_path.with_name(cache_path.name + ".tmp.npz")
            np.savez(
                tmp,
                key=np.array(key),
                ids=np.array([n.node_id for n in nodes], dtype=np.int64),
                images=np.array([n.image_name for n in nodes]),
                prompts=np.array([n.prompt for n in nodes]),
                features=np.stack([n.feature for n in nodes]).astype(np.float32),
                edges=np.array(json.dumps([list(n.edges) for n in nodes])),
            )
            tmp.replace(cache_path)
        except OSError:
            pass  # 書けない場所でも動きは同じ(毎回 YAML を読むだけ)
        return nodes

    @staticmethod
    def _parse_nodes(topomap: dict) -> List[TopologicalNode]:
        raw_nodes = topomap.get("nodes", [])
        if not raw_nodes:
            raise ValueError("No nodes found in topomap")

        nodes = []
        for raw_node in raw_nodes:
            feature = np.asarray(raw_node["feature"], dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(feature))
            if norm <= 1e-8:
                raise ValueError(f"Topomap feature has zero norm: node_id={raw_node.get('id')}")
            feature = feature / norm

            edges = tuple(raw_node.get("edges", []))
            if not edges:
                raise ValueError(f"Topomap node must have at least one edge: node_id={raw_node.get('id')}")

            nodes.append(
                TopologicalNode(
                    node_id=int(raw_node["id"]),
                    image_name=str(raw_node["image"]),
                    feature=feature,
                    edges=edges,
                    prompt=str(raw_node.get("prompt", "No language instruction")),
                )
            )
        return nodes

    def _center_crop(self, image_bgr: np.ndarray) -> np.ndarray:
        if self.crop_size <= 0:  # 0 以下は切り出さない(画像全体を使う)
            return image_bgr
        height, width = image_bgr.shape[:2]
        side = min(height, width, self.crop_size)
        top = (height - side) // 2
        left = (width - side) // 2
        return image_bgr[top : top + side, left : left + side]

    def extract_feature(self, image_bgr: np.ndarray) -> np.ndarray:
        cropped = self._center_crop(image_bgr)
        image_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        image_tensor = self.transform(image_rgb).unsqueeze(0).to(self.device, dtype=torch.float32)
        with torch.no_grad():
            feature = self.model(image_tensor)

        feature_np = feature.squeeze(0).detach().cpu().numpy().reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feature_np))
        if norm <= 1e-8:
            raise RuntimeError("PlaceNet returned a zero-norm feature.")
        return feature_np / norm

    def _compute_distances(self, query_feature: np.ndarray) -> np.ndarray:
        # L2正規化済みのためdot積=コサイン類似度 → コサイン距離に変換
        dots = np.clip(np.dot(self.feature_matrix, query_feature), -1.0, 1.0)
        return np.sqrt(2.0 - 2.0 * dots)

    def _observation_likelihood(self, query_feature: np.ndarray) -> np.ndarray:
        return np.exp(-self.lambda1 * self._compute_distances(query_feature))

    def _initialize_belief(self, query_feature: np.ndarray) -> None:
        dists = self._compute_distances(query_feature)
        descriptor_quantiles = np.quantile(dists, [0.025, 0.975])
        self.lambda1 = np.log(self.delta) / (descriptor_quantiles[1] - descriptor_quantiles[0])
        self.belief = np.exp(-self.lambda1 * dists)
        self.belief /= self.belief.sum()

    def _update_belief(self, query_feature: np.ndarray, advance: bool = True) -> None:
        if self.search_radius > 0:
            peak = int(np.argmax(self.belief))
            lo = max(0, peak - self.search_radius)
            hi = min(len(self.belief), peak + self.search_radius + 1)
            self.belief[:lo] = 0.0
            self.belief[hi:] = 0.0
        if advance:
            self._predict()
        # ===== Measurement ステップ：観測尤度でベイズ更新 =====
        self.belief *= self._observation_likelihood(query_feature)
        self.belief /= self.belief.sum()

    def _predict(self) -> None:
        # ===== Prediction ステップ：遷移モデルで信念を前進方向に伝播 =====
        if self.window_lower < 0:
            conv_ind_l = abs(self.window_lower)
            conv_ind_h = len(self.belief) + abs(self.window_lower)
            bel_ind_l, bel_ind_h = 0, len(self.belief)
        else:
            conv_ind_l, conv_ind_h = 0, len(self.belief) - self.window_lower
            bel_ind_l, bel_ind_h = self.window_lower, len(self.belief)

        belief_pad = np.pad(self.belief, len(self.transition) - 1, mode="symmetric")
        conv = np.convolve(belief_pad, self.transition, mode="valid")
        self.belief[bel_ind_l:bel_ind_h] = conv[conv_ind_l:conv_ind_h]

        if self.window_lower > 0:
            self.belief[: self.window_lower] = 0.0

    def estimate_current_node(self, image_bgr: np.ndarray, advance: bool = True) -> Tuple[int, float]:
        """画像から今のノードを推定する。advance=False なら信念を前へ進めず(予測を飛ばし)観測だけで更新する。

        2026-12-02: 予測は 1 回ごとに「とどまる/1 ノード進む」を半々にするので，動いていなくても毎秒 5 ノード進める。
        屋根付きの道のように見分けにくい所で推定がロボットより先へ進む(11/29 の実機で 2 秒に 0.6 m しか
        進まないのに 12 ノード先へ)。呼ぶ側が進んだ距離で advance を決める(navigation.py の toponav_advance_m)。
        """
        query_feature = self.extract_feature(image_bgr)

        if self.belief is None:
            self._initialize_belief(query_feature)
        else:
            self._update_belief(query_feature, advance)

        best_index = int(np.argmax(self.belief))
        return best_index, self._windowed_mass(best_index)

    def _windowed_mass(self, best_index: int) -> float:
        n = len(self.belief)
        lo = max(0, best_index - self.window_radius)
        hi = min(n, best_index + self.window_radius + 1)
        return float(self.belief[lo:hi].sum())

    def reset(self) -> None:
        """信念を初期化する。環境が大きく変わった場合や再スタート時に呼ぶ。"""
        self.belief = None
        self.lambda1 = 0.0

    def select_goal_node(self, current_index: int) -> int:
        current_node = self.nodes[current_index]
        target_id = int(current_node.edges[0].get("target", current_node.node_id))
        return self.node_index_by_id.get(target_id, current_index)

    def load_goal_image(self, node_index: int) -> PILImage.Image:
        image_path = self.image_dir / self.nodes[node_index].image_name
        if not image_path.exists():
            raise FileNotFoundError(f"Topomap image not found: {image_path}")
        return PILImage.open(image_path).convert("RGB").resize(self.image_size)
