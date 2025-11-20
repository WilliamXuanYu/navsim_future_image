from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence

import numpy as np
from PIL import Image
from tqdm import tqdm

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader


CameraName = str


@dataclass
class FutureFrame:
    """Container describing a single future frame with camera metadata."""

    token: str
    timestamp: int
    frame_idx: int
    delta_time_us: int
    ego2global_translation: Sequence[float]
    ego2global_rotation: Sequence[float]
    ego_dynamic_state: Sequence[float]
    cams: Dict[CameraName, Dict[str, Any]]


class OpenSceneLogCache:
    """Utility that lazily loads OpenScene logs and exposes a token index."""

    def __init__(self, meta_root: Path):
        self._meta_root = Path(meta_root)
        self._log_cache: Dict[str, Dict[str, Any]] = {}

    def _load_log(self, log_name: str) -> Dict[str, Any]:
        if log_name in self._log_cache:
            return self._log_cache[log_name]

        pickle_path = self._meta_root / f"{log_name}.pkl"
        if not pickle_path.is_file():
            raise FileNotFoundError(f"未找到 OpenScene 日志文件: {pickle_path}")

        with open(pickle_path, "rb") as fp:
            frames: List[Dict[str, Any]] = pickle.load(fp)

        token_to_frame = {frame["token"]: frame for frame in frames}
        data = {"frames": frames, "token_to_frame": token_to_frame}
        self._log_cache[log_name] = data
        return data

    def get_frame(self, log_name: str, token: str) -> Dict[str, Any]:
        log_data = self._load_log(log_name)
        try:
            return log_data["token_to_frame"][token]
        except KeyError as exc:
            raise KeyError(f"在日志 {log_name} 中找不到 token={token}") from exc

    def get_next_token(self, log_name: str, token: str) -> Optional[str]:
        frame = self.get_frame(log_name, token)
        return frame.get("sample_next")


class FutureFrameFetcher:
    """Aligns NAVSIM frames with OpenScene future frames."""

    def __init__(self, meta_root: Path, sensor_root: Path):
        self._log_cache = OpenSceneLogCache(meta_root)
        self._sensor_root = Path(sensor_root)

    def _load_camera_payload(
        self,
        log_name: str,
        frame_dict: Mapping[str, Any],
        camera_names: Sequence[CameraName],
        load_images: bool,
    ) -> Dict[CameraName, Dict[str, Any]]:
        payload: Dict[CameraName, Dict[str, Any]] = {}
        for camera_name in camera_names:
            if camera_name not in frame_dict["cams"]:
                raise KeyError(f"摄像头 {camera_name} 不存在于日志 {log_name} 的帧 {frame_dict['token']}")

            cam_meta = frame_dict["cams"][camera_name]
            relative_path = Path(cam_meta["data_path"])
            absolute_path = (self._sensor_root / relative_path).resolve()

            camera_payload: Dict[str, Any] = {
                "data_path": str(relative_path),
                "abs_data_path": str(absolute_path),
                "sensor2lidar_rotation": np.asarray(cam_meta["sensor2lidar_rotation"]).tolist(),
                "sensor2lidar_translation": np.asarray(cam_meta["sensor2lidar_translation"]).tolist(),
                "cam_intrinsic": np.asarray(cam_meta["cam_intrinsic"]).tolist(),
                "distortion": np.asarray(cam_meta["distortion"]).tolist(),
            }

            if load_images:
                camera_payload["image"] = np.array(Image.open(absolute_path))

            payload[camera_name] = camera_payload
        return payload

    def get_future_frames(
        self,
        log_name: str,
        start_token: str,
        num_future_frames: int,
        camera_names: Sequence[CameraName],
        load_images: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return ordered future frames starting from the provided start token."""

        results: List[Dict[str, Any]] = []
        current_token = start_token

        for _ in range(num_future_frames):
            next_token = self._log_cache.get_next_token(log_name, current_token)
            if next_token is None:
                break
            next_frame = self._log_cache.get_frame(log_name, next_token)
            cameras = self._load_camera_payload(log_name, next_frame, camera_names, load_images)
            results.append(
                {
                    "token": next_frame["token"],
                    "timestamp": next_frame["timestamp"],
                    "frame_idx": next_frame["frame_idx"],
                    "ego2global_translation": next_frame["ego2global_translation"],
                    "ego2global_rotation": next_frame["ego2global_rotation"],
                    "ego_dynamic_state": next_frame["ego_dynamic_state"],
                    "cams": cameras,
                }
            )
            current_token = next_token
        return results


class FutureVideoManifestBuilder:
    """Helper that iterates over NAVSIM scenes and materializes future frame metadata."""

    def __init__(
        self,
        navsim_log_path: Path,
        navsim_sensor_path: Path,
        openscene_meta_root: Path,
        openscene_sensor_root: Path,
        scene_filter: SceneFilter,
        camera_names: Sequence[CameraName],
        sensor_config: Optional[SensorConfig] = None,
        load_images: bool = False,
    ):
        self._scene_filter = scene_filter
        self._camera_names = camera_names
        self._load_images = load_images
        self._fetcher = FutureFrameFetcher(openscene_meta_root, openscene_sensor_root)
        self._scene_loader = SceneLoader(
            data_path=navsim_log_path,
            original_sensor_path=navsim_sensor_path,
            scene_filter=scene_filter,
            sensor_config=sensor_config or SensorConfig.build_no_sensors(),
        )

    def build_manifest(self) -> Dict[str, Dict[str, Any]]:
        manifest: Dict[str, Dict[str, Any]] = {}
        history_anchor = self._scene_filter.num_history_frames - 1

        for scene_token in tqdm(self._scene_loader.tokens_stage_one, desc="构建未来视频索引"):
            frame_list = self._scene_loader.scene_frames_dicts[scene_token]
            anchor_frame = frame_list[history_anchor]

            future_frames = self._fetcher.get_future_frames(
                log_name=anchor_frame["log_name"],
                start_token=anchor_frame["token"],
                num_future_frames=self._scene_filter.num_future_frames,
                camera_names=self._camera_names,
                load_images=self._load_images,
            )

            anchor_timestamp = anchor_frame["timestamp"]
            manifest[scene_token] = {
                "scene_metadata": {
                    "scene_token": anchor_frame["scene_token"],
                    "log_name": anchor_frame["log_name"],
                    "map_location": anchor_frame["map_location"],
                    "anchor_timestamp": anchor_timestamp,
                    "num_history_frames": self._scene_filter.num_history_frames,
                    "requested_future_frames": self._scene_filter.num_future_frames,
                    "available_future_frames": len(future_frames),
                },
                "future_frames": [
                    {
                        **future_frame,
                        "delta_time_us": future_frame["timestamp"] - anchor_timestamp,
                        "delta_time_s": (future_frame["timestamp"] - anchor_timestamp) / 1e6,
                    }
                    for future_frame in future_frames
                ],
            }

        return manifest

    def build_and_dump(self, output_path: Path) -> Path:
        manifest = self.build_manifest()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as fp:
            pickle.dump(manifest, fp)
        return output_path

