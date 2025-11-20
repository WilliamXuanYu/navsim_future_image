#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.tools import FutureVideoManifestBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="根据 NAVSIM 分割结果与 OpenScene 原始数据对齐未来视频帧，并生成索引文件。"
    )
    parser.add_argument(
        "--navsim-log-path",
        type=Path,
        required=True,
        help="NAVSIM 日志目录（通常为 $OPENSCENE_DATA_ROOT/navsim_logs/<split>）。",
    )
    parser.add_argument(
        "--navsim-sensor-path",
        type=Path,
        required=True,
        help="NAVSIM 传感器目录（通常为 $OPENSCENE_DATA_ROOT/sensor_blobs/<split>）。",
    )
    parser.add_argument(
        "--openscene-meta-root",
        type=Path,
        required=True,
        help="OpenScene meta_datas 目录。",
    )
    parser.add_argument(
        "--openscene-sensor-root",
        type=Path,
        required=True,
        help="OpenScene sensor_blobs 目录。",
    )
    parser.add_argument(
        "--num-history-frames",
        type=int,
        default=4,
        help="历史帧数量（与训练时保持一致）。",
    )
    parser.add_argument(
        "--num-future-frames",
        type=int,
        default=10,
        help="需要对齐的未来帧数量。",
    )
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=None,
        help="帧采样间隔（默认为 SceneFilter 默认设置）。",
    )
    parser.add_argument(
        "--has-route",
        action="store_true",
        help="仅保留包含 route 的场景（默认 False）。",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="最多处理的场景数量，用于调试。",
    )
    parser.add_argument(
        "--log-names",
        type=str,
        nargs="*",
        default=None,
        help="仅处理指定 log（可选）。",
    )
    parser.add_argument(
        "--tokens",
        type=str,
        nargs="*",
        default=None,
        help="仅处理指定场景 token（可选）。",
    )
    parser.add_argument(
        "--camera-names",
        type=str,
        nargs="+",
        default=[
            "CAM_F0",
            "CAM_L0",
            "CAM_R0",
            "CAM_L1",
            "CAM_R1",
            "CAM_L2",
            "CAM_R2",
            "CAM_B0",
        ],
        help="需要提取未来帧的摄像头 ID。",
    )
    parser.add_argument(
        "--load-images",
        action="store_true",
        help="同时读取并缓存未来帧图像（默认仅记录路径以节省空间）。",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        required=True,
        help="输出的 manifest 路径（.pkl）。",
    )
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=None,
        help="可选：导出统计信息到 JSON。",
    )
    return parser.parse_args()


def build_scene_filter(args: argparse.Namespace) -> SceneFilter:
    return SceneFilter(
        num_history_frames=args.num_history_frames,
        num_future_frames=args.num_future_frames,
        frame_interval=args.frame_interval,
        has_route=args.has_route,
        max_scenes=args.max_scenes,
        log_names=args.log_names,
        tokens=args.tokens,
    )


def main() -> None:
    args = parse_args()
    scene_filter = build_scene_filter(args)

    builder = FutureVideoManifestBuilder(
        navsim_log_path=args.navsim_log_path,
        navsim_sensor_path=args.navsim_sensor_path,
        openscene_meta_root=args.openscene_meta_root,
        openscene_sensor_root=args.openscene_sensor_root,
        scene_filter=scene_filter,
        camera_names=args.camera_names,
        sensor_config=SensorConfig.build_no_sensors(),
        load_images=args.load_images,
    )

    manifest = builder.build_manifest()
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_manifest, "wb") as fp:
        pickle.dump(manifest, fp)
    print(f"已生成未来帧 manifest: {args.output_manifest}")

    if args.stats_path:
        stats = {
            "manifest_entries": len(manifest),
            "camera_names": args.camera_names,
            "num_history_frames": args.num_history_frames,
            "num_future_frames": args.num_future_frames,
        }
        args.stats_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.stats_path, "w", encoding="utf-8") as fp:
            json.dump(stats, fp, indent=2, ensure_ascii=False)
        print(f"统计信息已写入: {args.stats_path}")


if __name__ == "__main__":
    main()

