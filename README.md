# 对齐 NAVSIM 与 OpenScene 的未来视频帧

在官方 NAVSIM 代码中，场景仅包含历史（含当前）相机帧，无法直接用于训练需要未来图像的世界模型。由于 NAVSIM 源自 OpenScene，我们可以根据 `log_name` 与 `token` 回到 OpenScene 原始数据中检索未来帧。

我们使用 `scripts/build_future_video_manifest.py` 快速生成未来帧索引。

## 1. 准备数据

确保已经下载并解压：

- NAVSIM 日志：`$OPENSCENE_DATA_ROOT/navsim_logs/<split>`
- NAVSIM 传感器：`$OPENSCENE_DATA_ROOT/sensor_blobs/<split>`
- OpenScene 原始 meta：`<openscene-v1.1>/meta_datas/<split>`
- OpenScene 原始传感器：`<openscene-v1.1>/sensor_blobs/<split>`

> 运行脚本前请激活环境：`conda activate navsim`

## 2. 生成 manifest

```bash
conda activate navsim
python scripts/build_future_video_manifest.py \
  --navsim-log-path /abs/path/to/navsim_logs/mini \
  --navsim-sensor-path /abs/path/to/sensor_blobs/mini \
  --openscene-meta-root /abs/path/to/openscene-v1.1/meta_datas/mini \
  --openscene-sensor-root /abs/path/to/openscene-v1.1/sensor_blobs/mini \
  --num-history-frames 4 \
  --num-future-frames 4 \
  --output-manifest /abs/path/to/outputs/mini_future_manifest.pkl \
  --stats-path /abs/path/to/outputs/mini_future_stats.json
```

可选参数：

- `--log-names`、`--tokens`：仅处理特定 log / 场景
- `--camera-names`：指定相机集合
- `--load-images`：若设置则将未来帧图像直接加载到 manifest 中（比较耗空间）

## 3. manifest 内容

`future_manifest.pkl` 中的每个键为 NAVSIM `scene_token`，对应结构如下：

```python
{
  "scene_metadata": {
    "scene_token": "...",
    "log_name": "...",
    "anchor_timestamp": 123456789,
    "num_history_frames": 4,
    "requested_future_frames": 10,
    "available_future_frames": 9
  },
  "future_frames": [
    {
      "token": "...",
      "timestamp": 123456999,
      "delta_time_s": 0.5,
      "cams": {
        "CAM_F0": {
          "data_path": "2021.05.../CAM_F0/...",
          "abs_data_path": "/abs/.../sensor_blobs/.../CAM_F0/...",
          "cam_intrinsic": [...],
          "sensor2lidar_rotation": [...],
          "sensor2lidar_translation": [...],
          "distortion": [...]
        },
        ...
      }
    },
    ...
  ]
}
```

训练世界模型时，可根据 `abs_data_path` 直接读取未来帧，将 `delta_time_s` 看作与当前帧的时间差。若未来帧不足（例如场景接近结尾），`available_future_frames` 会小于请求长度，可自行决定是否丢弃或补齐。

## 4. 与训练pipeline集成

1. 使用现有 `SceneLoader` 读取 NAVSIM 场景，得到历史输入。
2. 根据场景 token 查找 manifest，获取未来帧路径。
3. 在 `Dataset` 或 `DataModule` 中按需读取图像并构造监督信号。

如需按批量即时加载，可直接在代码中使用 `FutureFrameFetcher`：

```python
from navsim.tools import FutureFrameFetcher

fetcher = FutureFrameFetcher(
    meta_root=Path("/abs/.../openscene-v1.1/meta_datas/mini"),
    sensor_root=Path("/abs/.../openscene-v1.1/sensor_blobs/mini"),
)

future_frames = fetcher.get_future_frames(
    log_name=scene.scene_metadata.log_name,
    start_token=scene.frames[scene.scene_metadata.num_history_frames - 1].token,
    num_future_frames=10,
    camera_names=["CAM_F0", "CAM_L0", "CAM_R0"],
    load_images=False,
)
```

这样即可在训练/推理阶段按需获取未来视频帧。

## 5. 简单测试
下面代码可简单测试，用于在output文件夹下生成前向摄像头未来图像
```python
from pathlib import Path
from PIL import Image
from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.tools.future_video import FutureFrameFetcher

navsim_log_path = Path('/home/angsn2504/navsim/openscene-v1.1/meta_datas/mini')
navsim_sensor_path = Path('/home/angsn2504/navsim/openscene-v1.1/sensor_blobs/mini')

scene_filter = SceneFilter(
    num_history_frames=4,
    num_future_frames=5,
    max_scenes=1,
    has_route=False,
)
scene_loader = SceneLoader(
    data_path=navsim_log_path,
    original_sensor_path=navsim_sensor_path,
    scene_filter=scene_filter,
    sensor_config=SensorConfig.build_no_sensors(),
)
scene_token = scene_loader.tokens_stage_one[0]
frame_list = scene_loader.scene_frames_dicts[scene_token]
anchor_idx = scene_filter.num_history_frames - 1
anchor_frame = frame_list[anchor_idx]

fetcher = FutureFrameFetcher(
    meta_root=navsim_log_path,
    sensor_root=navsim_sensor_path,
)
future_frames = fetcher.get_future_frames(
    log_name=anchor_frame['log_name'],
    start_token=anchor_frame['token'],
    num_future_frames=scene_filter.num_future_frames,
    camera_names=['CAM_F0'],
    load_images=True,
)

output_dir = Path('/home/angsn2504/navsim/outputs')
output_dir.mkdir(parents=True, exist_ok=True)
saved_paths = []
for idx, frame in enumerate(future_frames):
    img_array = frame['cams']['CAM_F0']['image']
    image = Image.fromarray(img_array)
    out_path = output_dir / f"future_camF0_{scene_token}_{idx}.png"
    image.save(out_path)
    saved_paths.append(str(out_path))

print('场景 token:', scene_token)
print('锚点帧 token:', anchor_frame['token'])
print('未来帧数量:', len(future_frames))
print('保存的 CAM_F0 图像:', saved_paths)
```

