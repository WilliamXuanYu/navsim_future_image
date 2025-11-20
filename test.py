# import pickle
# from pathlib import Path
# path = Path('/home/angsn2504/navsim/openscene-v1.1/meta_datas/mini/2021.05.12.22.00.38_veh-35_01008_01518.pkl')
# with open(path, 'rb') as f:
#     data = pickle.load(f)
# print(type(data), len(data))
# print(data[0].keys())
# print(data[0]['cams'].keys())
# print({k: type(v) for k, v in data[0]['cams']['CAM_F0'].items()})
# print('future availability', len(data))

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