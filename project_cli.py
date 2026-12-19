"""Run the LAS/LAZ and ROS1 reconstruction stages outside ComfyUI with the Windows launcher."""
import argparse
from pathlib import Path
import tempfile
import uuid

from scene_export import MODES
from stage_worker import run_stage


def build(scan, mode, orthophotos='', lidar_crs='', *, output=None, tile_size=30, texture_size=4096,
          bag_topic='', bag_alignment='Auto (TF / odometry)', bag_target_frame='', bag_frame_limit=0,
          bag_metadata='', infer_windows=False, clean_objects=True, bag_shading='Filtered intensity', city=False):
    if city and Path(scan).suffix.lower() == '.bag':
        raise ValueError('City AI requires aerial LAS/LAZ. Omit --city for a street scan.')
    out = Path(output) if output else Path.cwd() / 'output' / f'run_{uuid.uuid4().hex[:8]}'
    with tempfile.TemporaryDirectory(prefix='laser-') as tmp:
        def execute(stage, **params):
            folder = Path(tmp) / stage
            folder.mkdir()
            print(run_stage(stage, folder, params), flush=True)
            return str(folder)

        source = execute('scan', scan=str(scan), bag_topic=bag_topic, bag_alignment=bag_alignment,
                         bag_target_frame=bag_target_frame, bag_frame_limit=bag_frame_limit, bag_metadata=bag_metadata)
        if orthophotos:
            execute('images', scan_folder=source, orthophoto=str(orthophotos), lidar_crs=lidar_crs)
        if city:
            tiles = execute('tiles', scan_folder=source, tile_size=tile_size, overlap=2, voxel=.075,
                            max_points=400000, preview_tiles=0, segmentation='City AI')
            instances = execute('objects', tiles_folder=tiles, object_spacing=.48, confidence=.70, min_samples=55)
            models = execute('models', tiles_folder=tiles, objects_folder=instances, triangle_budget=180000)
            meshes = execute('verify', models_folder=models, min_scan_support=.65)
        else:
            tiles = execute('tiles', scan_folder=source, tile_size=tile_size, overlap=2, voxel=.12,
                            max_points=400000, preview_tiles=0, segmentation='LAS + drone inference')
            meshes = execute('mesh', tiles_folder=tiles, method='Poisson', device='cpu', triangle_budget=40000,
                             max_gap=.7, vegetation='mesh', lods=False, building_mode='Scan-guided walls',
                             object_spacing=.6, refine_facades=True, infer_windows=infer_windows, clean_objects=clean_objects)
        baked = execute('bake', tiles_folder=tiles, mesh_folder=meshes, orthophoto=str(orthophotos),
                        lidar_crs=lidar_crs, photos='', texture_size=texture_size, adaptive_textures=True,
                        acceleration='Auto', bag_shading=bag_shading)
        execute('export', mesh_folder=meshes, bake_folder=baked, output=str(out), mode=mode)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan')
    parser.add_argument('mode', choices=list(MODES))
    parser.add_argument('orthophotos', nargs='?', default='')
    parser.add_argument('lidar_crs', nargs='?', default='')
    from rosbag_reader import add_arguments
    add_arguments(parser)
    parser.add_argument('--bag-shading', choices=['Filtered intensity', 'Neutral', 'Raw intensity'],
                        default='Filtered intensity')
    parser.add_argument('--city', action='store_true', help='Strict local AI reconstruction for aerial LAS/LAZ')
    parser.add_argument('--infer-windows', action='store_true')
    parser.add_argument('--no-clean-objects', dest='clean_objects', action='store_false')
    build(**vars(parser.parse_args()))
