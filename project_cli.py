"""Run the LAS/LAZ and ROS1 reconstruction stages outside ComfyUI with the Windows launcher."""
import argparse
from pathlib import Path
import tempfile
import uuid

from city_settings import QUALITY
from stage_worker import run_stage


def build(scan, orthophotos='', lidar_crs='', *, output=None, tile_size=30, texture_size=4096,
          bag_topic='', bag_alignment='Auto (TF / odometry)', bag_target_frame='', bag_frame_limit=0,
          bag_metadata='', infer_windows=False, clean_objects=True, bag_shading='Filtered intensity', city=None, quality='Detailed', street=False):
    if city is None:
        city = not street and Path(scan).suffix.lower() != '.bag'
    if city and Path(scan).suffix.lower() == '.bag':
        raise ValueError('City AI requires aerial LAS/LAZ. Select the street workflow for a car recording.')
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
            preset = QUALITY[quality]
            tiles = execute('tiles', scan_folder=source, tile_size=tile_size, overlap=min(3, tile_size*.3),
                            voxel=preset['voxel_m'], max_points=preset['max_points_per_tile'], preview_tiles=0, segmentation='City AI')
            instances = execute('objects', tiles_folder=tiles, object_spacing=.48, confidence=.70, min_samples=55)
            models = execute('models', tiles_folder=tiles, objects_folder=instances, triangle_budget=preset['triangle_budget'])
            meshes = execute('verify', models_folder=models, tiles_folder=tiles, min_scan_support=.65)
        else:
            tiles = execute('tiles', scan_folder=source, tile_size=tile_size, overlap=2, voxel=.08,
                            max_points=400000, preview_tiles=0, segmentation='Street LiDAR' if street else 'LAS + drone inference')
            meshes = execute('mesh', tiles_folder=tiles, method='Poisson', device='cpu', triangle_budget=120000,
                             max_gap=.7, vegetation='mesh', lods=False, building_mode='Scan-guided walls',
                             object_spacing=.6, refine_facades=True, infer_windows=infer_windows, clean_objects=clean_objects)
        baked = execute('bake', tiles_folder=tiles, mesh_folder=meshes, orthophoto=str(orthophotos),
                        lidar_crs=lidar_crs, photos='', texture_size=texture_size, adaptive_textures=True,
                        acceleration='Auto', bag_shading=bag_shading)
        execute('export', mesh_folder=meshes, bake_folder=baked, output=str(out), blender_texture_budget_mib=4096 if city else 3072)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan')
    parser.add_argument('orthophotos', nargs='?', default='')
    parser.add_argument('lidar_crs', nargs='?', default='')
    from rosbag_reader import add_arguments
    add_arguments(parser)
    parser.add_argument('--street', action='store_true', help='Mobile LAS or LAZ')
    parser.add_argument('--quality', choices=list(QUALITY), default='Detailed')
    args = vars(parser.parse_args())
    build(**args, texture_size=int(QUALITY[args['quality']]['texture_size']))


if __name__ == '__main__':
    main()
