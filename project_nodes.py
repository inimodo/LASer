"""One project editor with separate, typed settings connections and debuggable stages."""
from pathlib import Path

from .blend_budget import DEFAULT_BUDGET_MIB
from .bridge import OUTPUT_MODES
from .workflow_nodes import (LASerRuntime, LASerScan, LASerTiles, LASerMesh, LASerBake, LASerExport,
                             REVISION, _path, _stamp, _stage)


BAG_FIELDS = {
    'bag_topic': ('STRING', {'default': '', 'tooltip': 'PointCloud2 or raw Ouster LiDAR topic. Auto if unique.'}),
    'bag_alignment': (['Auto (TF / odometry)', 'Already registered', 'Estimate motion (ICP)'],
                      {'tooltip': 'Auto uses Ouster SLAM for packets and TF/odometry for PointCloud2. Estimated motion can drift.'}),
    'bag_target_frame': ('STRING', {'default': '', 'tooltip': 'Optional fixed frame such as map. Auto uses the recorded TF or odometry chain.'}),
    'bag_metadata': ('STRING', {'default': '', 'tooltip': 'Ouster sensor JSON. Leave blank for embedded metadata or lidar.json beside the bag.'}),
    'bag_frame_limit': ('INT', {'default': 0, 'min': 0, 'max': 10000000, 'control_after_generate': False,
                                'tooltip': 'Read only the first N cloud messages for testing. 0 reads the whole drive.'}),
}


GROUPS = {
    'runtime': ('backend', 'worker_python', 'wsl_distro', 'wsl_python', 'acceleration'),
    'source': ('scan_path', 'orthophotos', 'lidar_crs_override', *BAG_FIELDS),
    'tiles': ('tile_size_m', 'overlap_m', 'voxel_m', 'max_points_per_tile', 'segmentation', 'preview_tiles'),
    'mesh': ('building_mode', 'object_spacing_m', 'triangle_budget', 'max_gap_m', 'vegetation', 'generate_lods', 'refine_facades', 'infer_windows', 'clean_objects'),
    'textures': ('orthophotos', 'lidar_crs_override', 'registered_photo_manifest', 'texture_size', 'adaptive_textures', 'acceleration', 'bag_shading'),
    'export': ('output_mode', 'output_folder', 'blender_texture_budget_mib'),
}


def option_type(group):
    return 'LASER_' + group.upper() + '_OPTIONS'


def fingerprints(scan_path, orthophotos, registered_photo_manifest):
    return _stamp(scan_path), _stamp(orthophotos, imagery=True), _stamp(registered_photo_manifest)


class LASerInputs:
    TITLE = 'LASer · Project inputs'
    DESCRIPTION = 'Set the scan, imagery and reconstruction options here. Each output feeds one stage.'
    CATEGORY = 'LASer'
    FUNCTION = 'run'
    RETURN_TYPES = tuple(map(option_type, GROUPS))
    RETURN_NAMES = tuple(GROUPS)
    FIELDS = {
        'scan_path': LASerScan.FIELDS['scan_path'],
        'orthophotos': ('STRING', {'default': '', 'tooltip': 'Folder of ECW + EWW + PRJ sets, or a single ECW / GeoTIFF.'}),
        'lidar_crs_override': ('STRING', {'default': '', 'tooltip': 'Known projected scan CRS only. Never guess from the image CRS.'}),
        'registered_photo_manifest': LASerBake.FIELDS['registered_photo_manifest'],
        'output_folder': LASerExport.FIELDS['output_folder'],
        'output_mode': (['scene-blend'] + [mode for mode in OUTPUT_MODES if mode != 'scene-blend'],),
        'preview_tiles': LASerTiles.FIELDS['preview_tiles'],
        'backend': LASerRuntime.FIELDS['backend'],
        'acceleration': (['Auto (CUDA / CPU)', 'CUDA required', 'CPU'],
                         {'tooltip': 'Accelerate UV rasterization and scan color lookup on RTX. Independent of WSL2 geometry.'}),
        'segmentation': (['LAS + drone inference', 'LAS + facade repair', 'Street LiDAR', 'LAS classification', 'none'],
                         {'tooltip': 'Bag input automatically looks for street facades. Choose Street LiDAR for mobile LAS/LAZ. Facade repair can recheck vegetation labels.'}),
        'building_mode': (['Scan-guided walls', 'Roof + inferred walls', 'Measured surfaces'],
                          {'tooltip': 'Fit measured wall relief and infer gaps, extrude roof edges only, or use Measured surfaces for direct Poisson / neural NKSR building meshes.'}),
        'object_spacing_m': ('FLOAT', {'default': .6, 'min': .2, 'max': 2., 'step': .05,
                              'tooltip': 'XY cell size. Decrease to split close objects, increase to join sparse returns.'}),
        'vegetation': LASerMesh.FIELDS['vegetation'],
        'texture_size': (['4096', '8192', '2048', '1024', '512', '256'],
                         {'tooltip': 'Maximum atlas edge. 8192 is for detailed building crops with high-resolution imagery.'}),
        'adaptive_textures': ('BOOLEAN', {'default': True, 'tooltip': 'Prioritize building detail. Limit terrain, trees and props to 2048 px and reduce small objects.'}),
        'triangle_budget': LASerMesh.FIELDS['triangle_budget'],
        'generate_lods': LASerMesh.FIELDS['generate_lods'],
        'tile_size_m': LASerTiles.FIELDS['tile_size_m'],
        'overlap_m': LASerTiles.FIELDS['overlap_m'],
        'voxel_m': LASerTiles.FIELDS['voxel_m'],
        'max_points_per_tile': LASerTiles.FIELDS['max_points_per_tile'],
        'max_gap_m': LASerMesh.FIELDS['max_gap_m'],
        'worker_python': LASerRuntime.FIELDS['worker_python'],
        'wsl_distro': LASerRuntime.FIELDS['wsl_distro'],
        'wsl_python': LASerRuntime.FIELDS['wsl_python'],
    }

    @classmethod
    def INPUT_TYPES(cls):
        # Append optional controls so older prompts and widget order remain valid.
        return {'required': cls.FIELDS, 'optional': {
            'blender_texture_budget_mib': ('INT', {
                'default': DEFAULT_BUDGET_MIB, 'min': 0, 'max': 32768, 'step': 256,
                'control_after_generate': False,
                'tooltip': 'Combined Blender texture estimate including mipmaps. 0 keeps full resolution.'
            }),
            **{k: v for k, v in BAG_FIELDS.items() if k != 'bag_metadata'},
            'refine_facades': ('BOOLEAN', {'default': True, 'tooltip': 'Use a small locally trained neural depth filter on dense Scan-guided walls. No downloads.'}),
            'bag_metadata': BAG_FIELDS['bag_metadata'],
            'infer_windows': ('BOOLEAN', {'default': False, 'tooltip': 'Add illustrative recessed windows to unobserved, straight building walls. These are estimates.'}),
            'clean_objects': ('BOOLEAN', {'default': True, 'tooltip': 'Reduce roof noise and remove small isolated airborne clusters near known ground.'}),
            'bag_shading': (['Filtered intensity', 'Neutral', 'Raw intensity'],
                            {'tooltip': 'Grayscale ROS intensity only. Neutral disables it. RGB and photos are unchanged.'}),
        }}

    @classmethod
    def IS_CHANGED(cls, scan_path, orthophotos, registered_photo_manifest, **kwargs):
        stamps = fingerprints(scan_path, orthophotos, registered_photo_manifest)
        metadata = kwargs.get('bag_metadata', '')
        if metadata:
            sidecars = _stamp(metadata)
        else:
            paths = [Path(p) for p, *_ in stamps[0] if p.lower().endswith('.bag')]
            sidecars = tuple(_stamp(str(file)) for p in paths for file in (
                p.with_suffix('.json'), p.with_name(p.stem+'_metadata.json'),
                p.with_name('lidar.json'), p.with_name('metadata.json')))
        return ((stamps[0], sidecars), *stamps[1:])

    def run(self, **values):
        values.setdefault('blender_texture_budget_mib', DEFAULT_BUDGET_MIB)
        values.setdefault('refine_facades', False)  # existing API prompts
        for key, (kind, config) in BAG_FIELDS.items():
            values.setdefault(key, kind[0] if isinstance(kind, list) else config['default'])
        values.setdefault('infer_windows', False)
        values.setdefault('clean_objects', True)
        values.setdefault('bag_shading', 'Filtered intensity')
        stamps = self.IS_CHANGED(**values)
        groups = {name: {key: values[key] for key in fields} for name, fields in GROUPS.items()}
        groups['source'].update(scan_stamp=stamps[0], image_stamp=stamps[1])
        groups['textures'].update(image_stamp=stamps[1], photo_stamp=stamps[2])
        return tuple(groups.values())


class _ProjectStep:
    """Changing one widget invalidates every wire in ComfyUI. Keep one result per
    node instance keyed only by its actual settings and upstream checkpoint.
    """
    CATEGORY = 'LASer/Project'
    GROUP = ''
    PREVIOUS = None

    @classmethod
    def INPUT_TYPES(cls):
        fields = {}
        if cls.PREVIOUS:
            fields[cls.PREVIOUS] = cls.FIELDS[cls.PREVIOUS]
        fields['settings'] = (option_type(cls.GROUP),)
        fields['revision'] = REVISION
        return {'required': fields}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # The settings node fingerprints files. Only exports are always fresh.
        return float('nan') if cls.GROUP == 'export' else False

    def cached(self, key, execute, slot='last'):
        previous = getattr(self, slot, None)
        if previous is not None and previous[0] == key:
            return previous[1]
        result = execute()
        setattr(self, slot, (key, result))
        return result


class LASerCheck(_ProjectStep, LASerRuntime):
    GROUP = 'runtime'

    def run(self, settings, revision=0):
        params = settings.copy()
        acceleration = params.pop('acceleration')
        result = self.cached((params, revision), lambda: LASerRuntime.run(self, **params))
        if acceleration == 'CUDA required' and 'Atlas device: CUDA' not in result['result'][1]:
            raise RuntimeError('CUDA required. Rerun setup_windows.cmd and check the NVIDIA driver.\n'
                               + result['result'][1])
        return result


class LASerInspect(_ProjectStep, LASerScan):
    TITLE = 'LASer · Inspect scan and imagery'
    DESCRIPTION = 'Inspect LAS or align ROS1 clouds, then check any optional imagery for spatial overlap.'
    GROUP = 'source'
    PREVIOUS = 'runtime'

    def run(self, runtime, settings, revision=0):
        path = settings['scan_path']
        options = {key: settings[key] for key in BAG_FIELDS}
        result = self.cached((runtime, path, settings['scan_stamp'], options, revision),
                             lambda: LASerScan.run(self, runtime, path, **options))
        image = _path(settings['orthophotos'])
        if not image:
            self.images = None
            return result
        state, summary = result['result']
        ortho = self.cached((state, settings), lambda: _stage('images', state, scan_folder=state['scan'].name,
                            orthophoto=image, lidar_crs=settings['lidar_crs_override'].strip()), 'images')
        summary += '\n' + ortho['result'][1]
        return {'ui': {'text': [summary]}, 'result': (state, summary)}


class LASerClassify(_ProjectStep, LASerTiles):
    GROUP = 'tiles'
    PREVIOUS = 'scan'

    def run(self, scan, settings, revision=0):
        return self.cached((scan, settings, revision), lambda: LASerTiles.run(self, scan, **settings))


class LASerReconstruct(_ProjectStep, LASerMesh):
    TITLE = 'LASer · Reconstruct objects'
    DESCRIPTION = 'Group individual buildings, vegetation and props across tiles. Report wall support and actual NKSR use.'
    GROUP = 'mesh'
    PREVIOUS = 'tiles'

    def run(self, tiles, settings, revision=0):
        gpu = bool(tiles.get('gpu'))
        return self.cached((tiles, settings, revision), lambda: _stage(
            'mesh', tiles, tiles_folder=tiles['tiles'].name,
            method='NKSR' if gpu else 'Poisson', device='cuda' if gpu else 'cpu',
            triangle_budget=settings['triangle_budget'], max_gap=settings['max_gap_m'],
            vegetation=settings['vegetation'], lods=settings['generate_lods'],
            object_spacing=settings['object_spacing_m'], building_mode=settings['building_mode'],
            refine_facades=settings['refine_facades'], infer_windows=settings['infer_windows'],
            clean_objects=settings['clean_objects']))


class LASerTexture(_ProjectStep, LASerBake):
    GROUP = 'textures'
    PREVIOUS = 'meshes'

    def run(self, meshes, settings, revision=0):
        return self.cached((meshes, settings, revision), lambda: _stage(
            'bake', meshes, tiles_folder=meshes['tiles'].name, mesh_folder=meshes['mesh'].name,
            texture_size=int(settings['texture_size']), orthophoto=_path(settings['orthophotos']),
            lidar_crs=settings['lidar_crs_override'].strip(), photos=_path(settings['registered_photo_manifest']),
            bag_shading=settings['bag_shading'], adaptive_textures=settings['adaptive_textures'],
            acceleration=settings['acceleration']))


class LASerSave(_ProjectStep, LASerExport):
    GROUP = 'export'
    PREVIOUS = 'textured_scene'

    def run(self, textured_scene, settings, revision=0):
        return LASerExport.run(self, textured_scene, **settings)


PROJECT_NODES = (LASerInputs, LASerCheck, LASerInspect, LASerClassify, LASerReconstruct, LASerTexture, LASerSave)
