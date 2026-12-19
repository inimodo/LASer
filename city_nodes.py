"""ComfyUI shell for the native, object-first aerial reconstruction graph."""
from pathlib import Path

from .project_nodes import (LASerInputs, LASerInspect, LASerClassify, _ProjectStep,
                            option_type, fingerprints, BAG_FIELDS)
from .workflow_nodes import LASerRuntime, _stage, _path


class LASerCityInputs:
    TITLE = 'LASer · City project'
    CATEGORY = 'LASer/City'
    DESCRIPTION = 'Classify an aerial LAS/LAZ scan locally. Only verified models reach the scene.'
    FUNCTION = 'run'
    GROUPS = {
        'city_source': ('scan_path', 'orthophotos', 'lidar_crs_override', 'worker_python'),
        'tiles': ('tile_size_m', 'overlap_m', 'voxel_m', 'max_points_per_tile', 'preview_tiles'),
        'instances': ('object_spacing_m', 'confidence', 'min_samples'),
        'models': ('triangle_budget',),
        'quality': ('min_scan_support',),
        'textures': ('orthophotos', 'lidar_crs_override', 'registered_photo_manifest', 'texture_size',
                     'adaptive_textures', 'acceleration'),
        'export': ('output_mode', 'output_folder', 'blender_texture_budget_mib'),
    }
    RETURN_NAMES = tuple(GROUPS)
    RETURN_TYPES = tuple(map(option_type, GROUPS))

    @classmethod
    def INPUT_TYPES(cls):
        spec = LASerInputs.INPUT_TYPES()
        existing = {**spec['required'], **spec['optional']}
        return {'required': {
            'scan_path': ('STRING', {'default': 'C:/Scans/site.las', 'tooltip': 'Aerial LAS or LAZ with nearby ground.'}),
            **{key: existing[key] for key in ('orthophotos', 'lidar_crs_override', 'registered_photo_manifest',
                                               'output_mode', 'output_folder', 'preview_tiles')},
            'confidence': ('FLOAT', {'default': .70, 'min': .5, 'max': .99, 'step': .01,
                                     'tooltip': 'Minimum instance class score. Higher excludes more ambiguous objects.'}),
            'min_samples': ('INT', {'default': 55, 'min': 30, 'max': 2000, 'control_after_generate': False}),
            'object_spacing_m': ('FLOAT', {'default': .48, 'min': .2, 'max': 1.5, 'step': .02,
                                          'tooltip': 'Cell width for separating nearby objects.'}),
            'voxel_m': ('FLOAT', {'default': .075, 'min': .04, 'max': .25, 'step': .005}),
            'triangle_budget': ('INT', {'default': 180000, 'min': 10000, 'max': 500000, 'step': 10000,
                                        'tooltip': 'Per model. Dense measured surfaces receive more triangles.'}),
            'min_scan_support': ('FLOAT', {'default': .65, 'min': .5, 'max': 1., 'step': .01,
                                           'tooltip': 'Minimum fraction of returns near the fitted mesh.'}),
            **{key: existing[key] for key in ('texture_size', 'adaptive_textures', 'blender_texture_budget_mib',
                                               'tile_size_m', 'overlap_m', 'max_points_per_tile',
                                               'acceleration', 'worker_python')},
        }}

    @classmethod
    def IS_CHANGED(cls, scan_path, orthophotos, registered_photo_manifest, **kwargs):
        return fingerprints(scan_path, orthophotos, registered_photo_manifest)

    def run(self, **values):
        stamps = self.IS_CHANGED(**values)
        settings = {group: {field: values[field] for field in fields} for group, fields in self.GROUPS.items()}
        settings['city_source'].update(scan_stamp=stamps[0], image_stamp=stamps[1])
        settings['tiles']['segmentation'] = 'City AI'
        settings['textures'].update(image_stamp=stamps[1], photo_stamp=stamps[2], bag_shading='Filtered intensity')
        return tuple(settings.values())


class LASerCityRead(LASerInspect):
    TITLE = 'LASer · Check aerial scan'
    CATEGORY = 'LASer/City'
    DESCRIPTION = 'Check native AI worker, scan dimensions and optional imagery alignment.'
    GROUP = 'city_source'
    PREVIOUS = None

    def run(self, settings, revision=0):
        if Path(_path(settings['scan_path'])).suffix.lower() == '.bag':
            raise ValueError('Use laser_scene.json for ROS1 street scans. City AI needs aerial LAS/LAZ.')
        python = settings['worker_python']
        runtime = self.cached((python, revision), lambda: LASerRuntime.run(
            self, 'Local MLP and RBF networks', python, '', ''), 'runtime')
        defaults = {k: v[0][0] if isinstance(v[0], list) else v[1]['default'] for k, v in BAG_FIELDS.items()}
        result = super().run(runtime['result'][0], defaults | settings, revision)
        state, text = result['result']
        text = text+'\n'+runtime['result'][1]
        return {'ui': {'text': [text]}, 'result': (state, text)}


class LASerCityClasses(LASerClassify):
    TITLE = 'LASer · Classify neighborhoods'
    CATEGORY = 'LASer/City'
    DESCRIPTION = 'Predict semantic layers from two scales of point neighborhoods and LAS evidence.'


class LASerCityInstances(_ProjectStep):
    TITLE = 'LASer · Identify individual objects'
    DESCRIPTION = 'Join tile edges, split crowns and roofs, score each instance and exclude uncertain groups.'
    CATEGORY = 'LASer/City'
    FUNCTION = 'run'
    GROUP = 'instances'
    PREVIOUS = 'tiles'
    FIELDS = {'tiles': ('LASER_TILES',)}
    RETURN_TYPES = ('LASER_INSTANCES', 'STRING')
    RETURN_NAMES = ('instances', 'report')

    def run(self, tiles, settings, revision=0):
        return self.cached((tiles, settings, revision), lambda: _stage(
            'objects', tiles, tiles_folder=tiles['tiles'].name, object_spacing=settings['object_spacing_m'],
            confidence=settings['confidence'], min_samples=settings['min_samples']))


class LASerCityModels(_ProjectStep):
    TITLE = 'LASer · Fit neural surfaces'
    DESCRIPTION = 'Fit RBF networks to each instance and reconstruct closed solids and terrain.'
    CATEGORY = 'LASer/City'
    FUNCTION = 'run'
    GROUP = 'models'
    PREVIOUS = 'instances'
    FIELDS = {'instances': ('LASER_INSTANCES',)}
    RETURN_TYPES = ('LASER_CANDIDATES', 'STRING')
    RETURN_NAMES = ('candidates', 'report')

    def run(self, instances, settings, revision=0):
        return self.cached((instances, settings, revision), lambda: _stage(
            'models', instances, tiles_folder=instances['tiles'].name,
            objects_folder=instances['objects'].name, triangle_budget=settings['triangle_budget']))


class LASerCityVerify(_ProjectStep):
    TITLE = 'LASer · Verify geometry and ground contact'
    DESCRIPTION = 'Reject disconnected, open or unsupported objects before any texture bake or export.'
    CATEGORY = 'LASer/City'
    FUNCTION = 'run'
    GROUP = 'quality'
    PREVIOUS = 'candidates'
    FIELDS = {'candidates': ('LASER_CANDIDATES',)}
    RETURN_TYPES = ('LASER_MESHES', 'STRING')
    RETURN_NAMES = ('meshes', 'report')

    def run(self, candidates, settings, revision=0):
        return self.cached((candidates, settings, revision), lambda: _stage(
            'verify', candidates, models_folder=candidates['models'].name, **settings))


CITY_NODES = (LASerCityInputs, LASerCityRead, LASerCityClasses, LASerCityInstances, LASerCityModels, LASerCityVerify)
