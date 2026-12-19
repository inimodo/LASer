"""Typed ComfyUI stages. Only paths and small summaries cross the process boundary."""
import json
from pathlib import Path
import shutil
import tempfile
import uuid
import weakref

from .blend_budget import DEFAULT_BUDGET_MIB
from .bridge import ROOT, OUTPUT_MODES, clean, interpreter, run_logged, temp_root, wslpath


class _Checkpoint:
    """Keep files only while a cached node still references them."""
    def __init__(self, stage):
        self.name = tempfile.mkdtemp(prefix=stage + '-', dir=temp_root())
        weakref.finalize(self, shutil.rmtree, self.name, ignore_errors=True)


def _path(value):
    return str(Path(clean(value)).expanduser().resolve()) if clean(value) else ''


def _stamp(value, imagery=False):
    if not clean(value):
        return ''
    path = Path(_path(value))
    suffixes = ('.ecw', '.eww', '.prj', '.wld', '.tfw', '.tiff', '.tif') if imagery else ('.las', '.laz', '.bag')
    if path.is_dir():
        files = sorted(p for p in path.rglob('*') if p.suffix.lower() in suffixes)
    elif imagery and path.parent.is_dir():
        files = sorted(p for p in path.parent.iterdir()
                       if p.stem.casefold() == path.stem.casefold() and p.suffix.lower() in suffixes)
    else:
        files = [path]
    return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file())


def _stage(name, previous, **params):
    # A cached downstream node keeps the upstream directories alive. An invalidated
    # branch never modifies an existing checkpoint, even when two exports share it.
    state = previous.copy()
    cache = _Checkpoint(name)
    # Downstream texture/export stages can only see the approved mesh checkpoint.
    state['mesh' if name == 'verify' else name] = cache
    folder = Path(cache.name)
    cmd = state['native']
    script = ROOT / 'stage_worker.py'
    target = str(folder)
    if name == 'mesh' and state.get('gpu'):
        cmd = state['gpu']
        distro = state['distro']
        script = wslpath(script, distro)
        target = wslpath(folder, distro)
        params['tiles_folder'] = wslpath(params['tiles_folder'], distro)
    (folder / 'request.json').write_text(json.dumps(params), encoding='utf-8')
    log = run_logged(name, cmd + [str(script), name, target])
    result = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
    summary = f'{result["summary"]}\nLog: {log}'
    with log.open('a', encoding='utf-8') as stream:
        print(result['summary'], file=stream)
    ui = {'text': [summary]}
    if (folder / 'preview.png').is_file():
        ui['images'] = [dict(filename='preview.png', subfolder=f'laser/{folder.name}', type='temp')]
    if name == 'export':
        out = Path(params['output'])
        scene = result['scene']
        for filename in ('manifest.json', scene):
            if filename and not (out / filename).is_file():
                raise RuntimeError(f'Missing export {out / filename}. Log: {log}')
        return {'ui': ui, 'result': (str(out / 'manifest.json'), str(out),
                                     str(out / scene) if scene else '', summary)}
    return {'ui': ui, 'result': (state, summary)}


REVISION = ('INT', {'default': 0, 'min': 0, 'max': 999999, 'control_after_generate': False,
                    'tooltip': 'Increment to rerun this stage and downstream nodes.'})


class _Stage:
    CATEGORY = 'LASer'
    FUNCTION = 'run'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {**cls.FIELDS, 'revision': REVISION}}


class LASerRuntime(_Stage):
    TITLE = 'LASer · Check workers'
    DESCRIPTION = 'Verify the native worker and Blender discovery. Only explicit NKSR checks WSL2.'
    RETURN_TYPES = ('LASER_RUNTIME', 'STRING')
    RETURN_NAMES = ('runtime', 'report')
    FIELDS = {
        'backend': (['Poisson (native CPU)', 'NKSR (WSL2 + CUDA)'],),
        'worker_python': ('STRING', {'default': '', 'tooltip': 'Blank uses the native LASer installation.'}),
        'wsl_distro': ('STRING', {'default': 'Ubuntu', 'tooltip': 'Only used by NKSR.'}),
        'wsl_python': ('STRING', {'default': '', 'tooltip': 'Optional Linux NKSR executable.'}),
    }

    def run(self, backend, worker_python, wsl_distro, wsl_python, revision=0):
        gpu = backend == 'NKSR (WSL2 + CUDA)'
        state = {'native': interpreter(worker_python), 'generation': uuid.uuid4().hex}
        try:
            log = run_logged('runtime', state['native'] + [str(ROOT / 'probe.py')])
        except RuntimeError as exc:
            raise RuntimeError('Native worker check failed. Run setup_windows.cmd and leave '
                               f'worker_python blank.\n{exc}') from exc
        lines = log.read_text(encoding='utf-8').splitlines()
        versions = [line.split()[1] for line in lines if line.startswith('Python: ')]
        if not versions:
            raise RuntimeError(f'Native worker did not report its Python version. Check worker_python. Log: {log}')
        summary = [backend, 'Worker Python: ' + versions[0]]
        if len(versions) > 1:
            summary.append('Geometry Python: ' + versions[1])
        summary.extend(line for line in lines if line.startswith(('Blender:', 'Available CPU threads:', 'Atlas device:')))
        summary.append(f'Log: {log}')
        if gpu:
            distro = wsl_distro.strip()
            try:
                state.update(gpu=interpreter(wsl_python, distro), distro=distro)
                check = run_logged('nksr', state['gpu'] + [wslpath(ROOT / 'probe.py', distro), '--require-ai'])
            except (ValueError, RuntimeError) as exc:
                with log.open('a', encoding='utf-8') as stream:
                    print(str(exc), file=stream)
                raise RuntimeError(f'NKSR check failed in {distro}. Select Poisson (native CPU) for Windows '
                                   f'or check the WSL2 worker.\n{exc}\nRuntime log: {log}') from exc
            summary.append(f'CUDA check passed in {distro}. Log: {check}')
        report = '\n'.join(summary)
        return {'ui': {'text': [report]}, 'result': (state, report)}


class LASerScan(_Stage):
    TITLE = 'LASer · Inspect scan'
    DESCRIPTION = 'Read LAS/LAZ headers or align ROS1 PointCloud2 scans before tiling.'
    RETURN_TYPES = ('LASER_SCAN', 'STRING')
    RETURN_NAMES = ('scan', 'report')
    FIELDS = {'runtime': ('LASER_RUNTIME',), 'scan_path': ('STRING', {'default': 'C:/campus/scan.las', 'tooltip': 'LAS, LAZ, a folder of registered LAS/LAZ files or one ROS1 .bag.'})}

    @classmethod
    def IS_CHANGED(cls, scan_path, **kwargs):
        return _stamp(scan_path)

    def run(self, runtime, scan_path, revision=0, **bag_options):
        path = _path(scan_path)
        if not path or not Path(path).exists():
            raise FileNotFoundError(f'Inspect scan: select an existing LAS, LAZ, ROS1 bag or scan directory. Got {path!r}')
        if Path(path).is_file() and Path(path).suffix.lower() not in ('.las', '.laz', '.bag'):
            raise ValueError('Inspect scan: expected a .las, .laz or ROS1 .bag file.')
        return _stage('scan', runtime, scan=path, **bag_options)


class LASerTiles(_Stage):
    TITLE = 'LASer · Tile and classify'
    DESCRIPTION = 'Stream and sample the scan. Preview shows the first selected tile from above.'
    RETURN_TYPES = ('LASER_TILES', 'STRING')
    RETURN_NAMES = ('tiles', 'report')
    FIELDS = {
        'scan': ('LASER_SCAN',),
        'tile_size_m': ('FLOAT', {'default': 30, 'min': 5, 'max': 200, 'step': 5}),
        'overlap_m': ('FLOAT', {'default': 2, 'min': 0, 'max': 10, 'step': .5}),
        'voxel_m': ('FLOAT', {'default': .12, 'min': .02, 'max': 2, 'step': .01}),
        'max_points_per_tile': ('INT', {'default': 400000, 'min': 25000, 'max': 3000000, 'step': 25000}),
        'segmentation': (['LAS classification', 'none'],),
        'preview_tiles': ('INT', {'default': 0, 'min': 0, 'max': 1000,
                                  'tooltip': '0 processes all tiles. Set 1 for a first-tile test.'}),
    }

    def run(self, scan, tile_size_m, overlap_m, voxel_m, max_points_per_tile, segmentation, preview_tiles, revision=0):
        return _stage('tiles', scan, scan_folder=scan['scan'].name, tile_size=tile_size_m,
                      overlap=overlap_m, voxel=voxel_m, max_points=max_points_per_tile,
                      segmentation=segmentation, preview_tiles=preview_tiles)


class LASerMesh(_Stage):
    TITLE = 'LASer · Reconstruct meshes'
    DESCRIPTION = 'Triangulate ground, reconstruct other classes, simplify and unwrap UVs.'
    RETURN_TYPES = ('LASER_MESHES', 'STRING')
    RETURN_NAMES = ('meshes', 'report')
    FIELDS = {
        'tiles': ('LASER_TILES',),
        'triangle_budget': ('INT', {'default': 40000, 'min': 1000, 'max': 1000000, 'step': 1000}),
        'max_gap_m': ('FLOAT', {'default': .7, 'min': .05, 'max': 10, 'step': .05}),
        'vegetation': (['mesh', 'instances'],),
        'generate_lods': ('BOOLEAN', {'default': False}),
    }

    def run(self, tiles, triangle_budget, max_gap_m, vegetation, generate_lods, revision=0):
        gpu = bool(tiles.get('gpu'))
        return _stage('mesh', tiles, tiles_folder=tiles['tiles'].name,
                      method='NKSR' if gpu else 'Poisson', device='cuda' if gpu else 'cpu',
                      triangle_budget=triangle_budget, max_gap=max_gap_m, vegetation=vegetation, lods=generate_lods)


class LASerBake(_Stage):
    TITLE = 'LASer · Bake textures'
    DESCRIPTION = 'Bake scan RGB or optional imagery. Preview shows the first object’s UV texture.'
    RETURN_TYPES = ('LASER_TEXTURES', 'STRING')
    RETURN_NAMES = ('textured_scene', 'report')
    FIELDS = {
        'meshes': ('LASER_MESHES',),
        'texture_size': (['1024', '512', '2048', '256', '4096'],),
        'orthophoto_geotiff': ('STRING', {'default': ''}),
        'lidar_crs_override': ('STRING', {'default': ''}),
        'registered_photo_manifest': ('STRING', {'default': ''}),
    }

    @classmethod
    def IS_CHANGED(cls, orthophoto_geotiff, registered_photo_manifest, **kwargs):
        return _stamp(orthophoto_geotiff, imagery=True), _stamp(registered_photo_manifest)

    def run(self, meshes, texture_size, orthophoto_geotiff, lidar_crs_override, registered_photo_manifest, revision=0):
        return _stage('bake', meshes, tiles_folder=meshes['tiles'].name, mesh_folder=meshes['mesh'].name,
                      texture_size=int(texture_size), orthophoto=_path(orthophoto_geotiff),
                      lidar_crs=lidar_crs_override.strip(), photos=_path(registered_photo_manifest))


class LASerExport(_Stage):
    TITLE = 'LASer · Export scene'
    DESCRIPTION = 'Write a fresh output directory. Changing format reuses the baked scene.'
    OUTPUT_NODE = True
    RETURN_TYPES = ('STRING', 'STRING', 'STRING', 'STRING')
    RETURN_NAMES = ('manifest_path', 'output_directory', 'scene_path', 'report')
    FIELDS = {
        'textured_scene': ('LASER_TEXTURES',),
        'output_mode': (OUTPUT_MODES,),
        'output_folder': ('STRING', {'default': 'campus_rebuild'}),
    }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    def run(self, textured_scene, output_mode, output_folder, revision=0, blender_texture_budget_mib=DEFAULT_BUDGET_MIB):
        import folder_paths
        root = Path(clean(output_folder)).expanduser()
        if not root.is_absolute():
            root = Path(folder_paths.get_output_directory()) / root
        out = root.resolve() / f'run_{uuid.uuid4().hex[:8]}'
        return _stage('export', textured_scene, mesh_folder=textured_scene['mesh'].name,
                      bake_folder=textured_scene['bake'].name, output=str(out), mode=output_mode,
                      blender_texture_budget_mib=blender_texture_budget_mib)


STAGES = (LASerRuntime, LASerScan, LASerTiles, LASerMesh, LASerBake, LASerExport)
