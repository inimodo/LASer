"""ComfyUI front end. Heavy dependencies live in a separate worker process."""
from pathlib import Path
import json, os, subprocess, uuid

ROOT=Path(__file__).resolve().parent
OUTPUT_MODES = ['scene-glb', 'scene-obj', 'scene-blend', 'scene-unity', 'tiles-glb', 'tiles-obj', 'tiles', 'all']


def _native_worker():
    if os.name == 'nt':
        root = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
        installed = root / 'LASer' / 'worker' / 'Scripts' / 'python.exe'
        previous = Path.home() / 'campus-env' / 'Scripts' / 'python.exe'
        if not installed.is_file() and previous.is_file():
            return previous
        return installed
    return Path.home() / 'campus-env' / 'bin' / 'python'


def _compact_worker_mode(method, worker_python):
    # Keep existing compact prompts with an explicit WSL interpreter working.
    if os.name == 'nt' and (worker_python.startswith('/') or (method == 'NKSR' and not worker_python)):
        return 'WSL2'
    return 'native'


def _wsl_prefix(distro):
    return ['wsl.exe','-d',distro,'--exec']


def _wslpath(value,distro):
    if not value: return ''
    if str(value).startswith('/'): return str(value)
    value=str(Path(value).resolve())
    return subprocess.check_output(_wsl_prefix(distro)+['wslpath','-a','-u',value],text=True,encoding='utf-8').strip()


class CampusRebuild:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'scan_path':('STRING',{'default':'C:/campus/scan.las'}),
            'output_folder':('STRING',{'default':'campus_rebuild'}),
            'worker_mode':(['native','WSL2'],),
            'worker_python':('STRING',{'default':''}),
            'wsl_distro':('STRING',{'default':'Ubuntu'}),
            'method':(['Poisson','NKSR'],),
            'device':(['cpu','cuda'],),
            'segmentation':(['LAS classification','RandLA-Net','none'],),
            'tile_size_m':('FLOAT',{'default':30,'min':5,'max':200,'step':5}),
            'overlap_m':('FLOAT',{'default':2,'min':0,'max':10,'step':.5}),
            'voxel_m':('FLOAT',{'default':.12,'min':.02,'max':2,'step':.01}),
            'max_points_per_tile':('INT',{'default':400000,'min':25000,'max':3000000,'step':25000}),
            'triangle_budget':('INT',{'default':40000,'min':1000,'max':1000000,'step':1000}),
            'max_gap_m':('FLOAT',{'default':.7,'min':.05,'max':10,'step':.05}),
            'texture_size':(['1024','512','2048','256','4096'],),
            'vegetation':(['mesh','instances'],),
            'preview_tiles':('INT',{'default':0,'min':0,'max':1000}),
            'generate_lods':('BOOLEAN',{'default':False}),
            'orthophoto_geotiff':('STRING',{'default':''}),
            'lidar_crs_override':('STRING',{'default':''}),
            'registered_photo_manifest':('STRING',{'default':''}),
            'segmentation_python':('STRING',{'default':''}),
            'segmentation_config':('STRING',{'default':''}),
            'segmentation_checkpoint':('STRING',{'default':''}),
        }, 'optional': {'output_mode': (OUTPUT_MODES,)}}
    RETURN_TYPES=('STRING','STRING','STRING')
    RETURN_NAMES=('manifest_path','output_directory','scene_path')
    FUNCTION='run'
    CATEGORY='CampusRebuild'
    OUTPUT_NODE=True

    @classmethod
    def IS_CHANGED(cls,**kwargs): return float('NaN')

    def run(self,scan_path,output_folder,worker_mode,worker_python,wsl_distro,method,device,segmentation,tile_size_m,overlap_m,voxel_m,max_points_per_tile,triangle_budget,max_gap_m,texture_size,vegetation,preview_tiles,generate_lods,orthophoto_geotiff,lidar_crs_override,registered_photo_manifest,segmentation_python,segmentation_config,segmentation_checkpoint,output_mode='tiles'):
        import folder_paths
        # Windows Explorer's Copy as path includes a pair of double quotes.
        scan_path = scan_path.strip().strip('"')
        worker_python = worker_python.strip().strip('"')
        if not scan_path:
            raise ValueError('Provide a LAS/LAZ file or scan directory')
        scan=Path(scan_path).expanduser().resolve()
        if not scan.exists(): raise FileNotFoundError(f'Cannot find scan: {scan}')
        root=Path(output_folder).expanduser()
        if not root.is_absolute(): root=Path(folder_paths.get_output_directory())/root
        out=root.resolve()/f'run_{uuid.uuid4().hex[:8]}'
        out.parent.mkdir(parents=True,exist_ok=True)
        wsl=worker_mode=='WSL2'
        if wsl and os.name!='nt': raise RuntimeError('WSL2 worker mode is for Windows-hosted ComfyUI. Select native otherwise.')
        def path(v): return _wslpath(v,wsl_distro) if wsl else str(Path(v).expanduser().resolve()) if v else ''
        cmd=_wsl_prefix(wsl_distro) if wsl else []
        if not worker_python.strip():
            if wsl:
                home = subprocess.check_output(cmd + ['printenv', 'HOME'], text=True).strip()
                worker_python = home + '/campus-env/bin/python'
            else:
                worker_python = str(_native_worker())
                if not Path(worker_python).is_file():
                    hint = 'Run setup_windows.cmd or set worker_python.' if os.name == 'nt' else 'Set worker_python.'
                    raise FileNotFoundError(f'No worker at {worker_python}. {hint}')
        # No shell string interpolation: paths with spaces remain single arguments.
        cmd.append(worker_python)
        if not wsl:
            # Ignore Python configuration inherited from portable ComfyUI.
            cmd.extend(['-E', '-s', '-X', 'utf8'])
        cmd += [path(ROOT/'worker.py'),'--scan',path(scan),'--output',path(out),'--method',method,'--device',device,'--segmentation',segmentation,'--tile-size',str(tile_size_m),'--overlap',str(overlap_m),'--voxel',str(voxel_m),'--max-points',str(max_points_per_tile),'--triangle-budget',str(triangle_budget),'--max-gap',str(max_gap_m),'--texture-size',texture_size,'--vegetation',vegetation,'--preview-tiles',str(preview_tiles)]
        cmd.extend(['--output-mode', output_mode])
        if generate_lods: cmd.append('--lods')
        if orthophoto_geotiff: cmd.extend(['--orthophoto',path(orthophoto_geotiff)])
        if lidar_crs_override: cmd.extend(['--lidar-crs',lidar_crs_override])
        if registered_photo_manifest: cmd.extend(['--photos',path(registered_photo_manifest)])
        if segmentation=='RandLA-Net': cmd.extend(['--seg-python',segmentation_python,'--seg-config',path(segmentation_config),'--seg-checkpoint',path(segmentation_checkpoint)])
        print('[CampusRebuild] Starting local worker; progress appears in this console.',flush=True)
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        try:
            for line in proc.stdout:
                print('[CampusRebuild] '+line.rstrip(),flush=True)
                try:
                    import comfy.model_management
                    comfy.model_management.throw_exception_if_processing_interrupted()
                except ImportError: pass
            if proc.wait()!=0: raise RuntimeError(f'CampusRebuild worker exited with code {proc.returncode}. See console and partial manifest: {out}')
        finally:
            if proc.poll() is None: proc.terminate(); proc.wait()
            proc.stdout.close()
        manifest=out/'manifest.json'
        if not manifest.is_file(): raise RuntimeError('Worker returned without manifest')
        result=json.loads(manifest.read_text(encoding='utf-8'))
        if result.get('status')!='complete': raise RuntimeError(f'Worker did not complete: {manifest}')
        print(f'[CampusRebuild] Finished {len(result["assets"])} assets: {out}',flush=True)
        scenes = result['scenes']
        primary = scenes.get('glb') or next(iter(scenes.values()), '')
        scene_path = str(out / primary) if primary else ''
        if primary and not (out / primary).is_file():
            raise RuntimeError(f'Missing scene file: {scene_path}')
        return {'ui': {'text': [f'Exported {len(result["assets"])} assets to {scene_path or out}']},
                'result': (str(manifest), str(out), scene_path)}


class LASerScene(CampusRebuild):
    """Minimal scan-only workflow using the standard isolated worker."""
    @classmethod
    def INPUT_TYPES(cls):
        fields = CampusRebuild.INPUT_TYPES()['required']
        return {'required': {
            'scan_path': fields['scan_path'],
            'output_mode': (OUTPUT_MODES,),
            'method': fields['method'],
            'worker_python': fields['worker_python'],
        }}

    def run(self, scan_path, output_mode, method, worker_python):
        fields = CampusRebuild.INPUT_TYPES()['required']
        options = {name: spec[0][0] if isinstance(spec[0], list) else spec[1]['default']
                   for name, spec in fields.items()}
        worker_python = worker_python.strip().strip('"')
        options.update(scan_path=scan_path, output_mode=output_mode, method=method,
                       device='cuda' if method == 'NKSR' else 'cpu',
                       worker_mode=_compact_worker_mode(method, worker_python),
                       worker_python=worker_python)
        return super().run(**options)


NODE_CLASS_MAPPINGS = {'CampusRebuild': CampusRebuild, 'LASerScene': LASerScene}
NODE_DISPLAY_NAME_MAPPINGS = {
    'CampusRebuild': 'CampusRebuild • LAS/LAZ → Meshes (Advanced)',
    'LASerScene': 'LASer • LAS/LAZ → Scene',
}
