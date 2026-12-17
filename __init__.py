"""ComfyUI front end. Heavy dependencies live in a separate worker process."""
from pathlib import Path
import json, os, re, subprocess, sys, uuid

ROOT=Path(__file__).resolve().parent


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
            'scan_path':('STRING',{'default':'C:/campus/scan.laz'}),
            'output_folder':('STRING',{'default':'campus_rebuild'}),
            'worker_mode':(['WSL2','native'],),
            'worker_python':('STRING',{'default':'/home/YOUR_LINUX_USER/campus-env/bin/python'}),
            'wsl_distro':('STRING',{'default':'Ubuntu'}),
            'method':(['NKSR','Poisson'],),
            'device':(['cuda','cpu'],),
            'segmentation':(['LAS classification','RandLA-Net','none'],),
            'tile_size_m':('FLOAT',{'default':30,'min':5,'max':200,'step':5}),
            'overlap_m':('FLOAT',{'default':2,'min':0,'max':10,'step':.5}),
            'voxel_m':('FLOAT',{'default':.12,'min':.02,'max':2,'step':.01}),
            'max_points_per_tile':('INT',{'default':400000,'min':25000,'max':3000000,'step':25000}),
            'triangle_budget':('INT',{'default':40000,'min':1000,'max':1000000,'step':1000}),
            'max_gap_m':('FLOAT',{'default':.7,'min':.05,'max':10,'step':.05}),
            'texture_size':(['1024','512','2048','256','4096'],),
            'vegetation':(['instances','mesh'],),
            'preview_tiles':('INT',{'default':1,'min':0,'max':1000}),
            'generate_lods':('BOOLEAN',{'default':False}),
            'orthophoto_geotiff':('STRING',{'default':'C:/campus/orthophoto.tif'}),
            'lidar_crs_override':('STRING',{'default':''}),
            'registered_photo_manifest':('STRING',{'default':''}),
            'segmentation_python':('STRING',{'default':''}),
            'segmentation_config':('STRING',{'default':''}),
            'segmentation_checkpoint':('STRING',{'default':''}),
        }}
    RETURN_TYPES=('STRING','STRING')
    RETURN_NAMES=('manifest_path','output_directory')
    FUNCTION='run'
    CATEGORY='CampusRebuild'
    OUTPUT_NODE=True

    @classmethod
    def IS_CHANGED(cls,**kwargs): return float('NaN')

    def run(self,scan_path,output_folder,worker_mode,worker_python,wsl_distro,method,device,segmentation,tile_size_m,overlap_m,voxel_m,max_points_per_tile,triangle_budget,max_gap_m,texture_size,vegetation,preview_tiles,generate_lods,orthophoto_geotiff,lidar_crs_override,registered_photo_manifest,segmentation_python,segmentation_config,segmentation_checkpoint):
        import folder_paths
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
        # No shell string interpolation: paths with spaces remain single arguments.
        cmd += [worker_python,path(ROOT/'worker.py'),'--scan',path(scan),'--output',path(out),'--method',method,'--device',device,'--segmentation',segmentation,'--tile-size',str(tile_size_m),'--overlap',str(overlap_m),'--voxel',str(voxel_m),'--max-points',str(max_points_per_tile),'--triangle-budget',str(triangle_budget),'--max-gap',str(max_gap_m),'--texture-size',texture_size,'--vegetation',vegetation,'--preview-tiles',str(preview_tiles)]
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
        manifest=out/'manifest.json'
        if not manifest.is_file(): raise RuntimeError('Worker returned without manifest')
        result=json.loads(manifest.read_text(encoding='utf-8'))
        if result.get('status')!='complete': raise RuntimeError(f'Worker did not complete: {manifest}')
        print(f'[CampusRebuild] Finished {len(result["assets"])} assets: {out}',flush=True)
        return {'ui':{'text':[f'Exported {len(result["assets"])} assets to {out}']},'result':(str(manifest),str(out))}

NODE_CLASS_MAPPINGS={'CampusRebuild':CampusRebuild}
NODE_DISPLAY_NAME_MAPPINGS={'CampusRebuild':'CampusRebuild • LAS/LAZ → Meshes'}
