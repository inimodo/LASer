import argparse, importlib, subprocess, sys
p=argparse.ArgumentParser(); p.add_argument('--geometry', action='store_true'); p.add_argument('--require-ai',action='store_true'); a=p.parse_args()
print('Python:', sys.version.split()[0], sys.executable, flush=True)
if sys.version_info >= (3, 14) and not (a.geometry or a.require_ai):
    from geometry_session import helper_python
    subprocess.run([str(helper_python()), '-E', '-s', '-X', 'utf8', __file__, '--geometry'], check=True)
    geometry = []
else:
    geometry = ['open3d', 'xatlas']
failed=[]
modules = ['numpy', 'scipy'] + geometry
if not a.geometry:
    modules.extend(['rosbags.rosbag1', 'laspy', 'lazrs', 'PIL', 'trimesh', 'rasterio', 'pyproj'])
if a.require_ai:
    modules.extend(['torch', 'nksr'])
for m in modules:
    try:
        pkg=importlib.import_module(m); print(m,'OK',getattr(pkg,'__version__',''))
    except Exception as e: print(m,'FAILED',repr(e)); failed.append(m)
if a.require_ai and 'torch' not in failed:
    import torch
    print('Torch CUDA:',torch.version.cuda,'available:',torch.cuda.is_available())
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(),torch.cuda.get_device_capability()); print('VRAM GiB:',torch.cuda.get_device_properties(0).total_memory/2**30)
        try: print('GPU computation:',(torch.ones(8,device='cuda')*2).sum().item())
        except Exception as e: print('GPU operation failed:',repr(e)); failed.append('GPU')
    else: failed.append('CUDA')
if not failed and not a.geometry and not a.require_ai:
    from scene_export import find_blender
    print('Blender:', find_blender() or 'not detected (install Blender before saving a scene)')
    from acceleration import TextureRasterizer
    from campus_core import cpu_threads
    atlas = TextureRasterizer('Auto')
    print('Available CPU threads:', cpu_threads())
    print('Atlas device:', atlas.name, atlas.reason)
    from aerial_weights import verified, weights_path
    print('Aerial model:', 'IGN FRACTAL RandLA-Net' if verified(weights_path()) else 'not installed. Rerun setup_windows.cmd')
    from parallel_work import cuda_cards
    for ordinal, count in cuda_cards('Auto'):
        import warp as wp
        print(f'Baking device {ordinal}: {wp.get_device(f"cuda:{ordinal}").name} ({count} SMs)')
if failed: sys.exit('Missing or incompatible: '+', '.join(failed))
