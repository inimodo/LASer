import argparse, importlib, sys
p=argparse.ArgumentParser(); p.add_argument('--require-ai',action='store_true'); a=p.parse_args()
print('Python:',sys.executable)
failed=[]
for m in ['numpy','scipy','laspy','open3d','PIL','xatlas','trimesh','rasterio','pyproj']+(['torch','nksr'] if a.require_ai else []):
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
if failed: sys.exit('Missing or incompatible: '+', '.join(failed))
