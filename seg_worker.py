"""Open3D-ML RandLA-Net. Supports official SemanticKITTI (XYZ) or Semantic3D (XYZ+RGB) configs."""
import sys
from pathlib import Path
import numpy as np


def main():
    import open3d.ml.torch as ml
    from open3d.ml.utils import Config
    inp,out,config,ckpt=sys.argv[1:]
    data=np.load(inp); xyz=data['xyz'].astype(np.float32); xyz-=xyz.mean(0)
    cfg=Config.load_from_file(config)
    dataset=str(cfg.dataset.get('name','')).lower()
    model_cfg=dict(cfg.model); model_cfg.pop('name',None); model_cfg.pop('ckpt_path',None)
    pipeline_cfg=dict(cfg.pipeline); pipeline_cfg.pop('name',None); pipeline_cfg.pop('device',None)
    model=ml.models.RandLANet(**model_cfg)
    pipeline=ml.pipelines.SemanticSegmentation(model,device='cpu',**pipeline_cfg)
    pipeline.load_ckpt(ckpt_path=ckpt)
    # The official SemanticKITTI configuration is XYZ-only. Semantic3D expects RGB in [0,255].
    if dataset=='semantic3d':
        if not data['rgb_valid'].all(): raise ValueError('Semantic3D model requires real RGB for every point; use SemanticKITTI XYZ model instead.')
        feat=(data['rgb']*255).astype(np.float32)
    elif dataset=='semantickitti': feat=None
    else: raise ValueError('Use the official RandLA-Net SemanticKITTI or Semantic3D config/checkpoint pair.')
    result=pipeline.run_inference({'point':xyz,'feat':feat,'label':np.zeros(len(xyz),np.int32)})
    raw=np.asarray(result['predict_labels'],dtype=int).reshape(-1)
    # Open3D-ML inference scores index training classes 0..C-1, excluding ignored label 0.
    if dataset=='semantickitti':
        mapping=np.array([4,4,4,4,4,4,4,4,1,1,1,1,2,4,3,3,1,4,4],np.uint8)
    else:
        # man-made terrain, natural terrain, high veg, low veg, buildings, hardscape, artefacts, cars
        mapping=np.array([1,1,3,3,2,4,255,4],np.uint8)
    if len(raw)!=len(xyz) or (raw<0).any() or (raw>=len(mapping)).any(): raise RuntimeError('Unexpected prediction labels; check config/checkpoint training class order.')
    np.save(out,mapping[raw])

if __name__=='__main__': main()
