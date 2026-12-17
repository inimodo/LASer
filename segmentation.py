"""Optional separate-process Open3D-ML inference to avoid PyTorch ABI conflicts."""
from pathlib import Path
import subprocess, sys, tempfile
import numpy as np


def classify_external(xyz,rgb,rgb_valid,labels,python,config,checkpoint,temp):
    if not (python and config and checkpoint):
        raise ValueError('RandLA-Net requires segmentation Python, config YAML, and checkpoint paths. Use LAS classification otherwise.')
    with tempfile.TemporaryDirectory(dir=temp) as td:
        inp=Path(td)/'points.npz'; out=Path(td)/'labels.npy'
        np.savez(inp,xyz=xyz,rgb=rgb,rgb_valid=rgb_valid)
        worker=Path(__file__).with_name('seg_worker.py')
        subprocess.run([python,str(worker),str(inp),str(out),config,checkpoint],check=True)
        predicted=np.load(out)
        if predicted.shape!=labels.shape or not np.isin(predicted,[0,1,2,3,4,255]).all(): raise RuntimeError('Unexpected segmentation result')
        # Respect existing ASPRS classes and only classify unclassified samples.
        merged=labels.copy(); merged[labels==0]=predicted[labels==0]; return merged
