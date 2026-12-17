"""Convert an UNDISTORTED COLMAP text model to a photo manifest, using known
correspondences between its reconstruction and absolute LAS world coordinates.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from campus_core import similarity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,help='folder with cameras.txt and images.txt')
    p.add_argument('--images',required=True,help='undistorted image folder')
    p.add_argument('--pairs',required=True,help='JSON {colmap:[[x,y,z],...], lidar:[[x,y,z],...]}')
    p.add_argument('--output',required=True)
    a=p.parse_args(); folder=Path(a.model); imgs=Path(a.images).resolve()
    pairs=json.loads(Path(a.pairs).read_text()); scale,r,t,res=similarity(pairs['colmap'],pairs['lidar'])
    intr={}
    for line in (folder/'cameras.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'): continue
        cid,model,w,h,*values=line.split(); values=list(map(float,values))
        if model=='PINHOLE': intr[cid]=values
        elif model=='SIMPLE_PINHOLE': f,cx,cy=values; intr[cid]=[f,f,cx,cy]
        else: raise ValueError('Use COLMAP image_undistorter first; requires PINHOLE or SIMPLE_PINHOLE')
    cams=[]; header=True
    for line in (folder/'images.txt').read_text().splitlines():
        if line.startswith('#'): continue
        if not header: header=True; continue
        if not line.strip(): continue
        header=False
        fields=line.split(maxsplit=9); _,qw,qx,qy,qz,tx,ty,tz,cid,name=fields
        rc=Rotation.from_quat([float(qx),float(qy),float(qz),float(qw)]).as_matrix()
        tc=np.array([tx,ty,tz],float)
        # x_colmap = R_align.T * (x_lidar - t_align) / scale
        rw=rc@r.T/scale; tw=tc-rw@t
        m=np.eye(4); m[:3,:3]=rw; m[:3,3]=tw
        # Keep camera Z in metres so depth tolerance makes physical sense.
        m[:3,:]*=scale
        target=imgs/name
        if not target.is_file(): raise FileNotFoundError(target)
        # relative paths permit using /mnt/c paths or native Windows locations consistently
        import os
        rel=os.path.relpath(target,Path(a.output).resolve().parent)
        cams.append({'image':rel,'intrinsics':intr[cid],'world_to_camera':m.tolist()})
    payload={'cameras':cams,'registration':{'scale':scale,'control_error_m':res.tolist(),'rmse_m':float(np.sqrt(np.mean(res**2)))}}
    Path(a.output).write_text(json.dumps(payload,indent=2)); print(json.dumps(payload['registration'],indent=2)); print(f'{len(cams)} photos')

if __name__=='__main__': main()
