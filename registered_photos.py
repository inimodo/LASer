"""Local registered photo projection. No EXIF-only alignment or hallucinated imagery.
Manifest cameras contain absolute LiDAR-world-to-camera matrices and intrinsics.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, minimum_filter
from campus_core import project, load_json


class PhotoProjector:
    def __init__(self, path):
        self.filename=Path(path).resolve(); self.data=load_json(path)
        self.cameras=self.data.get('cameras',[])
        if not self.cameras: raise ValueError('Photo manifest has no registered cameras')
        for c in self.cameras:
            if np.asarray(c['world_to_camera']).shape != (4,4) or len(c['intrinsics']) != 4:
                raise ValueError('Malformed photo camera matrix or intrinsics')

    def colors(self, points, support, origin, initial, *, center=None):
        """Project onto calibrated photos, approximating visibility with LiDAR z-buffer.
        points/support: centered coordinates. initial: float RGB fallback.
        Returns RGB, mask. Nearest visible camera wins, subject to point visibility.
        """
        n=len(points); result=initial.copy(); best=np.zeros(n); covered=np.zeros(n,bool)
        world=points.astype(np.float64)+origin; base=support.astype(np.float64)+origin
        # Use the same world-space camera shortlist for all strips of an atlas.
        if center is None:
            center = world.mean(0)
        def camera_dist(c):
            mat=np.asarray(c['world_to_camera'],float)
            return np.linalg.norm(np.linalg.solve(mat[:3,:3],-mat[:3,3])-center)
        for camera in sorted(self.cameras,key=camera_dist)[:32]:
            ip=Path(camera['image']); ip=ip if ip.is_absolute() else self.filename.parent/ip
            mat=np.asarray(camera['world_to_camera'],float); intr=camera['intrinsics']
            with Image.open(ip) as im: photo=np.asarray(im.convert('RGB'))
            h,w=photo.shape[:2]; u,v,z=project(world,mat,intr)
            ok=(z>0)&(u>=0)&(u<w-1)&(v>=0)&(v<h-1)
            ids=np.flatnonzero(ok)
            if not len(ids): continue
            # Coarse depth visibility from all supporting LiDAR points, not only object points.
            step=max(1,int(np.ceil(max(w,h)/1200)))
            zw,zh=(w+step-1)//step,(h+step-1)//step
            su,sv,sz=project(base,mat,intr)
            keep=(sz>0)&(su>=0)&(sv>=0)&(su<w)&(sv<h)
            if not np.any(keep): continue
            depth=np.full((zh,zw),np.inf,np.float32)
            np.minimum.at(depth,(np.floor(sv[keep]/step).astype(int),np.floor(su[keep]/step).astype(int)),sz[keep])
            depth=minimum_filter(depth,size=3)
            du=np.floor(u[ids]/step).astype(int); dv=np.floor(v[ids]/step).astype(int)
            nearest=depth[dv,du]
            # Conservative: require observed depth, reject points behind closer occluders.
            visibility=np.isfinite(nearest)&(z[ids]<=nearest+np.maximum(.35,.03*z[ids]))
            ids=ids[visibility]
            if not len(ids): continue
            # prefer shorter range and avoid image borders
            border=np.minimum.reduce([u[ids],v[ids],w-1-u[ids],h-1-v[ids]])
            score=np.clip(border/(.08*min(w,h)),0,1)/np.maximum(z[ids],.1)**2
            ids=ids[score>best[ids]]
            if not len(ids): continue
            border=np.minimum.reduce([u[ids],v[ids],w-1-u[ids],h-1-v[ids]])
            best[ids]=np.clip(border/(.08*min(w,h)),0,1)/np.maximum(z[ids],.1)**2
            # Sample calibrated pixel centers continuously on dense wall maps.
            coords = np.array([v[ids], u[ids]])
            for channel in range(3):
                result[ids, channel] = map_coordinates(photo[:, :, channel], coords,
                                                        order=1, output=np.float32)/255
            covered[ids]=True
        return result,covered
