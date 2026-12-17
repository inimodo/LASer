"""Windowed, CRS-aware aerial orthophoto projection; never projects onto steep facades."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def top_surface_mask(points,normals,support,tolerance):
    # Reject steep faces and surfaces below nearby measured surfaces.
    candidates=np.flatnonzero(np.abs(normals[:,2])>.65)
    mask=np.zeros(len(points),bool)
    if not len(candidates) or not len(support): return mask
    # Local XY upper envelope: avoids putting visible roof imagery on ground below buildings.
    tree=cKDTree(support[:,:2]); k=min(12,len(support))
    for batch in np.array_split(candidates,max(1,int(np.ceil(len(candidates)/50000)))):
        d,idx=tree.query(points[batch,:2],k=k,workers=4)
        if k==1: d=d[:,None]; idx=idx[:,None]
        height=np.where(d<=max(tolerance,0.5),support[idx,2],-np.inf).max(1)
        mask[batch]=np.isfinite(height)&(points[batch,2]>=height-tolerance)
    return mask


class OrthophotoProjector:
    def __init__(self,path,lidar_crs):
        import rasterio
        from pyproj import CRS,Transformer
        if not lidar_crs: raise ValueError('LAS CRS is missing. Supply the actual source CRS (e.g. EPSG:xxxx) in lidar_crs_override; do not guess.')
        self.ds=rasterio.open(Path(path))
        if self.ds.crs is None:
            self.ds.close(); raise ValueError('Orthophoto must have a defined GeoTIFF CRS')
        src=CRS.from_user_input(lidar_crs); dst=CRS.from_user_input(self.ds.crs)
        if src.is_geographic: self.ds.close(); raise ValueError('LiDAR coordinates must be projected, metric coordinates')
        self.transformer=Transformer.from_crs(src,dst,always_xy=True)
        names=[str(c.name).lower() for c in self.ds.colorinterp]
        self.bands=[names.index(c)+1 for c in ['red','green','blue']] if all(c in names for c in ['red','green','blue']) else [1,2,3] if self.ds.count>=3 else [1]
        self.alpha=names.index('alpha')+1 if 'alpha' in names else None

    def colors(self,points,normals,support,origin,initial,tolerance):
        from rasterio.windows import Window
        result=initial.copy(); covered=np.zeros(len(points),bool)
        candidate=np.flatnonzero(top_surface_mask(points,normals,support,tolerance))
        if not len(candidate): return result,covered
        world=points[candidate].astype(np.float64)+origin
        xx,yy=self.transformer.transform(world[:,0],world[:,1])
        col,row=(~self.ds.transform)*(np.asarray(xx),np.asarray(yy))
        inside=np.isfinite(col)&np.isfinite(row)&(col>=0)&(row>=0)&(col<self.ds.width)&(row<self.ds.height)
        ids=candidate[inside]; col=col[inside]; row=row[inside]
        if not len(ids): return result,covered
        x0,y0=int(np.floor(col.min())),int(np.floor(row.min())); x1,y1=int(np.floor(col.max()))+1,int(np.floor(row.max()))+1
        width,height=x1-x0,y1-y0
        # Limit each raster window to 16 million samples, even with very high-resolution imagery.
        ratio=max(1.,np.sqrt(width*height/16_000_000))
        ow,oh=max(1,int(np.ceil(width/ratio))),max(1,int(np.ceil(height/ratio)))
        bands=self.bands+([self.alpha] if self.alpha else [])
        data=self.ds.read(bands,window=Window(x0,y0,width,height),out_shape=(len(bands),oh,ow),masked=True)
        xx=np.clip(np.floor((col-x0)*ow/width).astype(int),0,ow-1); yy=np.clip(np.floor((row-y0)*oh/height).astype(int),0,oh-1)
        chosen=data[:,yy,xx]; valid=~np.ma.getmaskarray(chosen).any(axis=0)
        if self.alpha: valid &= chosen[-1].filled(0)>0; chosen=chosen[:-1]
        values=chosen.filled(0).T.astype(np.float32)
        if np.issubdtype(data.dtype,np.integer): values/=np.iinfo(data.dtype).max
        if values.shape[1]==1: values=np.repeat(values,3,axis=1)
        result[ids[valid]]=np.clip(values[valid],0,1); covered[ids[valid]]=True
        return result,covered

    def close(self): self.ds.close()
