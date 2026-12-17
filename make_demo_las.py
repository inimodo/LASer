"""Generate synthetic metric, classified RGB LAS to smoke-test the pipeline."""
import argparse
import laspy
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('output',default='campus_demo.las',nargs='?'); a=p.parse_args()
x,y=np.meshgrid(np.linspace(0,20,180),np.linspace(0,20,180)); ground=np.c_[x.ravel(),y.ravel(),(.1*np.sin(x)).ravel()]
# Four walls and roof. Real lidar quality/orientation will differ.
u,z=np.meshgrid(np.linspace(4,12,100),np.linspace(0,5,75)); q=u.ravel(); h=z.ravel(); n=len(q)
roof=np.c_[x[(x>=4)&(x<=12)&(y>=4)&(y<=12)],y[(x>=4)&(x<=12)&(y>=4)&(y<=12)],np.full(((x>=4)&(x<=12)&(y>=4)&(y<=12)).sum(),5)]
wall=np.vstack([np.c_[q,np.full(n,4),h],np.c_[q,np.full(n,12),h],np.c_[np.full(n,4),q,h],np.c_[np.full(n,12),q,h],roof])
xyz=np.vstack([ground,wall])+[400000,5000000,200]; cl=np.r_[np.full(len(ground),2),np.full(len(wall),6)]
colors=np.vstack([np.tile([26000,36000,22000],(len(ground),1)),np.tile([47000,39000,30000],(len(wall),1))]).astype(np.uint16)
hdr=laspy.LasHeader(point_format=3,version='1.2'); hdr.offsets=np.floor(xyz.min(0)); hdr.scales=[.001]*3
las=laspy.LasData(hdr); las.x,las.y,las.z=xyz.T; las.classification=cl; las.red,las.green,las.blue=colors.T; las.write(a.output); print(a.output,len(xyz),'points')
