import json, tempfile, unittest, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from campus_core import tile_indices, spatial_sample, laser_classes, similarity, project, raster_surface, obj_export
from worker import clusters
from registered_photos import PhotoProjector
from PIL import Image

class TestCore(unittest.TestCase):
    def test_tiles_and_sample(self):
        xyz=np.array([[0,0,0],[.01,.01,.01],[31,-.1,0],[29,30,1]])
        np.testing.assert_array_equal(tile_indices(xyz,30),[[0,0],[0,0],[1,-1],[0,1]])
        p,c=spatial_sample(xyz,.1,10,np.arange(4)); self.assertEqual(len(p),3); self.assertEqual(set(c),{0,2,3})
    def test_laser(self):
        np.testing.assert_array_equal(laser_classes([1,2,3,4,5,6,7,11,18,9]),[0,1,3,3,3,2,255,1,255,0])
    def test_similarity(self):
        a=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
        r=np.array([[0,-1,0],[1,0,0],[0,0,1]],float); t=np.array([100,200,4]); b=a@r.T*4+t
        s,rr,tt,err=similarity(a,b); np.testing.assert_allclose(s,4); np.testing.assert_allclose(rr,r,atol=1e-10); np.testing.assert_allclose(tt,t); self.assertLess(err.max(),1e-10)
    def test_projection(self):
        u,v,z=project(np.array([[0,0,2],[1,1,2]]),np.eye(4),[100,100,50,40]); np.testing.assert_allclose(u,[50,100]); np.testing.assert_allclose(v,[40,90]); np.testing.assert_allclose(z,[2,2])
    def test_uv(self):
        verts=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float); faces=np.array([[0,1,2],[0,2,3]])
        pos,valid=raster_surface(verts,faces,verts[:,:2],16)
        self.assertTrue(valid.all()); np.testing.assert_allclose(pos[0,0],[.03125,.96875,0])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'asset.obj'; obj_export(path,verts,faces,verts[:,:2],'asset.png'); self.assertIn('f 1/1 2/2 3/3',path.read_text()); self.assertTrue(path.with_suffix('.mtl').exists())
    def test_ortho_top_mask(self):
        from orthophoto import top_surface_mask
        points=np.array([[0,0,5],[0,0,0],[1,0,3]],float)
        normals=np.array([[0,0,1],[0,0,1],[1,0,0]],float)
        support=np.array([[0,0,5],[0,0,0],[1,0,3]],float)
        np.testing.assert_array_equal(top_surface_mask(points,normals,support,.7),[True,False,False])
    def test_uv_normals(self):
        p,v,n=raster_surface(np.array([[0,0,0],[1,0,0],[0,1,0]],float),np.array([[0,1,2]]),np.array([[0,0],[1,0],[0,1]]),8,return_normals=True)
        np.testing.assert_allclose(n[v],np.tile([0,0,1],(v.sum(),1)))
    def test_clusters(self):
        xyz=np.array([[0,0,0],[.2,0,1],[9,9,0],[9,9.2,0]])
        self.assertEqual(sorted(len(x) for x in clusters(xyz,1,1)),[2,2])
    def test_registered_projection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); im=np.zeros((100,100,3),np.uint8); im[:]=[255,0,0]; Image.fromarray(im).save(p/'image.png')
            (p/'c.json').write_text(json.dumps({'cameras':[{'image':'image.png','intrinsics':[50,50,50,50],'world_to_camera':np.eye(4).tolist()}]}))
            pts=np.array([[0,0,5],[0,0,15]],float)
            col,valid=PhotoProjector(p/'c.json').colors(pts,pts,np.zeros(3),np.full((2,3),.5))
            self.assertTrue(valid[0]); self.assertFalse(valid[1]); np.testing.assert_array_equal(col[0],[1,0,0]); np.testing.assert_array_equal(col[1],[.5,.5,.5])
    def test_registered_subpixel_color(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            im = np.zeros((10, 10, 3), np.uint8)
            im[5:7, 5:7, 0] = 255
            Image.fromarray(im).save(root/'image.png')
            camera = dict(image='image.png', intrinsics=[1, 1, 4.5, 4.5], world_to_camera=np.eye(4).tolist())
            (root/'c.json').write_text(json.dumps({'cameras': [camera]}))
            pts = np.array([[0, 0, 1]], float)
            colors, seen = PhotoProjector(root/'c.json').colors(pts, pts, np.zeros(3), np.zeros((1, 3)))
            self.assertTrue(seen[0])
            np.testing.assert_allclose(colors[0], [.25, 0, 0])

    def test_workflow_inputs(self):
        from comfy_loader import node
        from scene_export import MODES
        self.assertEqual(node.OUTPUT_MODES, list(MODES))
        for stem in ('campus_rebuild', 'laser_compact'):
            wf = json.loads((ROOT / f'workflows/{stem}.json').read_text())['nodes'][0]
            api = json.loads((ROOT / f'workflows/{stem}_api.json').read_text())['1']
            cls = node.NODE_CLASS_MAPPINGS[api['class_type']]
            fields = cls.INPUT_TYPES()
            self.assertTrue(cls.OUTPUT_NODE)
            self.assertEqual(wf['type'], api['class_type'])
            self.assertEqual(list(api['inputs']), list(fields['required']) + list(fields.get('optional', {})))
            self.assertEqual(wf['widgets_values'], list(api['inputs'].values()))
            self.assertEqual([o['name'] for o in wf['outputs']], list(cls.RETURN_NAMES))
            self.assertEqual(api['inputs']['output_mode'], 'scene-glb')
            self.assertEqual(api['inputs']['method'], 'Poisson')
            if stem == 'campus_rebuild':
                self.assertEqual(api['inputs']['worker_mode'], 'native')
                self.assertEqual(api['inputs']['device'], 'cpu')
            self.assertFalse(api['inputs'].get('orthophoto_geotiff'))
            self.assertFalse(api['inputs'].get('preview_tiles'))

if __name__=='__main__': unittest.main()
