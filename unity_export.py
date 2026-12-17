"""Write a self-contained Unity Assets subfolder using Unity's text serialization."""
from uuid import uuid4

import numpy as np


HEADER = "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n"


def metadata(path, importer, settings=''):
    # Separate runs may coexist in one project. Never reuse their GUIDs.
    guid = uuid4().hex
    path.with_name(path.name + '.meta').write_text(
        f'fileFormatVersion: 2\nguid: {guid}\n{importer}:\n  externalObjects: {{}}\n{settings}',
        encoding='utf-8')
    return guid


def vector(v):
    return '{x: %.9g, y: %.9g, z: %.9g}' % tuple(v)


def write_mesh(path, name, verts, faces, uv):
    # LAS Z-up -> Unity Y-up. The reflection also reverses triangle winding.
    xyz = verts[:, [0, 2, 1]].astype('<f4')
    indices = faces[:, [0, 2, 1]].astype('<u4' if len(xyz) > 65535 else '<u2')
    triangles = xyz[indices]
    normals = np.zeros_like(xyz)
    area = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    for corner in indices.T:
        np.add.at(normals, corner, area)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)

    # Interleaved float32 position, normal, UV0. Unity reserves slots 2/3 for
    # tangent and color, then slots 5..13 for extra UVs and skinning.
    vertices = np.column_stack((xyz, normals, uv)).astype('<f4')
    layout = {0: (0, 3), 1: (12, 3), 4: (24, 2)}
    channels = ''
    for i in range(14):
        offset, dimension = layout.get(i, (0, 0))
        channels += f'    - stream: 0\n      offset: {offset}\n      format: 0\n      dimension: {dimension}\n'
    lo, hi = xyz.min(0), xyz.max(0)
    bounds = f'{{m_Center: {vector((lo + hi) / 2)}, m_Extent: {vector((hi - lo) / 2)}}}'
    path.write_text(HEADER + f"""--- !u!43 &4300000
Mesh:
  m_Name: {name}
  serializedVersion: 10
  m_SubMeshes:
  - serializedVersion: 2
    firstByte: 0
    indexCount: {indices.size}
    topology: 0
    baseVertex: 0
    firstVertex: 0
    vertexCount: {len(xyz)}
    localAABB: {bounds}
  m_MeshCompression: 0
  m_IsReadable: 1
  m_KeepVertices: 1
  m_KeepIndices: 1
  m_IndexFormat: {int(indices.itemsize == 4)}
  m_IndexBuffer: {indices.tobytes().hex()}
  m_VertexData:
    serializedVersion: 3
    m_VertexCount: {len(xyz)}
    m_Channels:
{channels}    m_DataSize: {vertices.nbytes}
    _typelessdata: {vertices.tobytes().hex()}
  m_LocalAABB: {bounds}
  m_MeshUsageFlags: 0
""", encoding='utf-8')
    return metadata(path, 'NativeFormatImporter', '  mainObjectFileID: 4300000\n')


def write_material(path, name, texture):
    path.write_text(HEADER + f"""--- !u!21 &2100000
Material:
  serializedVersion: 8
  m_Name: {name}
  m_Shader: {{fileID: 46, guid: 0000000000000000f000000000000000, type: 0}}
  m_CustomRenderQueue: -1
  m_SavedProperties:
    serializedVersion: 3
    m_TexEnvs:
    - _MainTex:
        m_Texture: {{fileID: 2800000, guid: {texture}, type: 3}}
        m_Scale: {{x: 1, y: 1}}
        m_Offset: {{x: 0, y: 0}}
    m_Floats:
    - _Glossiness: 0
    - _Metallic: 0
    m_Colors:
    - _Color: {{r: 1, g: 1, b: 1, a: 1}}
""", encoding='utf-8')
    return metadata(path, 'NativeFormatImporter', '  mainObjectFileID: 2100000\n')


class UnityScene:
    def __init__(self, directory):
        self.assets = directory / 'Data'
        self.assets.mkdir(parents=True)
        self.scene = directory / 'scene.unity'
        self.scene.write_text(HEADER, encoding='utf-8')
        metadata(self.scene, 'DefaultImporter')
        self.count = 0

    def add(self, name, verts, faces, uv, png):
        texture = self.assets / (name + '.png')
        texture.write_bytes(png)
        tex_guid = metadata(texture, 'TextureImporter', '  maxTextureSize: 4096\n  textureType: 0\n')
        mat = write_material(self.assets / (name + '.mat'), name, tex_guid)
        mesh = write_mesh(self.assets / (name + '.asset'), name, verts, faces, uv)
        obj = 1000 + self.count * 4
        with self.scene.open('a', encoding='utf-8') as stream:
            stream.write(f"""--- !u!1 &{obj}
GameObject:
  serializedVersion: 6
  m_Component:
  - component: {{fileID: {obj+1}}}
  - component: {{fileID: {obj+2}}}
  - component: {{fileID: {obj+3}}}
  m_Layer: 0
  m_Name: {name}
  m_TagString: Untagged
  m_IsActive: 1
--- !u!4 &{obj+1}
Transform:
  m_GameObject: {{fileID: {obj}}}
  m_LocalRotation: {{x: 0, y: 0, z: 0, w: 1}}
  m_LocalPosition: {{x: 0, y: 0, z: 0}}
  m_LocalScale: {{x: 1, y: 1, z: 1}}
  m_Children: []
  m_Father: {{fileID: 0}}
  m_RootOrder: {self.count}
--- !u!33 &{obj+2}
MeshFilter:
  m_GameObject: {{fileID: {obj}}}
  m_Mesh: {{fileID: 4300000, guid: {mesh}, type: 2}}
--- !u!23 &{obj+3}
MeshRenderer:
  m_GameObject: {{fileID: {obj}}}
  m_Enabled: 1
  m_CastShadows: 1
  m_ReceiveShadows: 1
  m_RenderingLayerMask: 1
  m_Materials:
  - {{fileID: 2100000, guid: {mat}, type: 2}}
""")
        self.count += 1
