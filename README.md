<img src="docs/laser.png" alt="LASer" width="216">

**Windows 11 x64 · LAS, LAZ or ROS1 .bag → textured 3D scenes.** LASer groups buildings, trees and props locally. Orthophotos are optional.

### Install or update

1. Install standard **[Python 3.15.3 x64](https://www.python.org/downloads/release/python-3153/)** or run `py install 3.15.3` with Python Install Manager.
2. Place LASer in `ComfyUI\custom_nodes\LASer` or a writable standalone folder. Run **`setup_windows.cmd`**. Wait for **Ready**. ComfyUI keeps its own Python.
3. For ECW, see [reader setup and licensing](docs/guide.md#ecw-and-geotiff-folders). Run **`setup_ecw.cmd`** if needed. Restart ComfyUI.

### Run in ComfyUI

Load a fresh **[laser_scene.json](workflows/laser_scene.json)**.

1. In **00 · Project inputs**, paste `scan_path`. Leave `orthophotos` blank for scan color or select an ECW or GeoTIFF folder.
2. **[Car scans](docs/guide.md#car-scans)** accept PointCloud2 or raw Ouster packets. Select the Ouster `lidar.json` in `bag_metadata`. Keep `bag_shading` on **Filtered intensity** for grayscale or choose **Neutral** to inspect geometry. Try `bag_frame_limit=30` first, then `0` for the full drive.
3. Keep Poisson, Auto CUDA and a blank `worker_python`. Choose `output_mode` and run. Stage **06** shows the file path.

| Output mode | What to open |
|---|---|
| `scene-blend` · graph default | `scene.blend` with packed textures. Opens in Solid mode in Blender 4.x or 5.x. |
| `scene-unity` | Copy `Unity\` into `Assets\` and open `scene.unity` in a Built-in project. |
| `scene-glb` · launcher default | `scene.glb` with embedded textures |
| `scene-obj` | `scene.obj` with MTL and PNG files |
| `tiles-glb`, `tiles-obj`, `tiles` | Separate GLB, OBJ or both |
| `all` | Combined and separate GLB and OBJ |

**Recover a Blender scene** · Drag the existing `.blend` onto **`recover_blend.cmd`**. Open the new `_safe.blend` copy. [Blender memory settings](docs/guide.md#blender-memory-and-recovery)

**Standalone** · Drag a scan onto **`run_windows.cmd`** or use PowerShell in the LASer folder.

`.\run_windows.cmd "C:\Scans\site.las" scene-blend "C:\Scans\Ortho"`

Include nearby ground for cleanup. Check **04** for [wall support](docs/guide.md#building-walls). Optional `infer_windows` adds illustrative windows to unseen walls. [8K and texture preview](docs/guide.md#building-textures) · GLB limit 4 GiB.

[Windows guide, debugging, GPU and licenses](docs/guide.md) · [Test status](PROGRESS.md)
