<img src="docs/laser.png" alt="LASer" width="216">

**Windows 11 x64 · LAS/LAZ and optional orthophotos → textured 3D scenes.** LASer groups buildings, trees and props locally. Scan-guided walls follow LiDAR side returns and fill gaps from the roof to the ground.

### Install or update

1. Install standard **[Python 3.15.3 x64](https://www.python.org/downloads/release/python-3153/)** or run `py install 3.15.3` with Python Install Manager.
2. Place LASer in `ComfyUI\custom_nodes\LASer` or a writable standalone folder. Run **`setup_windows.cmd`**. Wait for **Ready**. ComfyUI keeps its own Python.
3. For ECW, see [reader setup and licensing](docs/guide.md#ecw-and-geotiff-folders). Run **`setup_ecw.cmd`** if needed. Restart ComfyUI.

### Run in ComfyUI

Load a fresh **[laser_scene.json](workflows/laser_scene.json)**. Saved graphs keep their old controls.

1. In **00 · Project inputs**, paste `scan_path`. Set `orthophotos` to the folder containing matching `.ecw`, `.eww` and `.prj` files or GeoTIFFs. Leave blank for scan color.
2. Keep Poisson, automatic CUDA acceleration and a blank `worker_python`. Right-click **Scan & orthophotos** and choose **Run Branch** to check coverage.
3. Choose `output_mode` and run. Use `preview_tiles=1` for a test and `0` for the whole scene. Check the final report for the file path.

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

Start with a **30 m crop** in projected metres. If wall strips appear as trees, try [LAS + facade repair](docs/guide.md#building-walls) and check **04**. Unseen walls are inferred and can stay gray. Each GLB must fit below 4 GiB.

[Windows guide, debugging, GPU and licenses](docs/guide.md) · [Test status](PROGRESS.md)
