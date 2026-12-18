<img src="docs/laser.png" alt="LASer" width="216">

**Windows 11 x64 · LAS or LAZ in, textured 3D scene out.** LASer runs locally with or without ComfyUI. The native CPU workflow uses terrain triangulation and conventional Poisson reconstruction. No WSL, CUDA or photos are required.

### Install once

1. Install [Python 3.11 for Windows](https://www.python.org/downloads/release/python-3119/) using the **64-bit installer** with the Python launcher.
2. Extract LASer to a writable folder. For ComfyUI use `ComfyUI\custom_nodes\LASer`.
3. Double-click **`setup_windows.cmd`**. Wait for **Ready**, then restart ComfyUI. The worker installs separately under `%LOCALAPPDATA%\LASer\worker`.

### Convert a scan

- **File Explorer** · Drag a `.las` or `.laz` onto **`run_windows.cmd`** for a GLB in `output\run_*\`.
- **ComfyUI** · Load [laser_scene.json](workflows/laser_scene.json), paste the scan path, choose `output_mode` and queue. Leave `worker_python` blank. Results go to `ComfyUI\output\campus_rebuild\run_*\`.
- **PowerShell** · From the LASer folder, run `.\run_windows.cmd "C:\Scans\site.las" scene-unity`.

| Output mode | What to open |
|---|---|
| `scene-glb` · default | `scene.glb` with embedded textures |
| `scene-blend` | `scene.blend` with packed textures. Install Blender 4.x for Windows. |
| `scene-unity` | Built-in pipeline · Copy `Unity\` into `Assets\` and open `scene.unity`. |
| `scene-obj` | `scene.obj` with its MTL and PNG files |
| `tiles-glb`, `tiles-obj`, `tiles` | Separate assets in GLB, OBJ or both |
| `all` | Combined and separate GLB and OBJ files |

Start with a **30 m crop** in projected metres. Missing color appears gray. Check `manifest.json` for alignment and warnings. Use tiles for large scans. GLB and Blender staging must fit below 4 GiB.

[Windows guide, optional WSL2 GPU setup and licenses](docs/guide.md) · [Advanced workflow](workflows/campus_rebuild.json) · [Test status](PROGRESS.md)
