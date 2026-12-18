<img src="docs/laser.png" alt="LASer" width="216">

**Windows 11 x64 · LAS or LAZ in, textured 3D scene out.** LASer runs locally. The default CPU workflow triangulates terrain and uses Poisson for other surfaces. It works without WSL, CUDA or photos.

### Install once

1. Install standard **[Python 3.15.3 x64](https://www.python.org/downloads/release/python-3153/)** or run `py install 3.15.3` with Python Install Manager.
2. Extract LASer into `ComfyUI\custom_nodes\LASer` or a writable standalone folder.
3. Double-click **`setup_windows.cmd`**. Wait for **Ready**, then restart ComfyUI. Setup installs a private Python 3.13 geometry helper. ComfyUI keeps its own Python.

### Run in ComfyUI

Drag **[laser_scene.json](workflows/laser_scene.json)** into ComfyUI. Saved one-node workflows stay unchanged.

1. Keep **01** on `Poisson (native CPU)` with `worker_python` blank. Paste the scan path into **02**.
2. Set `preview_tiles` on **03** to `1` for a test or `0` for all tiles. **04** builds meshes and **05** bakes textures.
3. Choose `output_mode` on **06** and run. Open the reported file under `output\campus_rebuild\run_*\`.

**Debug** · Select a report below a stage and use **Run Branch** to stop there. Check its log. Increase `revision` to rerun that stage. Changing only the format reuses cached meshes and textures.

| Output mode | What to open |
|---|---|
| `scene-blend` · workflow default | `scene.blend` with packed textures. Requires Blender 4.x. |
| `scene-unity` | Copy `Unity\` into `Assets\` and open `scene.unity` in a Built-in project. |
| `scene-glb` · launcher default | `scene.glb` with embedded textures |
| `scene-obj` | `scene.obj` with its MTL and PNG files |
| `tiles-glb`, `tiles-obj`, `tiles` | Separate assets in GLB, OBJ or both |
| `all` | Combined and separate GLB and OBJ files |

**Standalone** · Drag a scan onto **`run_windows.cmd`** or run `.\run_windows.cmd "C:\Scans\site.las" scene-unity` in PowerShell. See `output\run_*\`.

Start with a **30 m crop** in projected metres. Missing color appears gray. Check `manifest.json` for alignment and warnings. GLB and Blender staging must fit below 4 GiB.

[Windows guide, debugging, optional NKSR and licenses](docs/guide.md) · [Test status](PROGRESS.md)
