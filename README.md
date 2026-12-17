<img src="docs/laser.png" alt="LASer" width="216">

**Turn a local LAS or LAZ scan into a textured 3D scene** in ComfyUI or from the command line. LASer keeps objects aligned in metres and uses scan RGB or neutral gray. Georeferenced aerial imagery and registered photos are optional.

### Get started

1. Place the repo in `ComfyUI/custom_nodes/LASer` and restart ComfyUI. Install dependencies in a **separate worker environment**.
2. **GPU** · Follow the [WSL2 and CUDA 12.8 setup](docs/guide.md#2-install-the-isolated-nksr-worker-in-wsl2-recommended) and run `bash setup_wsl.sh` for NVIDIA NKSR. **CPU** · In a Python 3.11 virtual environment run `python -m pip install -r requirements-worker.txt` and choose **Poisson** for conventional reconstruction.
3. Drag [laser_scene.json](workflows/laser_scene.json) into ComfyUI. Set `scan_path`, choose `output_mode` and queue. Set `worker_python` if it differs from `~/campus-env/bin/python`. Windows uses Ubuntu in WSL2. For native Windows or extra settings use the [advanced workflow](workflows/campus_rebuild.json).

### Choose your output

| Mode | What to open |
|---|---|
| `scene-glb` · default | `scene.glb` with embedded textures |
| `scene-blend` | `scene.blend` with packed textures. Put Blender 4.x on the worker’s PATH. |
| `scene-unity` | Built-in pipeline · Copy `Unity/` into `Assets/` and open `scene.unity`. |
| `scene-obj` | `scene.obj` with its MTL and PNG files |
| `tiles-glb`, `tiles-obj`, `tiles` | Separate assets in GLB, OBJ or both |
| `all` | Combined and separate GLB and OBJ files |

**CLI example** from the project directory with the worker activated

```bash
python worker.py --scan scan.las --method Poisson --device cpu --output-mode scene-unity
```

Find results in `ComfyUI/output/campus_rebuild/run_*/` or `output/run_*/` for the CLI. Check `manifest.json` for the source origin, coordinate transforms and warnings. Start with a **30 m crop** in projected metres. Use tiles for large scans. GLB and Blender staging have a 4 GiB limit.

[Full guide and model licenses](docs/guide.md) · [Tested features and limitations](PROGRESS.md)
