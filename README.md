# CampusRebuild for ComfyUI — v0.1

Local LAS/LAZ → separate, optimized 3D assets, tailored to Windows 11 / RTX 5080 (16 GB) / 32 GB RAM and a georeferenced aerial orthophoto. ComfyUI is the interface; reconstruction occurs in an isolated Python worker. Neither scan nor orthophoto is uploaded to an AI service.

## What the pipeline does

1. Streams LAS/LAZ in 500,000-point blocks; stores temporary spatial tiles on disk instead of reading the complete campus into RAM. Retains the shared local origin and source CRS in `manifest.json`.
2. Uses existing LAS classifications (ground, buildings, vegetation) or optionally runs local RandLA-Net for unlabeled points. Connected occupied XY cells approximate separate building/prop instances per tile. Unclassified points are still reconstructed rather than discarded.
3. Reconstructs ground as a variable-height triangulation; other surfaces default to the pretrained **NVIDIA NKSR neural surface reconstruction** model. Open3D Poisson is an explicit, non-AI diagnostic fallback, not an automatic silent replacement.
4. Filters surface triangles too far from measured data, assigns tiles by triangle centroid and performs mesh decimation.
5. UV-unwraps each asset, projects a georeferenced RGB orthophoto onto upward/near-horizontal visible surfaces using its CRS and affine transform, optionally projects calibrated ground photographs, and falls back to original LAS RGB or neutral gray for uncovered surfaces. Exports UV textures, MTL/OBJ and GLB; optional separate LOD 1/2 assets.
6. Writes a manifest with per-asset class, tile, triangles, photo/orthophoto coverage, texture size and vegetation placement metadata. `instances` vegetation mode does not produce tree models: use those approximate placements with your own foliage assets or choose `mesh`.

**Important:** this is a starter implementation, not a fully validated production tool. Core mathematics and workflow definitions have unit tests; the RTX 5080/NKSR build, actual Open3D-ML inference, xatlas/GLB export and real GeoTIFF run have not been executed in the development environment. Aerial ortho cannot show authentic vertical facade appearance. Buildings spanning tiles remain pieces, not automatically joined into one building. There is no automatic Point2Building/PolyFit architectural refinement in this release, no engine importer, no baked collision mesh, and no seam-welding guarantee. The photo projection is a practical approximation, not a multi-view texture-blending system. Use a representative crop first.

## 1. Install the ComfyUI node (Windows)

Extract the `ComfyUI-CampusRebuild` folder exactly once into the existing ComfyUI folder:

```text
ComfyUI/
  custom_nodes/
    ComfyUI-CampusRebuild/
      __init__.py
      worker.py
      setup_wsl.sh
      workflows/
      ...
```

Restart ComfyUI. No packages need to be installed in ComfyUI's Python. Search for **CampusRebuild • LAS/LAZ → Meshes** or drag `workflows/campus_rebuild.json` into ComfyUI. The node only invokes the worker with explicit paths. `campus_rebuild_api.json` is the equivalent backend API prompt, not the normal workflow file.

## 2. Install the isolated NKSR worker in WSL2 (recommended)

NKSR's current source supports the PyTorch 2.7 / CUDA 12.8 toolchain; it includes CUDA extensions that must be compiled and matching dependencies installed. On RTX 50-series use a Blackwell-capable build, not older CUDA 11.8 or 12.1 builds. This setup targets CUDA 12.8 and SM 12.0.

1. Update the Windows NVIDIA driver. In an elevated PowerShell, if WSL2 is not installed:

   ```powershell
   wsl --install -d Ubuntu
   ```

   Restart if prompted, launch Ubuntu, create a Linux user, then check `wsl -l -v` and `nvidia-smi` inside Ubuntu. WSL uses the Windows GPU driver; do **not** install a Linux NVIDIA display driver inside WSL.
2. In Ubuntu install `git`, build tools, Miniforge/Conda, and the **CUDA Toolkit 12.8 for WSL Ubuntu**. Consult NVIDIA's official WSL instructions and CUDA toolkit download for the exact distro: https://docs.nvidia.com/cuda/wsl-user-guide/index.html and https://developer.nvidia.com/cuda-toolkit-archive. `nvcc --version` must report 12.8. Initialize Conda in your shell. Make sure `nvcc` is on PATH (often `/usr/local/cuda-12.8/bin`).
3. In Ubuntu `cd` to the installed node's Windows folder (example — replace with your actual path):

   ```bash
   cd '/mnt/c/ComfyUI/custom_nodes/ComfyUI-CampusRebuild'
   bash setup_wsl.sh
   ```

   The script creates `$HOME/campus-env`, installs matching PyTorch and packages, clones NKSR into `$HOME/campus-nksr-src`, compiles it, and runs an import/CUDA probe. This may need many GB of download space and time; it does not change ComfyUI. If compilation fails, follow the upstream NKSR README and inspect the first compilation error. Do not mix torch-scatter wheels from different PyTorch/CUDA releases. Model weights may download on first reconstruction.
4. Copy the exact `Worker Python` path printed by the script into the ComfyUI node, e.g. `/home/alex/campus-env/bin/python`. Worker mode `WSL2`; distro name must match `wsl -l -q` (default `Ubuntu`).

**Alternative smoke test without NKSR:** in an isolated Python 3.11 environment on Windows or WSL, install `pip install -r requirements-worker.txt`, run `python probe.py`, then use method `Poisson` and device `cpu`. This only tests the non-neural I/O, tiling and mesh/texturing plumbing; it is not the recommended quality reconstruction. Native Windows NKSR compilation has not been validated; WSL2 is recommended for the AI path.

## 3. First test on your scan

Start with a **representative 30 × 30 m crop containing one building**, exported to LAS/LAZ (e.g. CloudCompare). Use the same CRS and metres as the original data. Full scans of 1–10 GB are processed in tiles, but even preview mode first reads/indexes the full input unless you provide a crop. Keep substantial free disk space for temporary tiles, model downloads, and exported textures. The temporary spool is removed after the process completes or handles an error.

In the ComfyUI workflow change these inputs:

| Field | Starting value |
|---|---|
| `scan_path` | `C:/campus/test_crop.laz` (your real file or a directory of LAS/LAZ files) |
| `orthophoto_geotiff` | `C:/campus/orthophoto.tif` (your actual georeferenced RGB TIFF, not just a JPG) |
| `lidar_crs_override` | Leave blank if LAS header has the real CRS. Otherwise enter its known CRS, e.g. `EPSG:xxxx`. Do not guess. |
| `worker_python` | Printed by WSL setup |
| `method` / `device` | `NKSR` / `cuda` |
| `segmentation` | `LAS classification` initially; if all points are unclassified, try RandLA-Net (setup below) |
| `tile_size_m` / `overlap_m` | 30 / 2 |
| `voxel_m` | 0.12 (increase to .20 if noisy or OOM; lower to .05 in a small dense test only) |
| `max_points_per_tile` | 400,000; if out of VRAM try 150,000–200,000 or smaller tiles |
| `triangle_budget` | 40,000 per asset per tile, not a campus total |
| `max_gap_m` | 0.7; reduce if it invents sheets; raise carefully for sparse data |
| `texture_size` | 1024, then 2048 for important buildings after testing |
| `vegetation` | `instances` (placement data) or `mesh` (expensive, rough scanned trees) |
| `preview_tiles` | `1`; set `0` to process all tiles |
| `generate_lods` | Off for first run; enable for additional 50% / 15% assets |

Queue Prompt. Progress appears in the ComfyUI terminal/backend log. Each run creates a new unique output directory under `ComfyUI/output/campus_rebuild` (or your chosen absolute folder), so completed work is not overwritten. Check `manifest.json` status and coverage. If a run fails, check logs; partial successful assets remain. If the WSL process is still running after cancelling in the UI, stop the worker from the Ubuntu terminal.

If the original scan contains both aerial and mobile data, first ensure their registration is consistent in CloudCompare; the pipeline assumes input XYZ coordinates are already aligned. All LAS files must use a consistent projected coordinate system in metres. Only enter CRS override when you know it is the real coordinate system; the worker does not reproject or repair mismatched scans automatically.

### Orthophoto limitations

The GeoTIFF must contain CRS and an affine geotransform. The worker converts LAS metric XY coordinates into the raster CRS, samples the image in bounded windows, and avoids steep surfaces using mesh normals and a local upper-envelope approximation. Verify known landmarks are correctly aligned; GPS/georeferencing differences and orthorectification can cause offsets. Doorways, windows, vertical walls, shaded areas and some courtyards will need further texturing. If no LAS RGB is available, the untextured areas are deliberately gray rather than fabricated. An orthophoto can have lighting and baked shadows, so the generated base color is not a physically de-lit PBR albedo.

## 4. Optional local AI object segmentation

Try the original LAS classification first. If LAS contains only class 0/1, the initial mesh will be separated geographically, not semantically. For model-based segmentation, run the **optional** isolated CPU setup in Ubuntu:

```bash
bash setup_seg_wsl.sh
```

Use the official Open3D-ML [model zoo](https://github.com/isl-org/Open3D-ML/blob/main/model_zoo.md). Download the corresponding RandLA-Net **PyTorch** checkpoint and `randlanet_semantickitti.yml` configuration for geometry-only mobile outdoor scans (config: https://github.com/isl-org/Open3D-ML/blob/main/ml3d/configs/randlanet_semantickitti.yml). Alternatively, the Semantic3D configuration and checkpoint require actual LiDAR RGB on every sampled point. Do not mix models/configurations. These are learned outdoor classes, not guaranteed campus object IDs; aerial imagery differs from training data and will need review.

In the ComfyUI node set `segmentation=RandLA-Net`, `segmentation_python=/home/YOUR_LINUX_USER/campus-seg-env/bin/python`, and the two config/checkpoint paths. The optional model runs in a separate CPU process to avoid conflicting Open3D/torch extension ABIs and GPU memory usage. It respects already classified LAS points. Expect CPU inference to be slower. This segmentation path is experimental; if dependency problems occur, keep LAS classification mode and classify the scan externally first. Connected components will not perfectly separate adjacent buildings or trees.

## 5. Optional registered ground-level photo texture

You only need this if you want authentic wall textures beyond the aerial ortho/LAS RGB. If you have overlapping original photos, use local COLMAP to reconstruct their camera poses and undistort the images. Its reconstruction is in an arbitrary coordinate frame. Export the resulting undistorted model as text (`cameras.txt`, `images.txt`) and measure at least 3 non-collinear corresponding 3D landmarks in COLMAP and the original LAS system (4–8 distributed across the campus is better). Save a JSON file such as:

```json
{"colmap":[[0,0,0],[1,0,0],[0,1,0]],"lidar":[[400000,5000000,200],[400010,5000000,200],[400000,5000010,200]]}
```

These are dummy coordinates, not your actual campus. Convert to a calibrated manifest:

```bash
$HOME/campus-env/bin/python register_colmap.py \
  --model /mnt/c/campus/undistorted/sparse_txt \
  --images /mnt/c/campus/undistorted/images \
  --pairs /mnt/c/campus/control_points.json \
  --output /mnt/c/campus/cameras.json
```

Check printed control-point residuals. Use only accurate registration; a poor fit will visibly misplace textures. Set `registered_photo_manifest` to the output JSON. Both ortho and registered photographs can be enabled; registered views override covered texels. This code handles undistorted pinhole cameras, nearest-visible view selection and a coarse depth test; it does not support arbitrary distorted raw camera models or automatic LiDAR-photo alignment. See https://colmap.github.io/format.html and https://colmap.github.io/cli.html.

## 6. Import into the engine

- OBJ/MTL/PNG: Z-up, metres; keep each matching set together. Can be imported into Blender and exported as FBX if the engine workflow prefers FBX. GLB: Y-up, metres, embedded base color, one material per asset.
- Mesh vertices use one common **campus-local origin** rather than massive map coordinates; each asset is already at its proper position relative to the others. Import all LOD0 assets with the same origin/transform. Engine-specific axis and metre-to-centimetre conversion may be needed. `manifest.json` supplies the offset back to georeferenced coordinates; do not casually add that offset to a floating-point game scene.
- Do not import `_LOD1` or `_LOD2` meshes as extra visible objects: link them as LODs in Unity/Unreal or use the engine's automated LODs. For high-resolution Unreal, test Nanite, World Partition and HLOD.
- Use vegetation placement metadata to place foliage instances. Use engine-made simple collision meshes rather than complex per-triangle collision everywhere. If buildings are sliced between tiles, merge or group them where individual object editing matters.

## Command-line option / demo

You can bypass ComfyUI and run the worker directly inside Ubuntu:

```bash
$HOME/campus-env/bin/python worker.py \
 --scan /mnt/c/campus/test_crop.laz \
 --orthophoto /mnt/c/campus/orthophoto.tif \
 --output /mnt/c/campus/test_out --method NKSR --preview-tiles 1
```

For synthetic test data (requires worker dependencies):

```bash
$HOME/campus-env/bin/python make_demo_las.py /tmp/campus_demo.las
$HOME/campus-env/bin/python worker.py --scan /tmp/campus_demo.las --output /tmp/campus_demo_out --method Poisson --device cpu --texture-size 512
```

Synthetic demo uses LAS RGB, so leave orthophoto blank. Run `python -m unittest discover -s tests -v` from the package root to repeat core regression checks.

## Upstream references / model licenses

- NKSR: https://github.com/nv-tlabs/NKSR (model weights have their own CC-BY-SA 4.0 licensing; review upstream terms before redistributing assets).
- Open3D-ML: https://github.com/isl-org/Open3D-ML (check the chosen pretrained weights/dataset terms).
- ComfyUI node API: https://docs.comfy.org/custom-nodes/backend/server_overview
- This package does not bundle any pretrained model weights, licensed imagery, or university data. Local model downloads and upstream installers use network access when you run them.
