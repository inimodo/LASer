# LASer for Windows 11 x64

## Native setup

1. Install [CPython 3.15.3 x64](https://www.python.org/downloads/release/python-3153/) for Windows. With the [Python Install Manager](https://www.python.org/downloads/windows/) use `py install 3.15.3`. Confirm `py -3.15 -V` reports `Python 3.15.3`. Setup also checks `python` on PATH if the launcher selects another version. Choose the standard build. Free-threaded builds are unsupported.
2. Extract the repository into a writable folder such as `C:\LASer`, or into `ComfyUI\custom_nodes\LASer` for ComfyUI. Keep the path short to leave room for generated names. Make sure `setup_windows.cmd` and `__init__.py` are directly inside the LASer folder.
3. Double-click `setup_windows.cmd`. It creates a private environment at `%LOCALAPPDATA%\LASer\worker-3.15.3`, downloads binary dependencies, runs `pip check` and checks imports. Wait for **Ready**. Rerun after dependency updates. For missing Open3D DLLs, check the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
4. Drag one metric LAS or LAZ scan onto `run_windows.cmd` for a GLB. To choose another format, open PowerShell in the LASer folder and run the command below. Results appear under `output\run_<id>\` in that folder. Each run has its own manifest and directory.

```powershell
.\run_windows.cmd "C:\Scans\West Campus.las" scene-blend
```

## Run and debug the ComfyUI workflow

Update the entire LASer folder in `ComfyUI\custom_nodes`, run `setup_windows.cmd` and restart ComfyUI. Drag a fresh [laser_scene.json](../workflows/laser_scene.json) onto the canvas. An existing saved graph keeps its original nodes and settings. If any LASer nodes are missing, confirm the new `workflow_nodes.py` is next to `__init__.py` and check the ComfyUI startup log. The six text panels use ComfyUI's built-in **Preview as Text**. The graph was tested with ComfyUI 0.49.0.

| Stage | What to set | What to check in its report |
|---|---|---|
| 01 · Check workers | Use `Poisson (native CPU)` with `worker_python` blank. | Worker and helper Python versions, Blender location. A missing Blender installation still allows GLB and Unity. |
| 02 · Inspect scan | Paste a LAS, LAZ or scan folder path from Explorer's **Copy as path**. | Header point count, extent, CRS and RGB availability. A missing CRS requires checking metre units yourself. |
| 03 · Tile and classify | Start with `LAS classification` and `preview_tiles=1`. Set `0` for all tiles. | Counts include overlap. The first tile appears from above. Teal marks ground, orange buildings, green vegetation, purple props and gray unclassified points. |
| 04 · Reconstruct meshes | Set a triangle budget per object, vegetation mode and optional LODs. | Object and triangle counts, missing tiles, placements and LODs. For sparse data try a smaller voxel or a denser crop. |
| 05 · Bake textures | Choose the texture size. Leave imagery fields blank for LAS RGB. | Inspect the first object's UV texture, imagery coverage and warnings. Gray indicates missing color. |
| 06 · Export scene | Choose the format and output folder. The supplied graph selects `scene-blend`. | Open the reported scene or tiles folder. Inspect `manifest.json` for object names, transforms, coverage and warnings. |

**Stop at a stage.** Right-click its report panel and choose **Run Branch** or select the panel and use **Queue Selected Output Nodes**. For example, run **Worker & Blender** before entering a scan, then run **Class counts** to inspect the first tile before meshing. The normal Run button processes the full graph. The matching [API prompt](../workflows/laser_scene_api.json) has report IDs 7 through 12 in stage order. To stop after tiling, include `"partial_execution_targets": ["9"]` alongside `"prompt"` in the request to `/prompt`.

**Retry a failure.** Check the highlighted node and its error. Worker logs go to `ComfyUI\temp\laser\` by default. The report or error gives the exact log path. Correct the setting and queue again. ComfyUI can reuse earlier cached results. Change only `output_mode` to re-export the same scene. Increase a node's `revision` to force a fresh run from there, for example after replacing a camera image without changing its manifest. Each export writes a new `ComfyUI\output\campus_rebuild\run_<id>\` by default.

**Temporary storage.** Stage 03 reads the whole input, even for one preview tile. Choose a small crop first. Allow free space for temporary samples, UV meshes and textures in ComfyUI's temp folder. Cache eviction or a restart can remove these files and require recomputation. Save any logs you need before restarting. For a single streaming pass use [laser_compact.json](../workflows/laser_compact.json) or the Windows launcher.

### If the Ubuntu check fails

An older **LASerScene** prompt with `NKSR` and an empty worker path asks WSL2 for the Ubuntu home directory. If `wsl.exe -d Ubuntu --exec printenv HOME` fails, the scan and Blender have not yet been opened. For Windows CPU operation, select `Poisson` and clear `worker_python`. The advanced node also needs `worker_mode=native` and `device=cpu`. The new graph uses native Windows by default.

For neural reconstruction, follow the [optional NKSR setup](#optional-nvidia-nksr-worker-in-wsl2). In PowerShell, check `wsl -l -v` and run `wsl -d Ubuntu --exec printenv HOME` with the exact installed distribution name. It should print a Linux home directory. Enter that distribution on **01**, select `NKSR (WSL2 + CUDA)` and run **Worker & Blender** to check the worker and CUDA before processing the scan. The graph stops on a failed check and preserves the selected method.

### How the worker is isolated

A blank native worker field selects `%LOCALAPPDATA%\LASer\worker-3.15.3\Scripts\python.exe`. Leave ComfyUI’s bundled interpreter alone. Python 3.15.3 handles LAS/LAZ streaming, tiling, segmentation orchestration, texture baking, scene assembly and export. Open3D and xatlas do not publish Python 3.15 Windows wheels. Setup uses `uv` to install CPython 3.13.18 under `%LOCALAPPDATA%\LASer\runtimes` and a private geometry environment inside the worker. No separate Python installation or PATH change is needed for this helper. Setup needs network access to PyPI and GitHub releases.

The worker starts one helper per scan for triangulation, Poisson meshing, simplification and UV unwrapping. It exchanges one object's numeric arrays at a time through the temporary run folder. Scans stay local. Keep both environments together. Rerun setup to repair a missing helper. The optional WSL2 AI workers keep their existing Python 3.11 and CUDA dependencies. Blender runs its own bundled Python.

### Output choices

Use the same value in the ComfyUI dropdown or after `--output-mode`.

| Mode | Files | Typical use |
|---|---|---|
| `scene-glb` (launcher default) | `scene.glb` with embedded PNGs | Open the complete scene in a single import |
| `scene-blend` (graph default) | `scene.blend` with packed textures | Edit objects in Blender |
| `scene-unity` | `Unity/scene.unity` plus Data and metadata | Open in a Unity Built-in project |
| `scene-obj` | `scene.obj`, `scene.mtl`, PNGs | Edit named objects and external textures |
| `tiles-glb` | Individual self-contained GLBs | Stream or import large scans in pieces |
| `tiles-obj` | Individual OBJ/MTL/PNG sets | Edit selected parts |
| `tiles` | Both individual formats | Original CampusRebuild layout |
| `all` | GLB and OBJ scenes and both individual formats | Compare formats or prepare multiple deliveries |

Stage 06 and both legacy nodes return `manifest_path`, `output_directory` and `scene_path` strings. The last is empty for tiles-only modes and points to the GLB for `all`. Manifest `scenes` maps each combined format to its relative filename. Asset `name` matches the scene object. Asset `obj` and `glb` paths appear only for separate files. Optional LODs are separate files. Blender and Unity exports use individual GLBs for these variants. Only LOD0 appears in each scene. The legacy `all` mode covers GLB and OBJ only, so no additional software is required.

### Blender and Unity

- **Blender** · Install Blender 4.x for Windows with its glTF importer. LASer looks for `LASER_BLENDER`, then PATH, then versioned Blender Foundation folders under Program Files and local Programs. For a portable installation set the Windows user variable `LASER_BLENDER` to the full path of `blender.exe` and restart ComfyUI. The staged graph always exports with Windows Blender. Legacy workflows running entirely in WSL2 need Blender inside Ubuntu. The exporter runs Blender headlessly, imports a temporary GLB, packs textures and saves an editable metric Z-up file. Keep space for the temporary GLB and enough RAM for the entire scene. The intermediate GLB must fit below 4 GiB. Open the file with the same or a newer Blender version.
- **Unity** · No editor is needed during export. Copy `Unity/` as a new folder under `Assets/`, including all `.meta` files. Keep each run in a separate folder. Open `scene.unity`, select an object and press **F** in Scene view. Each GameObject references a mesh asset, Standard material and PNG. One unit is one metre. Local LAS (X, Y, Z) maps to Unity (X, Z, Y), with reversed triangle winding. This targets Unity 2022.3 Built-in Render Pipeline. For URP/HDRP, convert materials in the editor. The scene contains reconstructed objects only. Add your own camera and lighting for Play mode. Editor import still needs verification.

The exporter streams combined geometry and textures to temporary disk. Allow space for both staging and final files. A GLB must fit below 4 GiB. Choose `tiles-glb` for large scans. A single import can also exceed your editor's memory. The advanced workflow exposes tile previews, LODs, segmentation, orthophotos, registered cameras and vegetation placement metadata.

**Migration.** The original `CampusRebuild` class and first two output slots remain available. Existing API prompts without `output_mode` still use `tiles`. In older UI workflows, select `tiles` explicitly to preserve separate files and clear any placeholder orthophoto. To reproduce the previous CLI defaults add `--output-mode tiles --preview-tiles 1 --vegetation instances`.

## What the pipeline does

1. Streams LAS/LAZ in 500,000-point blocks; stores temporary spatial tiles on disk instead of reading the complete campus into RAM. Retains the shared local origin and source CRS in `manifest.json`.
2. Uses existing LAS classifications (ground, buildings, vegetation) or optionally runs local RandLA-Net for unlabeled points. Connected occupied XY cells approximate separate building/prop instances per tile. Unclassified points are still reconstructed rather than discarded.
3. Triangulates classified terrain. Native Windows uses Open3D Poisson on CPU for other surfaces. Select NVIDIA NKSR explicitly for neural reconstruction through the optional GPU worker. A failed NKSR run reports an error without changing the selected method.
4. Filters surface triangles too far from measured data, assigns tiles by triangle centroid and performs mesh decimation.
5. UV-unwraps each asset, projects a georeferenced RGB orthophoto onto upward/near-horizontal visible surfaces using its CRS and affine transform, optionally projects calibrated ground photographs, and falls back to original LAS RGB or neutral gray for uncovered surfaces. Exports the selected scene or individual objects, with optional separate LOD 1/2 assets.
6. Writes a manifest with per-asset class, tile, triangles, photo/orthophoto coverage, texture size and vegetation placement metadata. `instances` vegetation mode does not produce tree models: use those approximate placements with your own foliage assets or choose `mesh`.

**Important:** this is a starter implementation, not a fully validated production tool. Synthetic CPU runs cover LAS input, xatlas and scene exports. RTX 5080/NKSR, Open3D-ML inference and real campus imagery still need validation. Aerial ortho cannot show authentic vertical facade appearance. Buildings spanning tiles remain pieces, not automatically joined into one building. There is no automatic Point2Building/PolyFit architectural refinement in this release, no engine importer, no baked collision mesh, and no seam-welding guarantee. The photo projection is a practical approximation, not a multi-view texture-blending system. Use a representative crop first.

## Advanced ComfyUI workflow

Use [campus_rebuild.json](../workflows/campus_rebuild.json) or search for **CampusRebuild • LAS/LAZ → Meshes (Advanced)**. The files ending in `_api.json` are backend prompts. For native CPU operation skip the next section.

## Optional NVIDIA NKSR worker in WSL2

The Windows installer does not install NKSR. This experimental GPU path uses Ubuntu under WSL2 on Windows 11. The native installer and default workflows work independently of it.

NKSR's current source supports the PyTorch 2.7 / CUDA 12.8 toolchain; it includes CUDA extensions that must be compiled and matching dependencies installed. On RTX 50-series use a Blackwell-capable build, not older CUDA 11.8 or 12.1 builds. This setup targets CUDA 12.8 and SM 12.0.

1. Update the Windows NVIDIA driver. In an elevated PowerShell, if WSL2 is not installed:

   ```powershell
   wsl --install -d Ubuntu
   ```

   Restart if prompted, launch Ubuntu and create a Linux user. Check `wsl -l -v` in PowerShell and `nvidia-smi` inside Ubuntu. WSL uses the Windows GPU driver; do **not** install a Linux NVIDIA display driver inside WSL.
2. In Ubuntu install `git`, build tools, Miniforge/Conda, and the **CUDA Toolkit 12.8 for WSL Ubuntu**. Consult NVIDIA's official WSL instructions and CUDA toolkit download for the exact distro: https://docs.nvidia.com/cuda/wsl-user-guide/index.html and https://developer.nvidia.com/cuda-toolkit-archive. `nvcc --version` must report 12.8. Initialize Conda in your shell. Make sure `nvcc` is on PATH (often `/usr/local/cuda-12.8/bin`).
3. In Ubuntu `cd` to the installed node's Windows folder (example — replace with your actual path):

   ```bash
   cd '/mnt/c/ComfyUI/custom_nodes/LASer'
   bash setup_wsl.sh
   ```

   The script creates `$HOME/campus-env`, installs matching PyTorch and packages, clones NKSR into `$HOME/campus-nksr-src`, compiles it, and runs an import/CUDA probe. This may need many GB of download space and time; it does not change ComfyUI. If compilation fails, follow the upstream NKSR README and inspect the first compilation error. Do not mix torch-scatter wheels from different PyTorch/CUDA releases. Model weights may download on first reconstruction.
4. In the staged graph keep the native worker installed, select `NKSR (WSL2 + CUDA)` on **01**, set `wsl_distro` and leave `wsl_python` blank for the default Ubuntu worker. Only the worker check and reconstruction use WSL2. For a custom GPU worker, set `wsl_python` to its Linux executable.

In the compact node select `NKSR` and leave the worker blank for the default Ubuntu worker. In the advanced node select `WSL2`, `NKSR` and `cuda`. Choose the distro shown in `wsl -l -q`. For custom worker locations enter the Linux executable printed by setup, e.g. `/home/alex/campus-env/bin/python`. A Windows executable path in the compact node requests native execution. Native NKSR compilation on Windows is unverified.

## First test on your scan

Start with a **representative 30 × 30 m crop containing one building**, exported to LAS/LAZ (e.g. CloudCompare). Use the same CRS and metres as the original data. Full scans of 1–10 GB are processed in tiles, but even preview mode first reads/indexes the full input unless you provide a crop. Keep substantial free disk space for temporary tiles, model downloads, and exported textures. The raw spool is removed when tiling finishes or handles an error. The staged graph retains sampled tiles in its cache.

For a controlled first-tile preview, use the advanced ComfyUI workflow with these settings:

| Field | Starting value |
|---|---|
| `scan_path` | `C:/campus/test_crop.laz` (your real file or a directory of LAS/LAZ files) |
| `orthophoto_geotiff` | Leave blank for scan-only input. Optionally select a georeferenced RGB TIFF. |
| `lidar_crs_override` | Leave blank if LAS header has the real CRS. Otherwise enter its known CRS, e.g. `EPSG:xxxx`. Do not guess. |
| `worker_mode` / `worker_python` | `native` / blank |
| `method` / `device` | `Poisson` / `cpu` |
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

Queue Prompt. Progress appears in the ComfyUI terminal/backend log. Each run creates a new unique output directory under `ComfyUI/output/campus_rebuild` (or your chosen absolute folder), so completed work is not overwritten. Check `manifest.json` status and coverage. If a run fails, check the log and manifest. Combined scenes are finalized only after processing all selected tiles. Completed individual files can remain after a failure. If the WSL process is still running after cancelling in the UI, stop the worker from the Ubuntu terminal.

If the original scan contains both aerial and mobile data, first ensure their registration is consistent in CloudCompare; the pipeline assumes input XYZ coordinates are already aligned. All LAS files must use a consistent projected coordinate system in metres. Only enter CRS override when you know it is the real coordinate system; the worker does not reproject or repair mismatched scans automatically.

### Orthophoto limitations

The GeoTIFF must contain CRS and an affine geotransform. The worker converts LAS metric XY coordinates into the raster CRS, samples the image in bounded windows, and avoids steep surfaces using mesh normals and a local upper-envelope approximation. Verify known landmarks are correctly aligned; GPS/georeferencing differences and orthorectification can cause offsets. Doorways, windows, vertical walls, shaded areas and some courtyards will need further texturing. If no LAS RGB is available, the untextured areas are deliberately gray rather than fabricated. An orthophoto can have lighting and baked shadows, so the generated base color is not a physically de-lit PBR albedo.

## Optional AI segmentation in WSL2

Try the original LAS classification first. If LAS contains only class 0/1, the initial mesh will be separated geographically, not semantically. For model-based segmentation, run the **optional** isolated CPU setup in Ubuntu:

```bash
bash setup_seg_wsl.sh
```

Use the official Open3D-ML [model zoo](https://github.com/isl-org/Open3D-ML/blob/main/model_zoo.md). Download the corresponding RandLA-Net **PyTorch** checkpoint and `randlanet_semantickitti.yml` configuration for geometry-only mobile outdoor scans (config: https://github.com/isl-org/Open3D-ML/blob/main/ml3d/configs/randlanet_semantickitti.yml). Alternatively, the Semantic3D configuration and checkpoint require actual LiDAR RGB on every sampled point. Do not mix models/configurations. These are learned outdoor classes, not guaranteed campus object IDs; aerial imagery differs from training data and will need review.

In the ComfyUI node set `segmentation=RandLA-Net`, `segmentation_python=/home/YOUR_LINUX_USER/campus-seg-env/bin/python`, and the two config/checkpoint paths. The optional model runs in a separate CPU process to avoid conflicting Open3D/torch extension ABIs and GPU memory usage. It respects already classified LAS points. Expect CPU inference to be slower. This segmentation path is experimental; if dependency problems occur, keep LAS classification mode and classify the scan externally first. Connected components will not perfectly separate adjacent buildings or trees.

## Optional registered ground-level photo texture

You only need this if you want authentic wall textures beyond the aerial ortho/LAS RGB. If you have overlapping original photos, use local COLMAP to reconstruct their camera poses and undistort the images. Its reconstruction is in an arbitrary coordinate frame. Export the resulting undistorted model as text (`cameras.txt`, `images.txt`) and measure at least 3 non-collinear corresponding 3D landmarks in COLMAP and the original LAS system (4–8 distributed across the campus is better). Save a JSON file such as:

```json
{"colmap":[[0,0,0],[1,0,0],[0,1,0]],"lidar":[[400000,5000000,200],[400010,5000000,200],[400000,5000010,200]]}
```

These are dummy coordinates, not your actual campus. Convert to a calibrated manifest:

```powershell
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
& $python register_colmap.py --model C:\campus\undistorted\sparse_txt --images C:\campus\undistorted\images --pairs C:\campus\control_points.json --output C:\campus\cameras.json
```

Check printed control-point residuals. Use only accurate registration; a poor fit will visibly misplace textures. Set `registered_photo_manifest` to the output JSON. Both ortho and registered photographs can be enabled; registered views override covered texels. This code handles undistorted pinhole cameras, nearest-visible view selection and a coarse depth test; it does not support arbitrary distorted raw camera models or automatic LiDAR-photo alignment. See https://colmap.github.io/format.html and https://colmap.github.io/cli.html.

## Import into the engine

- OBJ/MTL/PNG: Z-up, metres; keep each matching set together. Can be imported into Blender and exported as FBX if the engine workflow prefers FBX. GLB: Y-up, metres, embedded base color, one material per asset.
- Mesh vertices use one common **campus-local origin** rather than massive map coordinates; each asset is already at its proper position relative to the others. Open the combined scene once, or import all individual LOD0 assets with the same origin/transform. Loading both duplicates geometry. Engine-specific axis and metre-to-centimetre conversion may be needed. `manifest.json` supplies the offset back to georeferenced coordinates; do not casually add that offset to a floating-point game scene.
- Do not import `_LOD1` or `_LOD2` meshes as extra visible objects: link them as LODs in Unity/Unreal or use the engine's automated LODs. For high-resolution Unreal, test Nanite, World Partition and HLOD.
- Use vegetation placement metadata to place foliage instances. Use engine-made simple collision meshes rather than complex per-triangle collision everywhere. If buildings are sliced between tiles, merge or group them where individual object editing matters.

## Test and tune in PowerShell

Run from the LASer folder after installation. The synthetic scan contains terrain, walls, a roof and RGB colors. No external images are needed.

```powershell
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
& $python make_demo_las.py "$env:TEMP\campus_demo.las"
.\run_windows.cmd "$env:TEMP\campus_demo.las" scene-unity
& $python -m unittest discover -s tests -v
```

For unattended launches set `$env:LASER_NO_PAUSE = '1'`. Use the worker directly for advanced switches. Native Windows defaults to Poisson on CPU. Omit `--orthophoto` for scan-only input. Pass `--output` with an empty folder to choose the destination.

```powershell
& $python worker.py --scan "C:\Scans\West Campus.laz" --orthophoto "C:\Scans\aerial.tif" --preview-tiles 1 --output-mode scene-glb
```

## Upstream references / model licenses

- NKSR: https://github.com/nv-tlabs/NKSR (model weights have their own CC-BY-SA 4.0 licensing; review upstream terms before redistributing assets).
- Open3D-ML: https://github.com/isl-org/Open3D-ML (check the chosen pretrained weights/dataset terms).
- ComfyUI node API: https://docs.comfy.org/custom-nodes/backend/server_overview
- This package does not bundle any pretrained model weights, licensed imagery, or university data. Local model downloads and upstream installers use network access when you run them.
