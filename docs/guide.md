# LASer for Windows 11 x64

## Native setup

1. Install [CPython 3.15.3 x64](https://www.python.org/downloads/release/python-3153/) for Windows. With the [Python Install Manager](https://www.python.org/downloads/windows/) use `py install 3.15.3`. Confirm `py -3.15 -V` reports `Python 3.15.3`. Setup also checks `python` on PATH if the launcher selects another version. Choose the standard build. Free-threaded builds are unsupported.
2. Extract the repository into a writable folder such as `C:\LASer`, or into `ComfyUI\custom_nodes\LASer` for ComfyUI. Keep the path short to leave room for generated names. Make sure `setup_windows.cmd` and `__init__.py` are directly inside the LASer folder.
3. Double-click `setup_windows.cmd`. It creates a private environment at `%LOCALAPPDATA%\LASer\worker-3.15.3`, downloads binary dependencies, runs `pip check` and checks imports. Wait for **Ready**. Rerun after dependency updates. For missing Open3D DLLs, check the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
4. Drag one metric LAS, LAZ or ROS1 .bag scan onto `run_windows.cmd` for a GLB. To choose another format, open PowerShell in the LASer folder and run the command below. Results appear under `output\run_<id>\` in that folder. Each run has its own manifest and directory.

```powershell
.\run_windows.cmd "C:\Scans\West Campus.las" scene-blend
```

## City AI

Use [laser_city.json](../workflows/laser_city.json) for **aerial LAS or LAZ**. The matching [API prompt](../workflows/laser_city_api.json) runs the same stages. Update all files, restart ComfyUI and load this graph explicitly. Existing prompts and drag and drop retain the earlier reconstruction path. The local classifiers and surface networks use NumPy and SciPy in the native worker. There are no additional weights, accounts, WSL or training downloads.

Start with a small crop covering the whole building, adjoining street and ground on all sides. Use metre units with Z up. In **00**, set `scan_path` and keep `preview_tiles=0`. Use 1024 px for a quick texture check. With no imagery, models use LAS RGB where available and neutral gray elsewhere. Orthophotos provide color on suitable surfaces. They cannot reveal window depths on vertical walls.

| Stage | What to check |
|---|---|
| **01 Read** | Check dimensions, worker version, Blender detection and any [orthophoto alignment](#ecw-and-geotiff-folders). |
| **02 Classify** | A small multilayer perceptron (MLP) evaluates height, orientation, linearity and scatter at two neighborhood sizes. Roof and canopy evidence can override supplied classes. The point preview shows the first tile. The report counts samples including overlap. |
| **03 Separate** | Join instances across tiles, split canopy peaks and roof islands, then score each complete group with a second MLP. Check the object map before spending time on reconstruction. Unknown groups, small scraps and low scores are excluded. |
| **04 Fit** | Each solid gets its own radial basis function (RBF) networks. They learn elevations, depth, crown radius or cross sections from that instance. Wall depth also uses a local MLP. Ground and road segments share a height field per tile to meet at the same vertices. |
| **05 Verify** | Compare the accepted map against **03**. Each solid must have one edge-connected surface, consistent winding, manifold edges and vertices, positive volume, nearby scan returns and an intersection with accepted terrain. Loose vertices, degenerate triangles, open shells and detached parts fail. Roads and terrain are connected upward-facing sheets. |
| **06 Bake** | Only verified meshes reach this stage. Auto uses CUDA for supported atlas and color operations when available. Model training and reconstruction run on CPU. Check the report for the device actually used. |
| **07 Assemble** | Open the path in the report. Blender groups individual objects by class and stores the class, score, support and contact surface on solids. The original origin and axes are in `manifest.json`. The top-down `classes.png` shows model locations with positive Y up. |

Run the text output of an individual stage to stop there. Raise that node's `revision` to repeat it. Adjusting `min_scan_support` reuses the fitted candidates. Texture and export settings have separate checkpoints. The graph retains checkpoints under ComfyUI's temporary folder while in use. Allow disk space for tiled points, separated instances, candidate geometry, approved meshes and texture atlases.

### Class decisions and limits

The two classifiers train locally on seeded synthetic examples of outdoor geometry. They have no site-specific training. Scores measure model preference and can be confidently wrong. Solid classes are **building, tree, shrub, vehicle, street lamp, pole, sign and fence**. The surface layer includes **ground and road**. Road separation uses LAS class 11 or a long, neutral strip supported by scan RGB. Ambiguous pavement remains ground. Unrecognized classes have no generic mesh fallback.

- **Missing model** · Check `rejected` and `warnings` in the manifest. `confidence` starts at 0.70 and `min_samples` at 55. Components below 30 points are counted in warnings. `min_scan_support` defaults to 0.65 of the cleaned returns near fitted vertices. This checks how well the mesh follows the scan. Hidden backs, floors, stems and unobserved walls can still be inferred. No accepted terrain means no solid can pass.
- **Merged or cut objects** · Start at `object_spacing_m=0.48`. Reduce it for nearby objects or increase it to bridge gaps. Small previews can cut supports or roofs off at tile edges. A larger crop can help. Touching row houses and trees can still merge. Terrain seams, overlaps and self-intersections may need inspection.
- **Building detail** · Start at `voxel_m=0.075` and 180,000 triangles per model. For dense side scans try 0.05 and 300,000 on one building first. The budget caps geometry, including the floor. Check `facade_samples`, `facade_coverage`, `surface_spacing_m` and `triangles` in the manifest. A LAS contains points with no original polygon count. More triangles cannot recover surfaces the scanner missed. This workflow adds no illustrative windows.
- **Model choice** · The RBF networks learn coarse shape and finer residuals from metric measurements. Image diffusion can invent features. CityGaussian typically uses multiple calibrated views and produces a splat representation. Neither is used in this scan-to-mesh workflow.

### Check whether a facade was measured

Select a house in Blender and expand **Object Properties → Custom Properties**. **LASer wall scan support (%)** estimates the fraction of wall area with nearby measured returns. **LASer scan support (%)** measures the fraction of the object's returns near fitted vertices. A roof-only flight can score highly on the second measure while providing no evidence of windows. The manifest stores the two fractions as `facade_coverage` and `scan_support` on a 0–1 scale.

For example, the synthetic street's house had 98% wall support. The average across 43 accepted buildings on an aerial [AHN3 crop](https://github.com/tudelft3d/3dfier/tree/master/example_data/ahn3) was about 0.5%. Check this value before increasing the triangle budget. When side returns are scarce, oblique or street-level LiDAR registered in the same metric frame can add geometry. [Registered photos](#optional-registered-ground-level-photo-texture) can add facade color.

### Try a synthetic street

Run in PowerShell from the repository folder. The sample includes a facade labeled as vegetation, two rows of recessed windows, street furniture, two trees and a detached airborne cluster. Expect nine closed objects, one road and two terrain pieces. Add `--unlabeled` to the generator with a different filename to test a scan without class hints.

```powershell
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
& $python .\make_city_demo.py "$env:TEMP\LASer-street.las"
.\run_windows.cmd --city "$env:TEMP\LASer-street.las" scene-blend
```

For a real scan use `.\run_windows.cmd --city "C:\Scans\site.las" scene-blend "C:\Scans\Ortho"`. Omit the final path without images. Use [the original workflow](../workflows/laser_scene.json) for mobile scans, optional illustrative windows, Poisson or NKSR.

## Car scans

Rerun **setup_windows.cmd** after updating, restart ComfyUI and load the [street graph](../workflows/laser_scene.json). The private worker reads indexed **ROS1 bag v2.0** files directly on Windows, including BZ2 and LZ4 compression. No ROS installation or imagery is required.

1. In **00**, select a single `.bag` in `scan_path`. Leave `orthophotos`, `registered_photo_manifest`, `lidar_crs_override` and `bag_target_frame` blank. Start with `bag_frame_limit=30`, `preview_tiles=0` and 1024 px textures. The frame limit bounds the drive before tiling. Use `0` to read all messages on the selected topic.
2. Run the **Scan, frames & optional imagery** report branch. **02** selects a unique `sensor_msgs/PointCloud2` topic with metric XYZ, or an Ouster packet stream when there are no clouds. If there are several, set `bag_topic` to a listed name. To prefer Ouster over an existing cloud, enter the LiDAR packet topic explicitly. Other raw formats need conversion to PointCloud2. ROS2 SQLite and MCAP recordings need conversion.
3. Check the source and output frames, motion and point count. For reconstruction use Z up, include the road, and inspect a short section for doubled curbs or smeared windows. Check **03** for building labels. Teal marks terrain, orange marks buildings, and green marks vegetation. A bag automatically enables street detection under the default segmentation. Choose `Street LiDAR` explicitly for a mobile LAS/LAZ.
4. Keep `Scan-guided walls`, `clean_objects` and `refine_facades` on. Run through **04** to check street meshes and neural refinement. Compare with the switch off to reuse the registered scan and tile checkpoints. For denser scans try `voxel_m=0.08`, an 80,000 triangle budget and 4096 px textures before processing the full route.

### Raw Ouster bags

Run **setup_windows.cmd** to install the separate Python 3.13 Ouster SDK helper. In **00**, select the recorded sensor JSON in `bag_metadata`. Leave `bag_topic` blank for a single LiDAR stream. LASer distinguishes IMU packets from LiDAR even when both use `ouster_ros/PacketMsg`. If metadata is blank, the reader checks an embedded metadata string, then a matching bag stem with `.json` or `_metadata.json`, then `lidar.json` and `metadata.json` beside the bag. Always use the calibration from the recording. Some legacy packets lack sensor IDs and can have the correct length with the wrong calibration.

Keep **Auto (TF / odometry)** selected. For raw packets this runs local Ouster SLAM, applies estimated motion per column and uses first-return reflectivity as grayscale. No TF, GPS, standalone IMU topic or orthophoto is needed. The legacy profile relies on estimated motion during each sweep. The output is local and can drift. The ICP option estimates one pose per sweep. Leave the target frame empty and avoid Already registered for raw packets.

The frame limit counts usable revolutions. Sweeps with under a quarter of the columns or fewer than 100 returns are skipped. Check **02** for model, dimensions, calibration source and alignment. The manifest includes an estimated available revolution count based on packet count. For SLAM, `bag_poses.jsonl` records the first and last valid column transforms as references. The exported scene already includes the per-column corrections.

```powershell
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
& $python .\project_cli.py "C:\Scans\drive.bag" scene-blend --bag-metadata "C:\Scans\lidar.json" --bag-frame-limit 30
```

### Bag shading

Load the current workflow after restarting ComfyUI. Stage **05** uses `bag_shading` only for intensity or reflectivity scans. Switching modes in **00** reuses the scan, labels and meshes. The CLI accepts the same names, for example `--bag-shading "Raw intensity"`.

| Mode | Result |
|---|---|
| **Filtered intensity** (default) | A grayscale bake. Nearby 3D returns suppress speckles. The same 10th, 50th and 90th percentiles apply across the selected tiles so a bright reflector cannot set the exposure for the street. |
| **Neutral** | Disable intensity to inspect geometry. Areas without imagery appear gray. |
| **Raw intensity** | Previous behavior. Nearest return scaled by the maximum over the selected frames. Useful for comparing the filter. |

Ouster reflectivity measures returned laser light. True facade color requires RGB points or aligned camera images. Photo projection still takes priority. If duplicate edges remain in Neutral, check motion alignment on a short segment and confirm the sensor JSON matches the recording. Increasing texture resolution cannot correct trajectory errors.

### PointCloud2 motion

| Setting | When to use it |
|---|---|
| `Auto (TF / odometry)` | Use timestamped TF or `nav_msgs/Odometry` and the sensor mount from `/tf_static` or TF. Clouds already in map, world, odom or global coordinates stay fixed. For another known fixed frame set `bag_target_frame`. |
| `Already registered` | Select only if **every** cloud is already expressed in one stationary frame. This applies no motion correction. |
| `Estimate motion (ICP)` | Opt into local point-to-plane registration when there are no poses. This needs successive overlapping views of static geometry in several directions. The first scan defines the local axes. Check for drift, particularly on long straight roads. |

Auto uses the header time or the recording time when the stamp is zero. It composes child-to-parent transforms and interpolates translations and rotations between samples at most one second apart. Missing mounting or synchronized poses can stop the run. Use `bag_frame_limit=1` for a single-cloud check. There is one transform per cloud. Fast turns, moving objects, rolling scans and accumulated ICP drift can distort results. Per-point motion correction, global loop closure and GPS georeferencing are outside this reader.

**Color and scale** · Packed RGB/RGBA or separate color channels supply scan colors. Intensity and reflectivity use [bag shading](#bag-shading). Geometry alone uses neutral gray. A ROS map frame does not establish a geographic CRS. Only use orthophotos if the coordinates already match a known projected system and you supply that CRS.

**Output and disk** · Stage 02 caches aligned points on disk (about 37 bytes per point before tiling). The final `manifest.json` records the topic, frame chain, color source and local origin. For PointCloud2, `bag_poses.jsonl` contains a timestamp and 4×4 source-to-target transform for each usable cloud. Subtract `origin_lidar_xyz` after applying this transform to get metric scene coordinates. The full cache can be much larger than the compressed bag.

**Try a synthetic drive in PowerShell** from the LASer directory. The generator writes a new file and refuses to replace an existing one.

```powershell
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
$bag = "$env:TEMP\LASer-drive.bag"
& $python .\make_demo_bag.py $bag
.\run_windows.cmd $bag scene-blend
& $python .\project_cli.py $bag scene-glb --bag-topic /lidar/points --bag-frame-limit 2
```

The demo has three messages, a moving base and an elevated scanner. Expect one road surface and a street facade with recessed windows, a projecting bay and a doorway. The CLI also accepts `--bag-target-frame` and `--bag-alignment` with the exact values above.

## ECW and GeoTIFF folders

Use an image folder separate from the output directory. LASer scans it recursively for `.ecw`, `.tif` and `.tiff`. Keep each ECW set together with one common base name, for example `area-01.ecw`, `area-01.eww` and `area-01.prj`. A single image path also works. Use one survey vintage per folder. Overlapping images in the same CRS have filename order priority and masked pixels allow the next image to fill gaps.

**Windows ECW reader.** ECW compression requires a compatible decoder. If GDAL with ECW read support is already installed, LASer can use its `gdalinfo.exe` and `gdal_translate.exe`. Otherwise, after running `setup_windows.cmd`, review the [ECW terms](https://github.com/talos-gis/gdal-ecw/blob/main/LICENSE.txt) and [SDK license](https://github.com/talos-gis/gdal-ecw/blob/main/ECW5License.rtf). If your use is permitted, run `setup_ecw.cmd`. This optional installer downloads hash-pinned [GDAL tools](https://github.com/cgohlke/geospatial-wheels/releases/tag/v2025.10.25) and the [gdal-ecw plugin](https://pypi.org/project/gdal-ecw/3.11.3/) into `%LOCALAPPDATA%\LASer\ecw-3.11.4`. It checks that GDAL advertises the ECW driver. The main Python worker does not import these binaries. No ECW SDK is included in this repository.

For a custom installation, set the Windows user variable `LASER_GDAL_BIN` to the **folder** containing both GDAL executables and restart ComfyUI. This overrides automatic external discovery. Otherwise LASer tries its private tools, PATH and common QGIS and OSGeo4W locations. In PowerShell, check actual decoding with your own paths.

```powershell
$bin = "$env:LOCALAPPDATA\LASer\ecw-3.11.4\osgeo"
$env:GDAL_DRIVER_PATH = "$bin\gdalplugins"
$env:GDAL_DATA = "$bin\data\gdal"
$env:PROJ_DATA = "$bin\data\proj"
& "$bin\gdalinfo.exe" "C:\Scans\Ortho\area-01.ecw"
```

If you cannot use the ECW decoder, use a GIS application that can read your survey to export georeferenced RGB GeoTIFFs. Point LASer at a separate folder containing only these TIFFs. The built-in reader handles those directly.

**Registration.** The EWW world file has six values in A, D, B, E, C, F order. LASer accounts for rotation and the half-pixel offset from pixel center to corner. ECW sidecars take precedence over embedded metadata. A PRJ describes the **image** CRS. The **LAS** must have a known projected CRS in metres. Leave `lidar_crs_override` blank if the LAS header is correct. Otherwise enter its verified CRS from the survey documentation. Avoid guessing an EPSG code from the city, filename or orthophoto. Inspect aligned road corners, roof ridges and surveyed landmarks on a small crop before processing a full site.

For standalone conversion the third launcher argument is the orthophoto path. The optional fourth argument is the known LAS CRS. With a correctly tagged LAS, use the following command.

```powershell
.\run_windows.cmd "C:\Scans\West Campus.las" scene-blend "C:\Scans\Ortho"
```

## Run and debug the ComfyUI workflow

The following six stages apply to the original graph. For aerial reconstruction see [City AI](#city-ai).

Update the entire LASer folder, run `setup_windows.cmd` and restart ComfyUI. Load a fresh [laser_scene.json](../workflows/laser_scene.json). Existing saved graphs keep their original nodes and settings. If any nodes are missing, check that `project_nodes.py` and `workflow_nodes.py` sit next to `__init__.py` and inspect the startup log. Reports use the built-in **Preview as Text**. The API graph was tested on ComfyUI 0.49.0.

**00 · Project inputs** holds all paths and processing parameters. Paste paths from Explorer's **Copy as path**. Use `scan_path` for one ROS1 bag, LAS/LAZ file or a folder of registered LAS/LAZ scans. Set `orthophotos` to the image folder or leave blank for scan-only input. Use `preview_tiles=1` for a test and `0` for final reconstruction. Keep `worker_python` blank for the Windows installation. The only per-stage control is `revision`, used to force a rerun.

| Stage | What to check in its report |
|---|---|
| 01 · Check workers | Worker and helper Python versions, Blender location, available CPU threads and atlas device. |
| 02 · Inspect scan and imagery | Point count, extent, scan CRS and color. The decoder and image overlap check runs before meshing. |
| 03 · Tile and classify | Inspect the top-down preview. Teal marks ground, orange buildings, green vegetation, purple props and gray unclassified points. Counts include overlap. |
| 04 · Reconstruct objects | Check roof wing joins and gap area, wall scan support, NKSR use, empty tiles, vegetation placements and LODs. |
| 05 · Bake textures | Check the first UV texture, device, images sampled and average coverage. Neutral areas lack color evidence. |
| 06 · Export scene | Open the reported file. Inspect `manifest.json` for object names, source tiles, transforms, inferred geometry and coverage. |

**Stop at a stage.** Right-click its report panel and choose **Run Branch** or select the panel and use **Queue Selected Output Nodes**. For example, run **Workers & GPU** before entering a scan, then run **Class counts** to inspect the first tile before meshing. The normal Run button processes the full graph. The matching [API prompt](../workflows/laser_scene_api.json) uses node ID 13 for project inputs and report IDs 7 through 12 in stage order. To stop after tiling, include `"partial_execution_targets": ["9"]` alongside `"prompt"` in the request to `/prompt`.

**Retry a failure.** Check the highlighted node and its error. Worker logs go to `ComfyUI\temp\laser\` by default. The report or error gives the exact log path. Correct the setting and queue again. ComfyUI can reuse earlier cached results. Change only `output_mode` to re-export the same scene. Increase a node's `revision` to force a fresh run from there, for example after replacing a camera image without changing its manifest. Each export writes a new `ComfyUI\output\campus_rebuild\run_<id>\` by default.

**Temporary storage.** Stage 03 reads the whole input, even for one preview tile. Choose a small crop first. Allow free space for temporary samples, UV meshes and textures in ComfyUI's temp folder. Cache eviction or a restart can remove these files and require recomputation. Save any logs you need before restarting. The Windows launcher keeps the same stages in a temporary directory for one run. The older [compact graph](../workflows/laser_compact.json) uses less intermediate disk space and retains its original tile-based meshing.

### If the Ubuntu check fails

An older **LASerScene** prompt with `NKSR` and an empty worker path asks WSL2 for the Ubuntu home directory. If `wsl.exe -d Ubuntu --exec printenv HOME` fails, the scan and Blender have not yet been opened. For Windows CPU operation, select `Poisson` and clear `worker_python`. The advanced node also needs `worker_mode=native` and `device=cpu`. The new graph uses native Windows by default.

For neural reconstruction, follow the [optional NKSR setup](#optional-nvidia-nksr-worker-in-wsl2). In PowerShell, check `wsl -l -v` and run `wsl -d Ubuntu --exec printenv HOME` with the exact installed distribution name. It should print a Linux home directory. Enter that distribution in **00**, select `NKSR (WSL2 + CUDA)` and run **Workers & GPU** to check the worker and CUDA before processing the scan. The graph stops on a failed check and preserves the selected method.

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

- **Blender** · Install Blender 4.x or 5.x for Windows. LASer checks `LASER_BLENDER`, then PATH, then versioned Blender Foundation folders under Program Files and local Programs. For a portable installation set the Windows user variable `LASER_BLENDER` to the full path of `blender.exe` and restart ComfyUI. The staged graph uses Windows Blender. Legacy workflows running entirely in WSL2 need Blender inside Ubuntu. Blender builds meshes directly in the background, shares identical images and saves an editable metric Z-up file with packed textures. Allow enough system RAM for the scene. Open it with the same Blender version or newer.
- **Unity** · No editor is needed during export. Copy `Unity/` as a new folder under `Assets/`, including all `.meta` files. Keep each run in a separate folder. Open `scene.unity`, select an object and press **F** in Scene view. Each GameObject references a mesh asset, Standard material and PNG. One unit is one metre. Local LAS (X, Y, Z) maps to Unity (X, Z, Y), with reversed triangle winding. This targets Unity 2022.3 Built-in Render Pipeline. For URP/HDRP, convert materials in the editor. The scene contains reconstructed objects only. Add your own camera and lighting for Play mode. Editor import still needs verification.

The exporter streams combined geometry and textures to temporary disk. Allow space for both staging and final files. A GLB must fit below 4 GiB. Choose `tiles-glb` for large scans. A single import can also exceed your editor's memory. The advanced workflow exposes tile previews, LODs, segmentation, orthophotos, registered cameras and vegetation placement metadata.

**Migration.** The original `CampusRebuild` class and first two output slots remain available. Existing API prompts without `output_mode` still use `tiles`. In older UI workflows, select `tiles` explicitly to preserve separate files and clear any placeholder orthophoto. To reproduce the previous CLI defaults add `--output-mode tiles --preview-tiles 1 --vegetation instances`.

### Blender memory and recovery

Older LASer files can request every visible texture when the viewport first draws. A large scene can fill VRAM before you see any geometry. New exports and recovered copies open framed in **Solid → Color → Attribute**. The preview samples the imagery at each vertex and can look softer than the packed textures.

**If an existing scene crashes or opens blank**

1. Close the stalled Blender session. Extract the entire updated LASer folder. Use the existing LASer worker or run `setup_windows.cmd` if it is missing.
2. Drag the original LASer `.blend` onto `recover_blend.cmd`. Blender runs in the background. You do not need the scan or photos. The tool preserves the original and writes a new `_safe.blend` beside it, adding a number if needed.
3. Open that copy with **Load UI** enabled to use the saved viewport settings. To inspect a roof, select the building, press **Numpad /** for Local View, then set **Color → Texture** in the Solid shading dropdown. Switch back to **Attribute** before leaving Local View or saving.

The default **3072 MiB** budget covers estimated RGBA8 texture storage including mipmaps. Geometry, rendering, drivers and other applications use additional VRAM. If memory is still tight, run this from PowerShell in the LASer folder on the original file to make a smaller copy.

```powershell
.\recover_blend.cmd "C:\Scans\scene.blend" 1024
```

For new exports, set `blender_texture_budget_mib` in **00 · Project inputs**. When a mixed scene exceeds the budget, LASer allows building maps twice the edge length of terrain, trees and props. Maps shared with buildings also get priority. Recovery of older files uses one common limit. Setting the budget to `0` keeps the full baked size. Switching to textured shading can then exhaust VRAM again. Changing this setting reuses cached bakes and affects only the Blender output. Stage 06 reports the estimated change. See `blend_textures` in `manifest.json` and compare each asset's `texture_size` with `blender_texture_size`.

## Drone reconstruction and tuning

- **Classification.** LASer reads LAS/LAZ in 500,000-point blocks and stores sampled tiles on disk. `LAS + drone inference` respects known classes and estimates unlabeled terrain, roofs, trees and props from relative height and local planarity. These are geometric estimates. Use `LAS classification` to disable these estimates. The advanced workflow also supports optional RandLA-Net segmentation.
- **Objects.** Each tile owns its core samples. Connected XY cells join across tile edges and distinct canopy peaks can split touching trees. Terrain remains tiled. Reduce `object_spacing_m` below 0.6 to separate nearby houses or increase it to join sparse samples. Detached groups with fewer than 30 points are reported and skipped. Connected row houses and overlapping trees can still merge. A preview cuts objects at its outer edge.
- **Other surfaces.** Ground uses XY triangulation. Poisson or explicitly selected NKSR reconstructs other surfaces. Small detached triangles are filtered on whole objects. Terrain seams remain approximate. Keep vegetation on `mesh` for trees in Blender. `instances` writes placement metadata only.
- **Blender.** Whole buildings, trees and props use bottom-center pivots. Separate collections organize buildings, trees, props, terrain and other objects. World placement stays relative to the common LAS origin.
- **Texture quality.** The image reader transforms XY between CRSs and samples bounded windows using bilinear interpolation. Steep walls and hidden surfaces are excluded from aerial projection. Registered photos can supply facade colors. Inferred walls use nearby facade RGB when available. Without evidence they remain neutral gray. Inspect `orthophotos`, `orthophoto_coverage`, `photo_coverage` and `neutral_coverage` in the manifest. Photo and orthophoto coverage can overlap. Registration, shadows and survey date differences matter.

### Building walls

**Object cleanup** · `clean_objects` defaults to on. During reconstruction stage 04 splits disconnected samples in 3D within each classified object, tests small elevated props and vegetation against nearby measured ground, and filters small disconnected surface fragments. On guided roofs it fits overlapping local planes while rejecting steep jumps. Inspect `removed_objects` and `removed_samples`. Elevated signs and compact hanging objects can look like noise. Turn cleanup off and compare the same tiles when these matter.

**Window details** · Guided reconstruction uses nearby groups of consistent side returns to resolve shallow measured recesses. Orthophotos mainly cover roofs. For an illustrative city model enable `infer_windows` on the project node or add `--infer-windows` to `project_cli.py`. The option is off by default. It adds recessed panes and projecting sills to sufficiently long, unobserved wall sections of roof-based buildings. The procedural layout uses estimated floor spacing. It does not reconstruct the actual historic facade. Pane colors fill only uncolored areas. Inspect the packed textures, the Blender property **LASer illustrative windows**, and `inferred_windows`, `window_layout` and `inferred_window_coverage` in the manifest. Each layout row contains local pane center XYZ, outward normal XY, half width and half height in metres.

[Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2) generates objects from images. Its official installation targets Linux and at least 24 GB of GPU memory. LASer retains measured placement and geometry and does not run TRELLIS.2 or generate a new building from the roof photo.

If a wing is missing, a facade has vertical ribs or a row of balconies selects as `tree_…` in Blender, rerun the original LAS/LAZ through the updated workflow. The Blender recovery tool only changes display and memory settings. It cannot retrieve points from the original scan.

1. Update the whole LASer folder, restart ComfyUI and load a fresh [laser_scene.json](../workflows/laser_scene.json). Saved graphs keep their previous settings. Set **00 → building_mode** to **Scan-guided walls**.
2. Start with **LAS + drone inference**. It looks for thin rows of returns repeated at several heights close to a broad roof and links them to the building across tiles. Existing LAS class labels are protected.
3. If strips still appear as trees, choose **LAS + facade repair** in `segmentation`. This also checks supplied vegetation labels. Review trees next to walls since branches can resemble ledges. **03** reports changed labels once per owning tile. The input file stays intact.
4. Use a crop containing the whole building and nearby ground, with `preview_tiles=0`. Run through **04 · Reconstruct objects** to check wall support before baking or exporting. If the scan has dense side returns and details disappear during simplification, try `voxel_m=0.08` and `triangle_budget=80000` on that crop.

| Building mode | How the wall is built |
|---|---|
| `Scan-guided walls` · default | Fits the outer surface at multiple heights along each side. Returns up to about 1.65 m from the outline can show projections, setbacks or recesses. Unobserved sections are inferred. |
| `Roof + inferred walls` | Keeps the older vertical extrusion under the roof perimeter. Useful for comparing the footprint. |
| `Measured surfaces` | Sends the building samples directly to Poisson or NKSR. Useful for dense side scans, deep balconies and overhangs. Sparse walls can have holes. |

**Detailed facades and complex roofs** · The guided mode keeps substantial roof sections and fits each boundary separately. It checks for paired breaks between roof wings across tiles and fills short gaps when the adjoining heights agree. Nearby ground inside a gap counts against filling it. Stage 04 reports wing joins and the projected area of inferred roof patches. Compare the outline with your orthophoto, especially around narrow passages. For a building with measured sides, LASer samples the eaves more closely near those returns and stabilizes repeated vertical edges between horizontal ledges.

Both roof modes use top returns, reject long bridges and can straighten nearly rectangular outlines. The base follows nearby terrain with an 8 cm skirt. If the footprint fails, LASer reports the switch to the selected surface mesher. Without reliable ground, the guided mode also uses that mesher when there are enough side returns. A roof-only scan can produce just a roof.

**Reading the result** · Select a building in Blender and open **Object Properties → Custom Properties**. `LASer reconstruction` gives the method. For roof-based meshes, `LASer wall scan support (%)` estimates the share of the wall area covered by consistent side returns before mesh simplification. A low value means most of the facade is inferred. It measures geometry support independently of color. The same information is in `manifest.json` as `reconstruction`, `facade_coverage` (0–1) and `facade_samples`. For the roof, check `roof_sections` and `roof_gap_fill_m2` per object. The scene total for joined wing groups is `joined_wings`. A fitted facade can still have `inferred_walls=true` because its base and gaps are estimated.

**Street elevations** · Stage **03** checks for lines of tall sample columns even when a car sees no roof. Stage **04** pools neighboring depths in wall coordinates and preserves supported steps such as recessed panes and projecting sills. When one front cannot represent the building, LASer can fit multiple panels with separate UVs on the same object. Nearby panel ends can move up to 45 cm to meet at an estimated corner. A lower rim can extend up to 50 cm to reach nearby measured ground. The report counts panels and estimated joins. The manifest includes `street_panels`, `inferred_corner_joins` for multi-panel fits, `aligned_edge_samples` and `inferred_base_triangles`. Coverage estimates the meshed fraction of each projected rectangle, weighted by width. Broad structures and poorly supported walls can still fall back to the roof or surface mesher. Unseen roofs, backs and large gaps in the road remain open.

**AI and photographs** · The default classifier and Poisson mesher use geometry. `refine_facades` enables a small local CPU neural network on sufficiently dense guided walls. It trains once per mesh process on simulated noisy planes and depth steps. It uses eight measured neighbors and limits each neural depth correction to 5 cm. The geometric steps to align edges and connect ground are separate. Check `facade_refinement`, `neural_wall_samples` and the Blender custom properties for actual use. Sparse walls can have no eligible neighborhoods. This depth filter uses no diffusion or external weights. The optional illustrative window layout is separate.

For neural surface reconstruction on the GPU, install the [optional NKSR worker](#optional-nvidia-nksr-worker-in-wsl2), select `NKSR (WSL2 + CUDA)` and choose `Measured surfaces`. This bypasses guided wall fitting. Stage 04 reports how many meshes and buildings actually used NKSR. The advanced graph also offers RandLA-Net segmentation.

The guided wall represents one visible depth at each location. It cannot resolve the space behind railings or invent windows that were never scanned. Overhead ECWs can color roofs. For wall color, use scan RGB or [registered photographs](#optional-registered-ground-level-photo-texture). [CityGaussianV2](https://github.com/Linketic/CityGaussian) supports mesh extraction from trained multi-view scenes. It would need overlapping views of the facade and camera poses, for example from [COLMAP](https://github.com/Linketic/CityGaussian/blob/main/doc/data_preparation.md). LASer does not run CityGaussian.

### Building textures

The main graph and Windows launcher default to a **4096 px** maximum per building. For a detailed crop, choose **8192** in **00 → texture_size**. With `adaptive_textures` enabled, a 24 m building gets a 4096 px map at the default setting and an 8192 px map at the higher setting. Smaller buildings can use less. Terrain, trees and props stay at or below 2048 px. Disabling adaptation applies the chosen resolution to every full-detail asset and can substantially increase time and memory use.

Stage 05 processes texture rows in bands and pads seams across the full image. Doubling the edge from 4096 to 8192 creates four times as many pixels. It helps when many surfaces share one image or registered photos have fine detail. A 10 cm orthophoto still covers 10 cm per source pixel. For facade color use scan RGB or calibrated photographs. The worker interpolates between photo pixels and checks visibility against nearby LiDAR samples.

Blender initially shows vertex colors. Select the building, press **Numpad /** and switch **Solid → Color → Texture** to inspect the packed map. Switch back to **Attribute** before returning to the whole scene. Check the [Blender budget](#blender-memory-and-recovery) if `blender_texture_size` is lower than `texture_size`.

### Ryzen and RTX settings

Leave `backend` on `Poisson (native CPU)` for the native Windows route. The separate `acceleration` selector controls UV rasterization and nearest scan color lookup. `Auto (CUDA / CPU)` uses NVIDIA Warp on CUDA device 0 with a CPU fallback. `CUDA required` stops on a missing or failed CUDA device. Check **05**, `atlas_device` and `cuda_color_texels` for actual use. Distant color queries can still run on the CPU. Uncolored scans have no scan color queries. Keep the NVIDIA driver current. GPU baking is independent of the optional NKSR neural mesher. CPU Poisson and spatial queries use up to 32 available logical threads.

For a 16 GB RTX 5080 with 32 GB RAM, start with 30 m tiles, 2 m overlap, 0.12 m voxels, a 400,000-point cap, 40,000 triangles per object and adaptive 4096 px building textures. Try 0.08 m voxels and a higher triangle budget on a dense crop before increasing the whole scan. Choose separate tile outputs when Blender or combined GLB staging exceeds available memory. Hardware-specific throughput and real survey accuracy still need local measurement.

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
4. In the staged graph keep the native worker installed, select `NKSR (WSL2 + CUDA)` in **00**, set `wsl_distro` and leave `wsl_python` blank for the default Ubuntu worker. Only the worker check and reconstruction use WSL2. For a custom GPU worker, set `wsl_python` to its Linux executable.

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

## Optional AI segmentation in WSL2

Try the main graph’s drone inference first. The legacy advanced graph uses tile-based grouping. For model-based segmentation, run the **optional** isolated CPU setup in Ubuntu:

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

Run from the LASer folder after installation. The synthetic scan contains terrain, walls, a roof and RGB colors. Look for a 65 cm projecting bay and a 45 cm recess on the side facing negative Y in Blender. No external images are needed.

```powershell
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
& $python make_demo_las.py "$env:TEMP\campus_demo.las"
.\run_windows.cmd "$env:TEMP\campus_demo.las" scene-blend
& $python -m unittest discover -s tests -v
```

For unattended launches set `$env:LASER_NO_PAUSE = '1'`. Use the legacy single-pass worker directly for advanced switches. It uses tile-based geometry and does not infer walls. Native Windows defaults to Poisson on CPU. Omit `--orthophoto` for scan-only input. Pass `--output` with an empty folder to choose the destination.

```powershell
& $python worker.py --scan "C:\Scans\West Campus.laz" --orthophoto "C:\Scans\aerial.tif" --preview-tiles 1 --output-mode scene-glb
```

## Upstream references / model licenses

- [Ouster SDK](https://github.com/ouster-lidar/ouster-sdk) handles raw packet calibration, frame assembly and local motion estimation.
- [Rosbags](https://gitlab.com/ternaris/rosbags) reads and writes ROS1 bags under Apache-2.0.
- [NVIDIA Warp](https://github.com/NVIDIA/warp) supplies native GPU rasterization and scan color lookup. See the [ECW reader section](#ecw-and-geotiff-folders) for separate decoder terms.

- NKSR: https://github.com/nv-tlabs/NKSR (model weights have their own CC-BY-SA 4.0 licensing; review upstream terms before redistributing assets).
- Open3D-ML: https://github.com/isl-org/Open3D-ML (check the chosen pretrained weights/dataset terms).
- ComfyUI node API: https://docs.comfy.org/custom-nodes/backend/server_overview
- This package does not bundle any pretrained model weights, licensed imagery, or university data. Local model downloads and upstream installers use network access when you run them.
