# LASer for Windows 11 x64

## Native setup

1. Install [CPython 3.15.3 x64](https://www.python.org/downloads/release/python-3153/) for Windows. With the [Python Install Manager](https://www.python.org/downloads/windows/) use `py install 3.15.3`. Confirm `py -3.15 -V` reports `Python 3.15.3`. Setup also checks `python` on PATH if the launcher selects another version. Choose the standard build. Free-threaded builds are unsupported.
2. Extract the repository into a writable folder such as `C:\LASer`, or into `ComfyUI\custom_nodes\LASer` for ComfyUI. Keep the path short to leave room for generated names. Make sure `setup_windows.cmd` and `__init__.py` are directly inside the LASer folder.
3. Double-click `setup_windows.cmd`. It creates a private environment at `%LOCALAPPDATA%\LASer\worker-3.15.3`, downloads binary dependencies, runs `pip check` and checks imports. Wait for **Ready**. Rerun after dependency updates. For missing Open3D DLLs, check the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
4. Install [Blender 4.x or 5.x](https://www.blender.org/download/). LASer checks PATH and Blender Foundation install folders. For a portable copy set the Windows user variable `LASER_BLENDER` to the full executable path. Restart ComfyUI after changing it.

Drag a metric LAS, LAZ or ROS1 bag onto `run_windows.cmd` for one `output\run_<id>\scene.blend`. The launcher takes the scan, optional orthophoto path and optional verified LAS CRS in that order. The worker CLI offers quality presets and mobile LAS selection.

```powershell
.\run_windows.cmd "C:\Scans\West Campus.las" "C:\Scans\Ortho"
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
& $python .\project_cli.py "C:\Scans\West Campus.laz" --quality Maximum
& $python .\project_cli.py "C:\Scans\street.las" --street
```

**Migration.** Load a new [City graph](../workflows/laser_city.json) or [Street graph](../workflows/laser_scene.json) after restarting ComfyUI. The compact and legacy graphs, alternate output formats, LOD exports and format arguments have been retired. For automation start with the corresponding `_api.json`. The save node returns the scene path and report. Relative output folders live under ComfyUI output. Each export gets a new directory.

## City AI

Use an aerial LAS/LAZ file or a directory of registered LAS/LAZ files sharing one projected coordinate system in metres. Include the whole roof, all visible walls and surrounding ground. In **00**, select the scan, optional imagery, quality and output folder. Classification uses LiDAR positions, return numbers, available LAS codes and geometric neighborhoods. Road detection also uses class 11 or sufficiently long neutral strips in scan RGB. Imagery affects texturing only.

| Quality | Voxel | Points per tile or object | Triangles per model | Max texture edge |
|---|---:|---:|---:|---:|
| Preview | 12 cm | 400,000 | 180,000 | 1024 px |
| Detailed | 7.5 cm | 800,000 | 480,000 | 4096 px |
| Maximum | 5 cm | 1,200,000 | 900,000 | 8192 px |

The presets cover the whole input. Detailed is the default. Use Maximum on a dense crop first. Higher limits increase processing time, temporary disk usage and memory. Texture resolution depends on object size and the scene budget. Sparse scans cannot reveal the fine shape of unmeasured features.

**Pretrained aerial network.** `setup_windows.cmd` downloads IGN's [FRACTAL RandLA-Net](https://huggingface.co/IGNF/FRACTAL-LidarHD_7cl_randlanet) (13 MB, [Etalab 2.0](https://github.com/etalab/licence-ouverte/blob/master/open-licence.md)) into `%LOCALAPPDATA%\LASer\models` and checks its published checksum. It was trained on labelled French aerial scans of about 40 points per m². LASer runs it locally on the CPU with NumPy, without PyTorch. Your scan is never uploaded.

- It labels points when at least half the scan has no class. Existing LAS classes keep their own treatment. LASer's local classifier keeps a 20% vote and decides street furniture.
- It needs return numbers. Without them, or without the weights, City uses only the local classifier and says so in node **02**.
- It ignores color and intensity. Orthophotos without near-infrared made it worse, and intensity hid some flat roofs.
- Objects accepted through its evidence carry `network_evidence` in the manifest. All geometry checks still apply.
- To keep the weights elsewhere, set `LASER_AERIAL_MODEL` to the full file path before running setup and ComfyUI.

### Diagnose missing buildings

Run an individual report branch to inspect a checkpoint. Increase its revision to repeat that stage and its dependents. ComfyUI keeps temporary point, model and texture data while the graph is cached.

1. **01–02** check the scan and assign point classes. A sparse elevation index shares ground estimates across tiles dominated by roofs. Clusters of thin vertical returns at several heights can be linked back to nearby roofs even when labeled as vegetation.
2. **03** separates instances and displays a plan. Local multilayer perceptrons train from deterministic synthetic examples. A second network rechecks house-sized structures that overlap with long vehicles. Ambiguous or tiny groups can be excluded. Scores reflect model preference and can be wrong.
3. **04** fits per-object radial basis function networks. The roof and underside share a limited triangle allocation to leave room for measured wall relief. A local neural filter refines depth. Inspect mean wall coverage and fitting exclusions. A wide building with only roof measurements still needs inferred walls.
4. **05** checks the actual mesh for connected edges, winding, closed solids, vertex fans, positive volume, scan support and intersection with accepted ground. The classifier threshold is 0.70. At least 65% of cleaned returns must be supported. A wall sample can land inside a triangle. Stable terrain can extend across a narrow blind strip near a building. Unsupported objects are omitted. Ground and road surfaces stay open.

**Cranes, cables and strays.** Before classification, LASer sets aside narrow structures more than 6 m above everything around them if the scan also shows the roof or street directly below. A second pass with labels handles smaller cables and strays. They are not modelled. Larger ones appear in `rejected` with an ID starting with O, and `overhead_samples_removed` counts the returns. Solid towers and chimneys normally hide what is below them and stay. An open lattice tower with an overhanging top could be removed.

**Straight walls.** Roof outlines are fitted to straight edges with restored corners. The walls below share them. Small roof holes up to 12 m² close unless the scan shows ground inside. Wall relief needs a coherent patch of at least 1.5 m². Smaller patches become flat, which moves some measured returns more than 25 cm from the wall.

**Materials.** Buildings and terrain get repeating detail for plaster, roof tiles, sheet roofs, gravel, asphalt or grass on top of the baked color. LASer generates the textures locally. The kind is a guess from slope and color, listed as `inferred_materials_m2`. Walls without color take the measured tone of the same building, or a default plaster tone. The manifest reports that share as `inferred_wall_color`. Each kind is one shared node group in Blender, so one edit changes the whole scene. Use Material Preview or Rendered mode to see it. Direct FBX or glTF export may not carry the groups. Bake them first.

**Inferred windows.** Walls without enough returns get a repeating window texture. Pitched roofs select a classic style, flat roofs a modern one. Bays and storeys are whole numbers fitted to each wall. Buildings below 30 m², sheds, walls with returns on more than 35% of their area and bays with measured relief stay plain. These windows are invented. The manifest lists `inferred_windows` and `facade_layout`. To hide them all, open the node group **LASer windows classic** or **LASer windows modern** and set **Show inferred windows** to 0.

**Chimneys.** Small raised groups surrounded by roof become upright boxes, counted in `chimney_boxes`.

**Closed terrain.** Gaps below vehicles, plants and excluded objects are bridged from measured ground up to 12 m away. The manifest reports the area per surface as `inferred_ground_m2`. Inferred ground never counts as contact for an object. Terrain still ends where the scan ends.

**Recovered roofs.** If the detailed shell of a large, mostly planar roof fails, LASer first ignores returns hidden inside the building. It then rebuilds the roof on a regular grid, one closed solid per connected section. The manifest records the original problem in `detailed_failure` and the method as `Gridded roof section`. Enclosed roof holes up to 40 m² without ground returns are filled as inferred roof. A roof over 150 m² can also count as a building when the classifier is unsure, marked `roof_evidence`.

**Plants.** Leaf clumps sit on scan returns. The trunk, limbs, leaf tufts and unseen underside are inferred. Areas without imagery or scan color take the plant's own measured tone, or a generic green and brown. The manifest reports that share as `inferred_foliage_color`.
5. **06–07** bake accepted objects and assemble the file. Check **LASer manifest.json** in Blender’s Text Editor for `rejected`, `warnings`, `source_tiles`, `scan_support`, `facade_coverage` and `ground_contact`. In the Image Editor open **classes.png** to compare accepted geometry with the plan in 03.

**Trace one building.** Every accepted object and every entry in `rejected` has a `trace_id`, such as `S406057_5200021`. The numbers are the whole-metre survey X and Y of its center, so you can find it in GIS software. IDs repeat for the same scan and settings. Another quality preset can move one by a metre. The first letter gives the origin.

| Letter | Candidate |
|---|---|
| S, V, P | Point group labelled structure, vegetation or street object |
| L | Area of at least 20 m² supplied as LAS class 6 that never became a structure candidate |
| O | Thin overhead structure, such as a crane |
| G, R | Ground or road surface |

Nodes 03–05 list the three largest structure exclusions. Node 05 also shows **rejections.png**, packed in the Blender file, with up to 12 exclusions over their point labels. Cyan outline cells have ground returns within 1 m. Red cells have none, which often explains `no intersection with accepted ground`. The manifest lists all exclusions with stage, position, footprint and available measurements such as `building_score`, `scan_support` or `triangles`. Sections split from one group share a `parent`. In Blender, accepted objects show **LASer trace ID** under Custom Properties. Clusters below 30 returns are only counted in `warnings`.

Return coverage and wall area coverage are different measures. An aerial survey can match nearly all roof points and still lack wall measurements. For windows and relief add registered oblique or street-level returns in the same frame. The networks fit scan geometry. They do not generate decorative details from example photos. Touching row houses, heavy canopy and partial crops can still cause omissions or merges.

### Blender collections

Only populated branches appear. Each object belongs to one leaf. Dimensions, height profiles and fitted surfaces provide estimates. A long truck with a tall continuous body may resemble a bus. Wide roads and sloping terrain can change subcategory at a tile edge.

| Collection | Example branches |
|---|---|
| Buildings | Large complexes, High rises, Multi-level roofs, Flat roofs, Pitched roofs, Street facades |
| Plants | Trees with narrow, rounded or spreading crowns, Hedges, Shrubs, Low bushes, Tall bushes |
| Vehicles | Cars, Vans, Trucks, Buses, Motorcycles |
| Terrain | Level ground, Slopes, Banks, Roads with lanes, local roads or wide roads |
| Street furniture | Street lamps, Traffic signs, Large signs, Bollards, Posts, Utility poles, Low barriers, Fences |

## Car scans

Open the [Street graph](../workflows/laser_scene.json) for mobile LAS/LAZ or one indexed ROS1 bag v2.0, including BZ2 or LZ4 compression. No ROS installation or photos are needed. Start with `bag_frame_limit=30` for a test, then set it to `0` for the whole drive. Run 02 to inspect the frames, motion and point count. For multiple PointCloud2 or raw Ouster streams, set `bag_topic` to a listed topic. Other raw formats and ROS2 recordings need conversion.

The street workflow reconstructs measured facade panels even when a vehicle cannot see the roof. Panels can be open. It uses the instance and solid checks for vegetation and street objects. Inspect doubled edges before a long run. Filtered intensity or reflectivity gives grayscale shading. True facade color needs scan RGB or registered images. The Blender Text Editor contains the pose log.

### Raw Ouster bags

Run **setup_windows.cmd** to install the separate Python 3.13 Ouster SDK helper. In **00**, select the recorded sensor JSON in `bag_metadata`. Leave `bag_topic` blank for a single LiDAR stream. LASer distinguishes IMU packets from LiDAR even when both use `ouster_ros/PacketMsg`. If metadata is blank, the reader checks an embedded metadata string, then a matching bag stem with `.json` or `_metadata.json`, then `lidar.json` and `metadata.json` beside the bag. Always use the calibration from the recording. Some legacy packets lack sensor IDs and can have the correct length with the wrong calibration.

Keep **Auto (TF / odometry)** selected. For raw packets this runs local Ouster SLAM, applies estimated motion per column and uses first-return reflectivity as grayscale. No TF, GPS, standalone IMU topic or orthophoto is needed. The legacy profile relies on estimated motion during each sweep. The output is local and can drift. The ICP option estimates one pose per sweep. Avoid Already registered for raw packets.

The frame limit counts usable revolutions. Sweeps with under a quarter of the columns or fewer than 100 returns are skipped. Check **02** for model, dimensions, calibration source and alignment. The manifest includes an estimated available revolution count based on packet count. For SLAM, `bag_poses.jsonl` records the first and last valid column transforms as references. The exported scene already includes the per-column corrections.

```powershell
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
& $python .\project_cli.py "C:\Scans\drive.bag" --bag-metadata "C:\Scans\lidar.json" --bag-frame-limit 30
```

### PointCloud2 motion

| Setting | When to use it |
|---|---|
| `Auto (TF / odometry)` | Use timestamped TF or `nav_msgs/Odometry` and the sensor mount from `/tf_static` or TF. Clouds already in map, world, odom or global coordinates stay fixed. The worker CLI supports `--bag-target-frame`. |
| `Already registered` | Select only if **every** cloud is already expressed in one stationary frame. This applies no motion correction. |
| `Estimate motion (ICP)` | Opt into local point-to-plane registration when there are no poses. This needs successive overlapping views of static geometry in several directions. The first scan defines the local axes. Check for drift, particularly on long straight roads. |

Missing time-synchronized poses or mounting transforms can prevent alignment. Use a single frame to check a sensor cloud. Long routes, rolling scans and fast turns can accumulate drift. Local bag coordinates need a valid world registration before applying overhead imagery.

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

## Optional registered ground-level photo texture

You only need this if you want authentic wall textures beyond the aerial ortho/LAS RGB. If you have overlapping original photos, use local COLMAP to reconstruct their camera poses and undistort the images. Its reconstruction is in an arbitrary coordinate frame. Export the resulting undistorted model as text (`cameras.txt`, `images.txt`) and measure at least 3 non-collinear corresponding 3D landmarks in COLMAP and the original LAS system (4–8 distributed across the campus is better). Save a JSON file such as:

```json
{"colmap":[[0,0,0],[1,0,0],[0,1,0]],"lidar":[[400000,5000000,200],[400010,5000000,200],[400000,5000010,200]]}
```

Replace the sample coordinates with your measurements and create a calibrated manifest.

```powershell
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
& $python register_colmap.py --model C:\campus\undistorted\sparse_txt --images C:\campus\undistorted\images --pairs C:\campus\control_points.json --output C:\campus\cameras.json
```

Check printed control-point residuals. Use only accurate registration. A poor fit will visibly misplace textures. Set `registered_photo_manifest` to the output JSON. Both ortho and registered photographs can be enabled. Registered views override covered texels. This code handles undistorted pinhole cameras, nearest-visible view selection and a coarse depth test. It does not support arbitrary distorted raw camera models or automatic LiDAR-photo alignment. See https://colmap.github.io/format.html and https://colmap.github.io/cli.html.

## Ryzen and RTX processing

Leave the current NVIDIA Windows driver installed and check the device lines in 01. The isolated native worker can use up to 32 logical CPU threads and fit up to four independent models at once. Large objects have substantial temporary memory needs. CPU classification, geometry fitting, Blender assembly and disk transfers can leave GPUs idle.

With two CUDA cards and multiple objects, separate worker processes bake different texture atlases concurrently. NVIDIA Warp handles UV rasterization and supported scan-color lookups. The queue weights each GPU by its streaming multiprocessors. A single object stays on one card. VRAM remains separate on each device. Check the texture report and each asset’s `atlas_device` in the embedded manifest for actual use. Automatic selection falls back to CPU when CUDA is unavailable.

## Blender memory and recovery

The packed file uses local metre coordinates, Z up. Add `origin_lidar_xyz` from the embedded report to local world coordinates to restore the scan origin. Objects retain relative placement. Open with **Load UI** enabled for Solid shading with vertex colors. Select a building, press **Numpad /** for Local View, and switch to Texture color or Material Preview for the full images.

Estimated RGBA8 texture budgets including mipmaps are 4096 MiB for City and 3072 MiB for Street. Blender geometry, rendering and other applications require additional memory. Under pressure, building maps receive priority. Compare `texture_size` with `blender_texture_size`. To reduce memory use on an existing scene, close Blender and run the following command. It writes a new copy.

```powershell
.\recover_blend.cmd "C:\Scans\scene.blend" 1024
```

## Local smoke test

```powershell
$python = "$env:LOCALAPPDATA\LASer\worker-3.15.3\Scripts\python.exe"
& $python make_city_demo.py "$env:TEMP\demo.las"
.\run_windows.cmd "$env:TEMP\demo.las"
& $python make_demo_bag.py "$env:TEMP\drive.bag"
.\run_windows.cmd "$env:TEMP\drive.bag"
```

The aerial example has nine closed objects plus ground and a road. The moving drive includes a facade and terrain. Both should reopen with packed materials. Check [test status](../PROGRESS.md) for limitations.

## Upstream references / model licenses

- [FRACTAL-LidarHD_7cl_randlanet](https://huggingface.co/IGNF/FRACTAL-LidarHD_7cl_randlanet) by IGN, Etalab 2.0. Its architecture follows [Myria3D](https://github.com/IGNF/myria3d), BSD 3-Clause.
- [Ouster SDK](https://github.com/ouster-lidar/ouster-sdk) handles raw packet calibration, frame assembly and local motion estimation.
- [Rosbags](https://gitlab.com/ternaris/rosbags) reads and writes ROS1 bags under Apache-2.0.
- [NVIDIA Warp](https://github.com/NVIDIA/warp) supplies native GPU rasterization and scan color lookup. See the [ECW reader section](#ecw-and-geotiff-folders) for separate decoder terms.

- Optional developer helper [NKSR](https://github.com/nv-tlabs/NKSR) uses separately licensed weights. Review the upstream terms before redistributing assets.
- [Open3D-ML](https://github.com/isl-org/Open3D-ML) (check the chosen pretrained weights/dataset terms).
- [ComfyUI node API](https://docs.comfy.org/custom-nodes/backend/server_overview)
- This package does not bundle any pretrained model weights, licensed imagery, or university data. Local model downloads and upstream installers use network access when you run them.
