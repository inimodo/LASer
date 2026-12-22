# LASer · Project handoff

## From LiDAR to one Blender scene

LASer is a local ComfyUI tool for Windows 11. It turns aerial and mobile LiDAR into one editable `scene.blend` with packed textures. The goal is a realistic replica at the survey’s scale, from the shape of a city block down to window recesses and cornices. Preserve measured detail, identify inferred surfaces and exclude unsupported objects.

### What works today

**City · laser_city.json**<br>
For aerial LAS/LAZ, a network pretrained on real aerial scans labels unclassified points, and local networks trained on synthetic examples classify objects using scan geometry and available LAS labels. The workflow joins objects across tiles, shares ground estimates beneath large roofs and reserves triangles for facade detail.

**Street · laser_scene.json**<br>
Use mobile LAS/LAZ or ROS1 `.bag`. LASer aligns PointCloud2 frames. For raw Ouster packets, it reads the matching sensor JSON and estimates motion. Street can preserve an open facade when the car never saw the roof. Reflectivity provides grayscale shading.

**Surfaces**<br>
Optional orthophotos color roofs and terrain. Classification relies on LiDAR. Scan RGB or registered photos supply wall color. Local radial basis function networks fit surfaces to each City object. A neural filter refines measured wall depth.

**Blender delivery**<br>
City checks that each solid is connected, closed, supported by scan points and touching accepted ground. Roads and terrain stay open. Blender groups objects under Buildings, Plants, Vehicles, Terrain and Street furniture. Subtypes such as hedges, vans and pitched roofs are estimates.

### What the tests show

**Synthetic hall**<br>
A 94 m hall previously exceeded the mesh limit and disappeared. The Maximum preset now keeps it as one closed building across 12 tiles, with 898,044 triangles and an 8192 px texture.

**Public AHN3 survey**<br>
Blender 5.3.1 reopened 486 objects. All 354 solids, including 42 buildings, passed topology checks. Mean measured facade coverage was only 0.6%. A closed mesh can still contain mostly inferred walls.

### First run and diagnosis

Install Python 3.15.3 x64 and Blender 4.x or 5.x. Run `setup_windows.cmd`, restart ComfyUI and load a fresh graph from `workflows/`. In City node **00**, select a scan that includes nearby ground. Start with **Detailed** and run **07** to save. Use **Preview** for quick checks and **Maximum** for dense crops.

**Missing building?** Check **03** for its classification, **04** for wall coverage and **05** for rejection reasons and the **rejections.png** overlay. In Blender, open **LASer manifest.json** in the Text Editor and **classes.png** in the Image Editor.

**Code map** · Start with `city_ai.py` and `aerial_ai.py` for labels, `city_roofs.py` for roof and wall links, `city_models.py` for geometry, `city_sections.py` for roof recovery, `city_plants.py` for vegetation, `city_quality.py` for acceptance, `city_trace.py` for rejection tracing and `blender_export.py` for scene assembly.

---

## Priorities for a more realistic replica

### Target workstation

**Windows 11 x64** · AMD Ryzen 9 9950X3D · 64 GB RAM<br>
**NVIDIA GeForce RTX 5080** · 16 GB VRAM · **NVIDIA GeForce RTX 5060** · 16 GB VRAM

**Use the full power of this PC** to create the most realistic 3D replica the scan supports. Favor detail over speed. Keep processing local and budget each GPU’s memory separately.

Up to four CPU workers fit objects in parallel. NVIDIA Warp can divide texture baking and color lookup between cards by object. Windows tests passed. The scheduler ran with two CPU processes in testing. Performance on the RTX pair and results on the Graz university scan remain unverified.

### 1 · Recover missing buildings first

- **Establish a Graz baseline.** Mark the university, nearby houses and trees on one private crop. Compare Detailed and Maximum from identical cameras. Count missed buildings, false detections and detached parts.
- **Trace every rejection · implemented.** Candidates keep a survey-position ID through every stage. **rejections.png** overlays point labels, outline, nearby ground returns and the reason. Use it to explain misses in the Graz baseline. See `city_trace.py` and the [guide](guide.md#diagnose-missing-buildings).
- **Rebuild complex roofs in sections · partly implemented.** `city_sections.py` recovers large roofs whose detailed shell fails. Still to do: fit the central pavilion and side wings separately. Join edges only where scans support them. Preserve courtyards and repeat all solid checks.
- **Improve classification · partly implemented.** IGN's pretrained aerial network now labels unclassified scans. Still to do: fine-tune a local Point Transformer on corrected labels for stonework, foliage and vehicles. Evaluate it on streets excluded from training.

### 2 · Sharpen architectural detail and color

- **Combine perspectives.** Align aerial and vehicle scans using surveyed landmarks. Check separate landmarks for drift. Filter out moving cars and pedestrians before merging.
- **Model windows and ornament.** Fit wall planes, then measure depth offsets for sills, arches and columns. Spend more triangles at edges and fewer on flat surfaces.
- **Improve textures.** Rank registered photos by visibility, sharpness and angle. Mask obstructions, match exposure and blend seams. Flag surfaces with no reliable image.
- **Test AI alternatives.** If overlapping photos and camera poses exist, compare CityGaussian renders with photos excluded from training. Try TRELLIS.2 on an isolated prop. Keep generated detail labeled and removable so the measured mesh stays intact.

### 3 · Speed up full-resolution runs

- **Profile both cards.** Compare CPU only, each GPU alone and both together on the same crop. Record time per stage, peak RAM, VRAM per card and time to open the result in Blender.
- **Schedule by measured speed.** Test GPU neighborhood searches and surface fitting. Let the faster card take dense facades while the other bakes smaller objects. Track the split in `parallel_work.py`.
- **Resume large jobs.** Save per-tile checkpoints keyed by scan, model and settings. Rebuild only changed tiles and their neighbors. Test recovery from an interrupted 1–10 GB survey.

**Release check** · Recover more reference buildings without increasing false detections or median wall error on points withheld from fitting. Require zero detached parts and reopen the packed file with its textures, object positions and collections intact.

[Repository](https://github.com/inimodo/LASer) · [Windows guide](guide.md) · [Test record](../PROGRESS.md) · [AHN3 data](https://github.com/tudelft3d/3dfier/tree/master/example_data/ahn3) · [Windows CI](https://github.com/inimodo/LASer/actions/runs/50618733681)
