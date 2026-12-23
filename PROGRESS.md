# LASer — Progress

**Target** · Windows 11 x64, Ryzen 9 9950X3D, 64 GB system RAM and two 16 GB RTX devices. The private CPython 3.15.3 worker uses separate Python 3.13 helpers for Open3D, xatlas and Ouster. ComfyUI keeps its own interpreter.

The [project handoff](docs/HANDOFF.md) summarizes the current implementation and proposes eleven improvements. Rejection tracing is done. A first Graz run is recorded below.

## Current workflows

- Restart ComfyUI and open a fresh [City](workflows/laser_city.json) or [Street](workflows/laser_scene.json) graph. Saved graphs and API clients need the new input and output layouts. The launcher detects ROS1 bags and defaults to City for LAS and LAZ. The compact graphs and alternate output formats are retired.
- Both workflows write only **scene.blend**. The Blender Text Editor contains **LASer manifest.json** with the origin, classification, per-object texture sizes and diagnostics. City packs **classes.png**. Mobile recordings include the pose log. Textures are packed and shared, with building priority and an estimated mipmapped budget of 4096 MiB for City or 3072 MiB for Street. Blender starts in Solid mode with vertex colors.
- The Outliner groups individual objects under Buildings, Terrain, Plants, Vehicles and Street furniture. Subcollections estimate roof types, ground slope, road widths, crown profiles, bush size, vehicle types, barriers, signs and poles. Only populated branches appear. Inspect the object's category estimate and measured support before relying on its label.

## Missing buildings and reconstruction

- The aerial project has six inputs and seven inspectable checkpoints. Preview, Detailed and Maximum presets control sampling, mesh limits and texture resolution. The default allows 480,000 triangles per object. Maximum allows 900,000 and textures up to 8192 px.
- Local MLPs train on seeded synthetic geometry. Broader training includes long vehicles and campus-scale buildings. A separate house-scale pass rechecks broad structure candidates. Thin vertical bands spanning multiple storeys can link to broad roofs. Extreme poles and narrow crown anomalies are suppressed.
- A sparse grade index supplies evidence across tiles dominated by roofs. Large buildings use a coarser roof and floor grid when needed to preserve wall detail. Per-object radial basis function networks fit scan features. A local neural filter refines measured walls. The pipeline can extend stable ground across narrow blind strips near buildings.
- City requires positive-volume connected solids with consistent winding and manifold edges and vertices. Approval checks scan support, including points inside long facade triangles, and actual contact with accepted terrain. Ground and road meshes are open. Street preserves open measured facade panels and applies instance checks to vegetation and props.
- Independent objects fit on up to four CPU workers. Warp can bake different atlases on multiple CUDA cards in separate processes, weighting work by GPU multiprocessor counts. The report lists actual devices. Classification, geometry and Blender assembly still use the CPU.

- City candidates keep a `trace_id` based on survey position from grouping to acceptance or rejection. Rejections record their stage, footprint, share of outline near ground and available scores or limits. LAS class 6 areas of 20 m² or more that point labelling removed are now listed. **rejections.png** overlays up to 12 exclusions and is packed in the Blender file. Clusters below 30 returns are only counted.

## Pretrained aerial network

Unlabelled City scans now use IGN's FRACTAL RandLA-Net (Etalab 2.0) with a 20% vote from the local classifier. `aerial_net.py` runs it in NumPy and matches PyTorch within 0.0003. Setup downloads the weights. Scans with class labels or without return numbers keep the previous classifier.

Benchmark: 24 dense urban FRACTAL test patches of 50 × 50 m, labels hidden, not used for tuning. Voxel 12 cm, 60,000 triangles per object, up to the verify stage.

| | Before | Now |
|---|---:|---:|
| Reference buildings of 20 m² or more recovered | 69 / 82 | 79 / 82 |
| Reference building area | 91.2% | 97.5% |
| Building models mostly outside references | 20 / 90 | 4 / 86 |
| High vegetation area modelled | 37.8% | 71.2% |

These patches are French towns, partly from regions the network was trained on. Large blocks exceed their size. Wall error was not measured.

With a synthetic lattice crane added to each patch, the previous code produced 32 false objects at crane height. `overhead.py` now leaves none and 77 buildings are recovered, against 76 before. Without a crane the table is unchanged. `ground_fill.py` closed the ground on three measured patches, where 43 to 112 m² outside buildings was open. Height steps between terrain tiles at the rim of a gap fell from at most 12 cm to 2 cm on a synthetic slope. None of this has run on Graz.

## Graz baseline

- The user ran an unlabelled 4.6 million point crop on Windows 11 with one RTX 5080, before rejection tracing. City classified 206 building candidates, fitted 143 and accepted 94. At least 37 fitted buildings failed scan support. Another 62 objects had no reliable roof and wall base. Mean wall coverage was 4.3%. Two large courtyard blocks passed classification and were lost later. The user's run with roof recovery and the pretrained network now shows both blocks. That run turned a tower crane into a tall slab, roof columns and a tree, and left holes in the ground.
- Synthetic courtyard blocks at similar density did not reproduce that loss. They exposed three defects. Stray returns below ground could remove all terrain, now fixed in `GradeIndex`. Roof evidence now admits large planar roofs that the classifier scores low. Recovery also returns raised ground patches to the roof.
- Large planar roofs no longer disappear when the detailed shell fails. `city_sections.py` rebuilds them on a grid and records the original failure. Forced failures on synthetic blocks up to 6,715 m² reached Blender as closed solids with open courtyards. Missing terrain contact can still reject a building.
- Plants use leaf clumps on returns with an inferred trunk and underside, replacing the radial loft. Uncovered foliage gets an inferred green or the crown's measured tone. Synthetic trees use 20,000–48,000 triangles, about three to four times more than before.

## Verification

- Rejection tracing ran on Linux with CPython 3.13, since 3.15.3 was unavailable. All 123 tests now run. Without the weights 116 pass and seven skip. The two tests needing weights pass with them installed. The three Blender API tests passed separately with Blender 5.3.1. On two synthetic scenes the accepted meshes, support samples and metadata, apart from the new trace fields, matched the previous code exactly. A synthetic roof without nearby ground and a class 6 block labelled as vegetation were each traced to the correct stage. Blender reopened the City scene with the packed overlay and matching IDs. Windows CI has not run on this change.
- Before rejection tracing, CPython 3.15.3 on Linux ran 99 tests with 96 passes and three Blender-only skips. All three passed separately with Blender 5.3.1. Tests include CPU processes exercising the two-device bake queue and orthophoto merge, plus weighted assignment and nested CPU limits.
- ComfyUI 0.49 ran both API graphs on CPU. The synthetic aerial street reopened with nine closed objects, one road and two terrain sections. The moving ROS1 example reopened with a street facade, terrain and a pose log. Both ran without orthophotos. Reopen checks verified the nested collections, packed textures, embedded reports and single-file output.
- A generated 94 m hall with a raised central roof, recessed window rows and vegetation labels on the walls reproduced the old triangle-limit exclusion. The revised pipeline reassigned 164,983 returns and retained a single building across 12 contributing tiles. Blender 5.3.1 reopened and rendered both Detailed (479,072 building triangles) and Maximum (898,044). Both buildings passed manifold and connectivity checks. Blender confirmed 4096 px and 8192 px packed maps respectively. This is a controlled regression case.
- A 640,510-point [public AHN3 crop](https://github.com/tudelft3d/3dfier/tree/master/example_data/ahn3) ran through the Detailed validation stage over 56 tiles. It accepted 42 buildings, 312 other solids and 132 ground sections. Of 204,014 building support returns, 198,881 matched source class 6. The prior run accepted 43 buildings with 198,586 class 6 matches. Class codes informed both runs. These figures describe retention. Independent accuracy needs separate labels. Mean measured facade coverage was only 0.6%.
- Two CPU Warp processes exercised the public crop bake at a 1024 px texture cap. Blender 5.3.1 reopened and rendered 486 objects with 20,142,965 triangles matching the report. All 354 solids passed Blender checks for manifold edges, consistent winding, manifold vertices and positive volume.
- [Windows Server 2025 CI](https://github.com/inimodo/LASer/actions/runs/50618733681) passed isolated installation, worker and ComfyUI bridge tests, Blender API and recovery tests, and both launcher runs from outside the repository. Blender 5.3.1 via its Python module reopened both scenes and verified packed content, object paths, hierarchy and report metadata.

## Remaining checks

The Graz source scan, full drive, ECW survey, Windows 11 desktop and physical RTX pair were unavailable. Verify actual CUDA speed, viewport memory and full-campus behavior on target hardware. Nearby canopies, missing ground and incomplete or merged roofs can still cause omissions. Inferred surfaces cannot establish unseen details. Ground contact and topology tests cannot rule out every self-intersection or terrain seam.
