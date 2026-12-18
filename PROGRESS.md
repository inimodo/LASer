# LASer — Progress

**Status** Windows 11 x64 is the primary target. Native CPU reconstruction is the default. GPU reconstruction via WSL2 and real-campus validation are pending.

## Implemented

- Moved the native Windows worker to CPython 3.15.3 x64. Setup installs a private CPython 3.13.18 environment for Open3D and xatlas, which lack 3.15 Windows wheels. The WSL2 AI setup retains its separate dependencies.
- Added a Windows installer, drag-and-drop launcher, native ComfyUI defaults and automatic discovery of the worker and Blender. Explicit NKSR prompts remain available through WSL2.
- Added `scene-blend` via background Blender and `scene-unity` with a Unity scene, serialized meshes, Built-in materials, PNGs and metadata. The existing `all` mode retains its GLB/OBJ behavior.
- Added the LASer logo and condensed the README. Extended instructions live in [the guide](docs/guide.md).
- The main ComfyUI example now has six independently cached stages for runtime checks, scan metadata, tiles and classes, UV meshes, textures and export. Each has a report, a revision control and worker logs. Tiles and textures include image previews. Intermediate arrays remain on disk until the corresponding cache entries are released.
- The example selects native Poisson and Blender output. The launcher defaults to GLB. The compact LASerScene and advanced CampusRebuild examples remain available. Explicit NKSR selection checks WSL2 before loading the scan and reports distribution errors with Windows recovery steps.
- The worker streams LAS/LAZ, uses a shared local origin and records transforms, selected tiles, output files, vegetation and coverage in the manifest.
- LAS classes, optional RandLA-Net segmentation, terrain triangulation, NKSR and explicit Poisson reconstruction are supported. Images are optional.

## Verification

- ComfyUI 0.49.0 ran the staged API graph offline on Linux with a 67,584-point synthetic LAS, CPU Poisson and the Python 3.15.3 worker. A partial run stopped at the tile report. A Blender export reused those tiles and Unity reused the mesh and texture caches. A deliberate missing-CRS error stopped at baking. Retrying with a new texture size produced GLB without remeshing. Incrementing mesh revision and selecting its report rebuilt only the mesh stage.
- All eight modes exported from the staged graph using the same cached textures. Blender 4.3.2 reopened the scene produced with the example settings, with 73,610 triangles across terrain and a building and two packed 1024 px textures. The Unity scene contained two GameObjects. Earlier UnityParser checks read serialized mesh and material documents. Unity Editor import remains unverified.
- All 27 tests passed locally on Linux with Python 3.15.3 and the private geometry helper. They cover graph links and defaults, a simulated Windows WSL startup failure, scan change detection, stage retries, previews, cache cleanup, re-export, legacy workflows, all eight formats and a LAZ CLI run with CRS and sparse edge reporting.
- [Windows Server 2025 CI](https://github.com/inimodo/LASer/actions/runs/50297776644) passed the Python 3.15.3 installer, worker and ComfyUI bridge tests, including the staged graph with stubbed ComfyUI directories. The Windows launcher converted a synthetic LAS to Unity and verified the worker version, method, asset count and scene path.
- Python compilation, worker dependency checks and both setup scripts' shell syntax passed. Terrain-only scans skip initialization of the optional neural mesher. The manifest identifies the reconstruction used per object.
- A 67,584-point RGB LAZ ran on Python 3.15.3 with CPU Poisson and terrain triangulation. OBJ and GLB positions, UVs and textures matched. All seven GLBs including LODs passed Khronos validation with zero warnings or errors. A second run projected a synthetic GeoTIFF and Blender reopened both textured objects.

## Remaining checks and limitations

- Verify Windows 11 Explorer drag-and-drop, ComfyUI frontend, WSL2, RTX 5080 NKSR and optional RandLA-Net with the isolated installers.
- Run a representative 30 m real crop and check CRS, GeoTIFF and camera alignment, facade coverage and mesh quality. Then benchmark a full scan for RAM, VRAM and disk use.
- Test Unity and Unreal import, scale, materials and LOD assignment. Check tile seams and objects spanning tiles. Architectural refinement and seam welding are pending.
- Aerial imagery cannot recover vertical facades. Uncovered surfaces use LAS RGB or neutral gray. Vegetation instances are placement metadata only.
