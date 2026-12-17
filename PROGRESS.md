# LASer — Progress

**Status** Local scan-to-scene workflow implemented. Target GPU and real-campus validation are pending.

## Implemented

- Added the compact LASerScene ComfyUI node and matching UI/API examples. Kept CampusRebuild for advanced settings, orthophotos and registered photographs.
- Full-scan GLB with embedded textures is the new starting point. OBJ with MTL/PNG, individual assets and combined exports are selectable. Combined scenes stream named LOD0 objects to disk; optional lower-detail files stay separate.
- The worker streams LAS/LAZ, uses a shared local origin and records transforms, selected tiles, output files, vegetation and coverage in the manifest.
- LAS classes, optional RandLA-Net segmentation, terrain triangulation, NKSR and explicit Poisson reconstruction are supported. Images are optional.

## Verified locally

- All 15 automated tests passed with no skips. Coverage includes all six modes, scene re-import, UVs and textures, LOD exclusion, the compact node calling a real worker with a stub ComfyUI output directory, two-tile placement and a scan-only LAZ CLI run with CRS and sparse edge reporting.
- Python compilation, worker dependency checks and both setup scripts' shell syntax passed. Terrain-only scans skip initialization of the optional neural mesher. The manifest identifies the reconstruction used per object.
- Isolated Linux Python 3.12 worker imports passed. A 67,584-point synthetic RGB LAS produced textured terrain and building meshes with CPU Poisson and terrain triangulation. Both scene formats reopened with matching bounds. Khronos validation found zero errors or warnings across seven GLBs including LODs.

## Remaining checks and limitations

- Verify Windows/WSL2, ComfyUI frontend, RTX 5080 NKSR and optional RandLA-Net with the isolated installers.
- Run a representative 30 m real crop and check CRS, GeoTIFF and camera alignment, facade coverage and mesh quality. Then benchmark a full scan for RAM, VRAM and disk use.
- Test Blender, Unity and Unreal import, scale, materials and LOD assignment. Check tile seams and objects spanning tiles. Architectural refinement and seam welding are pending.
- Aerial imagery cannot recover vertical facades. Uncovered surfaces use LAS RGB or neutral gray. Vegetation instances are placement metadata only.
