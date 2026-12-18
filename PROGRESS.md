# LASer — Progress

**Target** Windows 11 x64, private CPython 3.15.3 worker and a private 3.13.18 helper for Open3D and xatlas. ComfyUI keeps its own interpreter.

## Implemented

- The main workflow has one project input node feeding six stages. Each stage has a report, a revision control and worker logs. Tiles and textures have image previews. Changing a texture or output setting reuses unaffected checkpoints. Existing six-stage, LASerScene and CampusRebuild prompts retain their original controls.
- The new graph and Windows launcher use the same drone reconstruction stages. Height and planarity estimates separate unlabeled terrain, roofs, vegetation and props. Only the optional facade repair setting can change supplied vegetation labels. The worker groups objects across tiles, splits distinct canopy peaks and retains a shared metric scene origin.
- Scan-guided walls follow measured side profiles, attach to the roof and fill gaps down to nearby terrain. Stacked returns near roofs can rejoin their building. Stage 04 reports fitted and inferred walls and actual NKSR use. The manifest and Blender object properties show reconstruction method and scan support. Direct Poisson or NKSR and the earlier extrusion remain available.
- Orthophoto folders accept ECW with EWW/PRJ sidecars and GeoTIFFs. The worker checks CRS and overlap, decodes bounded windows, interpolates colors and records coverage. Optional ECW tools are isolated from Rasterio. Aerial colors are excluded from steep walls. Registered cameras or nearby facade RGB can supply wall colors.
- Native NVIDIA Warp accelerates UV rasterization on CUDA with CPU support. The worker uses up to 32 CPU threads for Poisson and spatial queries. Optional NKSR neural meshing uses the WSL2 worker. RandLA-Net remains available in the advanced workflow.
- Outputs include packed Blender, Unity Built-in, GLB, OBJ, tile and combined modes. See the [Windows guide](docs/guide.md) for setup, tradeoffs and licenses.
- Blender 4.x and 5.x exports now build meshes directly, share duplicate images and start in Solid mode with byte vertex colors. The default 3072 MiB limit estimates combined RGBA8 texture storage with mipmaps. Users can change it on the project input node without rebaking. The Windows recovery launcher writes a separate copy of an existing LASer scene.

## Verification

- 50 tests passed locally on Linux with CPython 3.15.3 and the private geometry helper. The Blender API test ran separately on CPython 3.13 with bpy 5.3.1 and passed. Coverage includes facade depth and orientation, connected seams, outliers, tree protection, tile ownership, imaging, cache reuse, CUDA selection and exports.
- ComfyUI 0.49.0 and the Blender 5.3.1 Python API exported and reopened a noisy four-tile building. A CPU render showed the bay and four ledges in the 10,000-triangle mesh. Both unclassified and incorrectly vegetation-labelled ledges were tested. These synthetic checks do not establish accuracy on a survey.
- A [public AHN3 crop](https://github.com/tudelft3d/3dfier/tree/master/example_data/ahn3) with 640,510 points ran through classification, grouping and building fitting across 56 tiles. Of 51 building groups, 7 supported some relief, 38 had inferred walls only and 6 lacked a reliable shell. No survey ground truth was available.
- A separate two-GeoTIFF test ran in ComfyUI. Changing only the texture budget re-exported without touching any earlier worker stage. GLB still used its original texture sizes. Blender 4.3.2 reopened the demo with its 65 cm projecting bay and 45 cm recess intact.
- Blender 5.3.1 background recovery and reopen succeeded on 800 synthetic objects with 800 distinct 2048 px images. Estimated RGBA8 storage including mipmaps fell from 17,066.7 to 3,037.4 MiB. The fixture used simple geometry and highly compressible images. No GPU was available for a live VRAM measurement.
- Both Warp kernels compiled for SM 12.0. Their CPU execution matched the reference rasterizer. No NVIDIA hardware was available. The optional ECW packages resolved in a Windows dependency dry run. The external GDAL commands ran on a real TIFF and ECW registration was tested with a simulated decoder.
- [Windows Server 2025 CI](https://github.com/inimodo/LASer/actions/runs/50406242096) passed the installer, worker and ComfyUI bridge tests. The launcher converted the demo LAS to Unity and checked for scan-supported walls. A separate job used the Blender 5.3.1 Python API to verify new exports, recovery, packed images, viewport settings and original file preservation. CI does not install the optional ECW reader.

## Remaining checks and limitations

- Verify Blender 5.3.1 Vulkan viewport behavior on the Windows 11 desktop, actual ECW decoding and alignment on a surveyed crop, the RTX 5080, optional WSL2 NKSR and RandLA-Net. Benchmark RAM, VRAM and disk use on a full campus.
- Aerial imagery cannot recover hidden facade detail. Thin, touching, overgrown or poorly sampled structures can merge or split. Estimated classes, outlines and walls need visual review. Terrain seam welding and architectural details remain open.
- Unity and Unreal Editor import, scale, materials and LOD assignment need live validation. Vegetation instances are placement data only.
