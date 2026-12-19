# LASer — Project Task

## Objective

Build an easy-to-install, local AI-assisted LiDAR reconstruction pipeline that turns large outdoor scans into a textured, segmented and performance-oriented 3D scene.

## Target use case

- LAS/LAZ input and ROS1 PointCloud2 and raw Ouster car recordings, including vehicle motion and sensor mounting poses. Target datasets of approximately 1–10 GB.
- Optional georeferenced orthophotos, registered ground photographs or scan color. Support geometry alone.
- Windows 11 with ComfyUI, NVIDIA RTX 5080 (16 GB VRAM), and 32 GB RAM. WSL2 may host the isolated AI worker.
- Outputs usable in Unreal Engine, Unity and Blender.

## Requirements

1. Stream, clean and tile point clouds without loading the complete dataset into memory.
2. Preserve coordinate reference system, physical scale and relative asset placement.
3. Use local AI to classify aerial LAS/LAZ neighborhoods and individual instances, rechecking LAS labels. Separate buildings, vegetation, vehicles, street furniture, terrain and roads. Omit unknowns.
4. Fit local neural surfaces per object and retain measured architectural relief in dense meshes. Preserve mobile scans, Poisson and optional NVIDIA NKSR in the original graph.
5. Verify connected closed solids, metric support and intersection with accepted ground before baking. Reject failed candidates. Allow open surfaces for terrain and streets.
6. Project orthophotos onto suitable terrain and roof surfaces; use registered photographs or scan RGB for facades. Clearly mark untextured areas.
7. Export UV-textured OBJ/GLB assets, separate manageable objects or tiles, optional LODs, and a scene manifest. Support vegetation instance placement.
8. Provide a simple ComfyUI workflow, documented local setup, synthetic smoke test and automated regression tests.

## Priorities

- **P0** · Reproducible aerial classification, detailed reconstruction and verified Blender assembly with one project input and inspectable checkpoints.
- **P1** · Accurate CRS-aware texturing, segmentation, memory control, and engine-ready exports.
- **P2** · Architectural refinement, seam improvements, camera registration, automated engine import and better vegetation handling.

## Acceptance criteria

- A new user follows the README and successfully runs a representative scan crop locally.
- Tests pass; actual GPU execution and mesh/texture exports are verified on representative data.
- Full-campus processing completes within available memory, with adjustable quality settings and clear progress/error reporting.
- Exported assets import at the correct scale and relative location, with valid textures, predictable performance and documented limitations.
