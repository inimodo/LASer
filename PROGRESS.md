# LASer — Progress

**Target** · Windows 11 x64, private CPython 3.15.3 worker and separate 3.13.18 helpers for geometry and the Ouster SDK. ComfyUI keeps its own interpreter.

## City AI for aerial LAS and LAZ

- Open [laser_city.json](workflows/laser_city.json) after restarting ComfyUI. The project input feeds seven checkpoints with separate reports and revisions. The [API prompt](workflows/laser_city_api.json) and `run_windows.cmd --city` share the same worker. The launcher preserves its script path when called with --city from another directory. The original graph remains available for mobile data and comparison.
- A local neighborhood MLP uses two spatial scales and geometric evidence to recheck LAS classes. An instance MLP scores whole objects after tile joins, crown separation and roof splitting. Both train from seeded synthetic samples. The graph recognizes buildings, trees, shrubs, vehicles, poles, street lamps, signs, fences, ground and roads. Compare the classified and approved plans in 03 and 05.
- Each solid has a local radial basis function network fitted to scan measurements. Roof and wall fits retain observed relief. Measured walls also use MLP refinement. Roof, underside and walls share the triangle budget. Angular and cross-section fields model vegetation and street objects. Roads and terrain share a height field per tile. Unseen sides and bases are estimates. The closed underside of a house stays neutral during texture projection.
- Geometry approval is required before baking. Check float32 positions across UV seams, edge connectivity, winding, vertex fans, volume, return support and intersection with accepted terrain. No loose triangles, open solids, unknown group or generic prop fallback enters the new graph. Terrain and roads are connected open surfaces. Blender shares vertices across UV seams with separate loop UVs and preserves placement, class collections and support properties.
- Inspect `classes.png` and `manifest.json` in the output directory. Reports distinguish classification, fitting and validation exclusions. The graph can reuse fitted candidates for another validation threshold.

## Other supported paths

- [laser_scene.json](workflows/laser_scene.json) retains six stages, Poisson or optional WSL2 NKSR, scan-guided walls, illustrative windows, object cleanup and configurable vegetation. Existing LASerScene and CampusRebuild prompts remain supported. RandLA-Net is optional in the advanced workflow.
- ROS1 PointCloud2 and Ouster PacketMsg flows handle sensor JSON, mounting transforms, TF or odometry, explicitly registered scans, optional ICP or Ouster SLAM. The registration stage caches point blocks and records poses. The street workflow fits wall panels and corner joins, estimates depth relief, filters intensity and preserves RGB where available.
- ECW with EWW/PRJ, GeoTIFFs, camera photos and scan colors are optional. CUDA can accelerate UV rasterization and scan color queries through Warp. Both workflows export packed Blender scenes, Unity Built-in, GLB and OBJ. Blender opens in Solid mode with byte vertex colors. The texture budget defaults to 3072 MiB. The [Windows guide](docs/guide.md) covers setup, debugging, memory recovery and licenses.

## Verification

- CPython 3.15.3 on Linux passed 95 worker and bridge tests including a roof spanning four tiles and two GeoTIFFs. A checkpoint test confirmed that unknown, low-score, hovering and open objects leave no mesh or support files in the approved folder. The Blender 5.3.1 Python environment ran three API tests including per-loop UV preservation on a welded solid.
- ComfyUI 0.49.0 ran the City API graph through the instance and geometry reports, Blender assembly and GLB export. On the 106,835-point [synthetic street](make_city_demo.py), nine closed objects, one road and two terrain pieces passed. The airborne cluster did not export. The 179,944-triangle house retained 24 cm recesses and 15 cm ledges despite 15,452 vegetation labels reassigned to structures. Blender 5.3.1 reopened and rendered the result on CPU. All nine solids had manifold edges and vertices, one connected face set and positive volume. An unlabeled LAZ variant produced the same solid class counts. A separate two-tile courtyard fixture yielded one closed house with 179,044 faces.
- A [public AHN3 crop](https://github.com/tudelft3d/3dfier/tree/master/example_data/ahn3) with 640,510 points ran through approval across 56 tiles. The graph accepted 43 buildings, 316 other solids and 162 ground sections. Of 204,256 returns used by approved houses, 198,586 matched source class 6 by nearest coordinate. The crop has 246,753 class 6 points. Source classes informed the predictions. These figures measure retention and agreement, not independent accuracy.
- Earlier checks included a public Ouster recording with 28,751 returns, 12 simulated OS-1-64 revolutions, three moving PointCloud2 frames, registered imagery and Blender recovery on 800 synthetic objects. The previous [Windows CI](https://github.com/inimodo/LASer/actions/runs/50537701841) covered isolated setup, GLB, Unity and Blender recovery.

## Remaining checks and limitations

- The user's LAS, full car recording and RTX 5080 are unavailable here. Test the Windows 11 Vulkan viewport, real CUDA execution, ECW alignment, WSL2 workers and full-campus resource use on target hardware. Windows CI uses Windows Server and omits the optional ECW reader.
- Classification on real survey data needs labeled evaluation. Dense canopies, attached buildings, sparse walls and partial crops can cause incorrect labels, merges or omissions. Scores are uncalibrated. Ground contact and topology checks cannot establish architectural fidelity, detect every self-intersection or ensure perfect seams between adjacent terrain tiles.
- Unity and Unreal Editor import, materials, scale and LOD assignment need live validation.
