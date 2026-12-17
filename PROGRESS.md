# LASer — Progress

**Updated:** 2026-12-18  
**Status:** Prototype complete; real-data validation and release setup pending.

## Completed

- Created an initial ComfyUI custom node and local reconstruction worker (formerly CampusRebuild).
- Implemented streaming LAS/LAZ loading, tiled processing, spatial subsampling, shared coordinate origin and manifest export.
- Implemented LAS classification mapping, optional separate-process RandLA-Net segmentation, connected-component grouping and vegetation placement metadata.
- Added NKSR neural surface reconstruction and an explicitly selected conventional Poisson fallback.
- Added mesh simplification, UV baking, CRS-aware orthophoto projection, optional calibrated photo projection, OBJ/GLB export and optional LODs.
- Created a sample workflow, synthetic LAS generator and regression tests.
- Selected project name **LASer**, repository `inimodo/LASer`, and MIT license for the project's original code. Upstream models retain their separate licenses.

## Verified

- 10 core unit tests passed in the development environment (tile sampling, class mapping, spatial clustering, coordinate alignment/projection, UV rasterization, photo visibility, orthophoto surface filtering and workflow inputs).
- Python source compiled and original setup shell scripts passed syntax checks.
- Initial prototype ZIP was validated.

## Not yet verified / limitations

- End-to-end NKSR execution on RTX 5080, optional RandLA-Net inference and real-campus outputs remain untested.
- GeoTIFF raster I/O, xatlas/GLB output and engine import require actual integration tests.
- Aerial imagery cannot recover accurate vertical facades. Uncovered surfaces use LAS RGB or neutral gray.
- Building parts crossing tile boundaries may need grouping; architectural refinement and seam welding are not yet implemented.
- Simplified installer and rebranding were started locally but have not been validated or published. No files have been pushed to the GitHub repository.

## Next steps

1. Finalize and test the isolated Windows/WSL2 installer; add a concise README.
2. Run the synthetic test and a 30 m representative campus crop on the target GPU.
3. Validate orthophoto alignment, inspect geometry and textures, then benchmark tile size, voxel resolution, GPU/CPU RAM and output performance.
4. Verify engine import and LODs; fix discovered defects before publishing a stable release.

**Maintenance rule:** Replace outdated status and test results after each change. Keep this document within two pages; use Git history for older details.
