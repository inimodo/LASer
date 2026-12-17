# LASer — Agent Instructions

## Project

LASer is a local LiDAR-to-3D reconstruction pipeline for ComfyUI. It converts LAS/LAZ scans and georeferenced orthophotos into optimized, textured 3D assets for Unreal Engine, Unity and Blender.

## Working rules

1. Read `TASK.md` and `PROGRESS.md` before starting work. Follow the user's latest instructions and the project scope.
2. Keep the installation simple. Use isolated worker environments; never modify the user's existing ComfyUI Python environment unnecessarily.
3. Keep processing local by default. Never upload scan files, photographs, credentials or model outputs without explicit approval.
4. Prefer modular, readable Python, clear error messages, deterministic processing where practical, and bounded memory usage for large scans.
5. Preserve source coordinate systems, scale, texture alignment and asset placement. Record any transforms in the output manifest.
6. Use AI for geometry reconstruction and semantic segmentation where it adds value. Do not silently substitute non-AI methods or present inferred geometry as measured ground truth.
7. Keep existing workflows compatible when practical. Document migrations and breaking changes.
8. Test changed code. Distinguish unit tests from real GPU, dataset and engine integration tests. Never claim an unexecuted test passed.
9. Respect model, dataset and dependency licenses. Do not bundle third-party weights, proprietary scans or private data without permission.

## Project documentation

- `README.md`: installation, quick start and known limitations.
- `TASK.md`: goal, requirements, priorities and acceptance criteria.
- `PROGRESS.md`: current state, completed work, test results, blockers and next steps.

**Update `PROGRESS.md` after every meaningful change and before ending a work session.** Keep it current rather than appending an unlimited history. Keep each of `AGENTS.md`, `TASK.md` and `PROGRESS.md` within two pages; move optional detail to `docs/`.

Do not commit generated assets, input scans, model weights, secrets, virtual environments, caches or machine-specific paths. Use `.gitignore` and a small synthetic dataset for public examples.
