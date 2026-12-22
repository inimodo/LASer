<img src="docs/laser.png" alt="LASer" width="216">

**Windows 11 x64 · LiDAR to one packed Blender scene.** Processing stays local. Orthophotos are optional.

### Install or update

1. Install **[Python 3.15.3 x64](https://www.python.org/downloads/release/python-3153/)** and **[Blender 4.x or 5.x](https://www.blender.org/download/)**. For a portable Blender install, set `LASER_BLENDER` to the full path of `blender.exe`.
2. Put the repository in `ComfyUI\custom_nodes\LASer` or a writable standalone folder. Run **`setup_windows.cmd`** and wait for **Ready**. ComfyUI keeps its own Python.
3. Restart ComfyUI and **load a fresh workflow**. Old graphs and format arguments have been retired. For ECW, see [reader setup and licensing](docs/guide.md#ecw-and-geotiff-folders).

### Aerial LAS or LAZ

Open **[laser_city.json](workflows/laser_city.json)**. In **00**, select a metric scan with complete roofs and nearby ground. Start with **Detailed**. Try **Maximum** on a dense crop for finer sampling and textures up to 8192 px. Leave the imagery fields blank unless you have aligned photos.

Unlabelled scans use a pretrained aerial network that setup installs. Node **02** reports it as **IGN FRACTAL RandLA-Net**.

Check **03** for classified objects, **04** for measured wall coverage and **05** for accepted models and exclusion reasons. Run **07** to save. Windows and cornices need side returns. Hidden surfaces are estimates.

### Mobile LAS or ROS1 bag

Open **[laser_scene.json](workflows/laser_scene.json)**. For a drive, start with `bag_frame_limit=30`, then use `0` for all frames. Set `bag_metadata` to the matching Ouster JSON for raw packets. [Motion and calibration](docs/guide.md#car-scans)

### In Blender

Open **`scene.blend`**. Expand Buildings, Plants, Vehicles, Terrain or Street furniture in the Outliner. Subcategories are shape estimates. Find **LASer manifest.json** in the Text Editor and the aerial **classes.png** in the Image Editor. The scene opens in Solid mode. Use Material Preview to see packed textures.

**Without ComfyUI** · Drag a file onto `run_windows.cmd` or run `.\run_windows.cmd "C:\Scans\site.las"` in PowerShell.

[Project handoff](docs/HANDOFF.md) · [Windows guide, GPUs and troubleshooting](docs/guide.md) · [Test status](PROGRESS.md)
