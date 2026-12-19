<img src="docs/laser.png" alt="LASer" width="216">

**Windows 11 x64 · LiDAR to textured 3D scenes.** Processing stays local. Orthophotos are optional.

### Install or update

1. Install standard **[Python 3.15.3 x64](https://www.python.org/downloads/release/python-3153/)** or run `py install 3.15.3` with Python Install Manager.
2. Place the whole repository in `ComfyUI\custom_nodes\LASer` or a writable standalone folder. Run **`setup_windows.cmd`** and wait for **Ready**. ComfyUI keeps its own Python.
3. For ECW, see [reader setup and licensing](docs/guide.md#ecw-and-geotiff-folders). Restart ComfyUI and load a fresh graph. Saved workflows retain their old processing.

### Aerial LAS or LAZ

Open **[laser_city.json](workflows/laser_city.json)**. In **00**, set `scan_path` to a metric scan with complete roofs and nearby ground. Leave `orthophotos` blank or select an ECW or GeoTIFF folder. Keep `preview_tiles=0` for the whole crop.

1. Check **03** for local AI classifications and individual objects. **04** fits dense surfaces to each object. Window recesses and ledges need side returns. Hidden walls and bases are estimates.
2. **05** excludes uncertain, open, detached and unsupported objects. Ground and roads are open surfaces. Review the class map before baking.
3. **07** shows the scene path. Check `classes.png` and `manifest.json` for accepted classes, confidence and exclusions. [Settings and limits](docs/guide.md#city-ai)

### Mobile LAS or ROS1 bag

Open **[laser_scene.json](workflows/laser_scene.json)** for the original workflow. Select **Street LiDAR** for mobile LAS. For [car recordings](docs/guide.md#car-scans) start with `bag_frame_limit=30`, then use `0` for all frames. Set `bag_metadata` to the matching Ouster JSON for raw packets.

### Output

Choose `scene-blend` for a packed **Blender 4.x or 5.x** file, `scene-unity` for a Unity Built-in project, or [GLB, OBJ and tile modes](docs/guide.md#output-choices). GLB has a 4 GiB limit. [Blender memory and recovery](docs/guide.md#blender-memory-and-recovery)

**PowerShell** · `.\run_windows.cmd --city "C:\Scans\site.las" scene-blend`

[Windows guide, debugging, GPU and licenses](docs/guide.md) · [Test status](PROGRESS.md)
