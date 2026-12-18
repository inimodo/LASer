"""Read local ECW / TIFF tiles. Keep external GDAL plugins out of Rasterio's process."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
from affine import Affine
from pyproj import CRS
from pyproj.exceptions import CRSError
import rasterio
from rasterio.errors import NotGeoreferencedWarning, RasterioIOError
from rasterio.windows import Window

EXTENSIONS = {'.tif', '.tiff', '.ecw'}


def sources(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Orthophoto path does not exist: {path}')
    files = sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else list(path.parent.iterdir())
    siblings = {(p.parent, p.name.casefold()): p for p in files}
    images = [p for p in files if p.suffix.lower() in EXTENSIONS] if path.is_dir() else [path]
    if not images or any(p.suffix.lower() not in EXTENSIONS for p in images):
        raise ValueError(f'Select an ECW, GeoTIFF or folder of these images: {path}')
    for image in images:
        def sidecar(ext):
            return siblings.get((image.parent, (image.stem + ext).casefold()))
        world = sidecar('.eww' if image.suffix.lower() == '.ecw' else '.tfw') or sidecar('.wld')
        yield image, world, sidecar('.prj')


def world_transform(path):
    """World files use column/row vectors and the CENTER of the upper left pixel."""
    try:
        a, d, b, e, c, f = map(float, path.read_text(encoding='utf-8-sig').split())
        transform = Affine(a, b, c, d, e, f) * Affine.translation(-.5, -.5)
        if not np.isfinite(transform).all() or transform.is_degenerate:
            raise ValueError('singular or nonfinite transform')
        return transform
    except ValueError as exc:
        raise ValueError(f'Invalid world file {path}. Expected six numbers A D B E C F.') from exc


def _gdal_bins():
    if os.getenv('LASER_GDAL_BIN'):
        yield Path(os.environ['LASER_GDAL_BIN'].strip('"'))
        return
    if os.name == 'nt' and os.getenv('LOCALAPPDATA'):
        yield Path(os.environ['LOCALAPPDATA']) / 'LASer' / 'ecw-3.11.4' / 'osgeo'
    if exe := shutil.which('gdalinfo'):
        yield Path(exe).parent
    if os.name == 'nt':
        root = Path(os.environ.get('ProgramFiles', r'C:\Program Files'))
        for folder in sorted(root.glob('QGIS*'), reverse=True):
            yield folder / 'bin'
        for folder in ('OSGeo4W', 'OSGeo4W64'):
            yield Path(root.anchor) / folder / 'bin'


def _gdal(folder, tool, *args):
    env = os.environ.copy()
    env['PATH'] = str(folder) + os.pathsep + env.get('PATH', '')
    # QGIS and OSGeo4W launchers normally set these variables.
    for key, rel in [('GDAL_DRIVER_PATH', 'gdalplugins'), ('GDAL_DATA', 'share/gdal'), ('PROJ_DATA', 'share/proj')]:
        if (folder.parent / rel).is_dir():
            env[key] = str(folder.parent / rel)
    for key, rel in [('GDAL_DRIVER_PATH', 'gdalplugins'), ('GDAL_DATA', 'data/gdal'), ('PROJ_DATA', 'data/proj')]:
        if (folder / rel).is_dir():
            env[key] = str(folder / rel)
    if 'PROJ_DATA' in env:
        env['PROJ_LIB'] = env['PROJ_DATA']
    exe = folder / (tool + ('.exe' if os.name == 'nt' else ''))
    run = subprocess.run([str(exe), '--config', 'GDAL_PAM_ENABLED', 'NO', *map(str, args)],
                         env=env, capture_output=True, encoding='utf-8', errors='replace', timeout=120)
    if run.returncode:
        raise RuntimeError(run.stderr.strip()[-600:] or f'{tool} exit {run.returncode}')
    return run.stdout


def _external_metadata(image, cause):
    errors = [str(cause)]
    for folder in dict.fromkeys(_gdal_bins()):
        if not folder.is_dir():
            continue
        try:
            meta = json.loads(_gdal(folder, 'gdalinfo', '-json', image))
            # Verify that both tools can read the file before a long reconstruction.
            _external_window(folder, image, 0, 0, 1, 1)
            return folder, meta
        except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
    raise RuntimeError(
        f'Cannot decode {image.name}. Run setup_ecw.cmd or install GDAL with ECW support (QGIS/OSGeo4W with the '
        'ECW plugin). Verify gdalinfo can open this file. Set LASER_GDAL_BIN to its bin folder and '
        'restart ComfyUI, or supply decoded GeoTIFFs in a separate folder. ' + errors[-1][:600]) from cause


def _external_window(folder, image, x, y, width, height):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'window.tif'
        _gdal(folder, 'gdal_translate', '-q', '-of', 'GTiff', '-srcwin', x, y, width, height, image, target)
        with rasterio.open(target) as ds:
            return _pixels(ds, Window(0, 0, width, height))


def _pixels(ds, window):
    names = [c.name.lower() for c in ds.colorinterp]
    rgb = ('red', 'green', 'blue')
    bands = ([names.index(c)+1 for c in rgb] if all(c in names for c in rgb)
             else [1, 2, 3] if ds.count >= 3 else [1])
    data = ds.read(bands, window=window, masked=True)
    pixels = np.moveaxis(data.filled(0), 0, 2).astype(np.float32)
    valid = ~np.ma.getmaskarray(data).any(axis=0) & np.isfinite(pixels).all(axis=2)
    if 'alpha' in names:
        valid &= ds.read(names.index('alpha')+1, window=window) > 0
    if np.issubdtype(data.dtype, np.integer):
        pixels /= np.iinfo(data.dtype).max
    if len(bands) == 1:
        pixels = np.repeat(pixels, 3, axis=2)
    pixels[~valid] = 0
    return np.clip(pixels, 0, 1), valid


@dataclass
class Raster:
    path: Path
    width: int
    height: int
    transform: Affine
    crs: CRS
    external: Path | None
    georeference: str

    @classmethod
    def open(cls, image, world, prj):
        external = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', NotGeoreferencedWarning)
                with rasterio.open(image) as ds:
                    width, height, transform, crs = ds.width, ds.height, ds.transform, ds.crs
                    if image.suffix.lower() == '.ecw':
                        _pixels(ds, Window(0, 0, 1, 1))
        except RasterioIOError as exc:
            if image.suffix.lower() != '.ecw':
                raise
            external, meta = _external_metadata(image, exc)
            width, height = meta['size']
            transform = Affine.from_gdal(*meta['geoTransform']) if 'geoTransform' in meta else None
            crs = meta.get('coordinateSystem', {}).get('wkt')
        # ECW headers can contain LOCAL_CS and approximate coordinates. The survey
        # sidecars are authoritative. For TIFF retain embedded metadata when present.
        ecw = image.suffix.lower() == '.ecw'
        used = []
        if world and (ecw or not transform or transform.is_identity):
            transform = world_transform(world)
            used.append(world.name)
        if prj and (ecw or not crs):
            try:
                crs = prj.read_text(encoding='utf-8-sig').strip()
            except UnicodeDecodeError:
                crs = prj.read_text(encoding='cp1252').strip()
            used.append(prj.name)
        if not crs or not transform or transform.is_degenerate or (transform.is_identity and not world):
            raise ValueError(f'{image.name} needs a valid CRS and affine transform. Keep the matching '
                             '.eww and .prj beside the ECW or supply a georeferenced GeoTIFF.')
        try:
            crs = CRS.from_user_input(crs)
            if not (crs.is_projected or crs.is_geographic):
                raise ValueError('unknown local coordinate system')
        except (ValueError, CRSError) as exc:
            raise ValueError(f'Invalid image CRS for {image.name}. Check its .prj file.') from exc
        return cls(image, width, height, transform, crs, external, ' + '.join(used) or 'embedded')

    def read(self, x, y, width, height):
        if self.external:
            return _external_window(self.external, self.path, x, y, width, height)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', NotGeoreferencedWarning)
            with rasterio.open(self.path) as ds:
                return _pixels(ds, Window(x, y, width, height))
