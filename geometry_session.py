"""One local geometry process per scan. Use the existing in-process path for WSL."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def helper_python():
    exe = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    return Path(sys.prefix) / 'geometry' / exe


@contextmanager
def geometry_session(args, spool):
    options = {k: getattr(args, k) for k in (
        'method', 'device', 'voxel', 'tile_size', 'max_gap', 'triangle_budget', 'lods')}
    options['clean_objects'] = getattr(args, 'clean_objects', False)
    options['street_lidar'] = getattr(args, 'street_lidar', False)
    if sys.version_info < (3, 14):
        from geometry_worker import GeometryBuilder
        yield GeometryBuilder(**options)
        return

    python = helper_python()
    if not python.is_file():
        raise FileNotFoundError(f'Missing geometry helper at {python}. Rerun setup_windows.cmd.')
    script = Path(__file__).with_name('geometry_worker.py')
    cmd = [str(python), '-E', '-s', '-X', 'utf8', str(script), str(spool), json.dumps(options)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding='utf-8', errors='replace') as proc:
        def build(points, key, terrain, *, shell=None):
            # One request at a time. Never pickle objects across Python versions.
            np.save(spool / 'points.npy', points, allow_pickle=False)
            if shell is not None:
                np.savez(spool / 'shell.npz', vertices=shell[0], faces=shell[1])
            print(json.dumps([key, terrain, shell is not None]), file=proc.stdin, flush=True)
            for line in proc.stdout:
                if line.startswith('LASER_RESULT '):
                    levels = json.loads(line.split(' ', 1)[1])
                    if levels is None:
                        return None
                    if not levels:
                        return {}
                    with np.load(spool / 'geometry.npz', allow_pickle=False) as data:
                        return {lod: tuple(data[f'{name}{lod}'] for name in ('v', 'f', 'uv'))
                                for lod in levels}
                if line.strip():
                    print(line.rstrip(), flush=True)
            raise RuntimeError(f'Geometry helper exited with code {proc.wait()}. See worker log.')

        try:
            yield build
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
