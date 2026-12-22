"""Find or install the pretrained aerial LiDAR weights. Only the installer uses the network."""
import argparse
import hashlib
import os
from pathlib import Path
import urllib.request

FILE = 'FRACTAL-LidarHD_7cl_randlanet.ckpt'
REVISION = '6ef0c46e11ab7fa9d20f3d9e39986c46dbd3814e'
URL = f'https://huggingface.co/IGNF/FRACTAL-LidarHD_7cl_randlanet/resolve/{REVISION}/{FILE}'
SHA256 = '58baca3fbc00af2fa4af2a26cea345c08decbbba0215d21d6640c412a42e8cd1'


def weights_path():
    """LASER_AERIAL_MODEL overrides the shared per-user location."""
    chosen = os.environ.get('LASER_AERIAL_MODEL', '').strip().strip('"')
    if chosen:
        return Path(chosen)
    home = os.environ.get('LOCALAPPDATA') or Path.home()/'.local'/'share'
    return Path(home)/'LASer'/'models'/FILE


def verified(path):
    path = Path(path)
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256


def install(path=None, source=URL):
    path = Path(path or weights_path())
    if verified(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name+'.part')
    with urllib.request.urlopen(source, timeout=60) as response:
        partial.write_bytes(response.read())
    if not verified(partial):
        partial.unlink()
        raise RuntimeError(f'The downloaded model does not match its published checksum: {source}')
    partial.replace(path)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', action='store_true', help='Download 13 MB from Hugging Face (Etalab 2.0)')
    if parser.parse_args().install:
        install()
    print('Aerial model:', weights_path() if verified(weights_path()) else 'not installed')
