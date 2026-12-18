"""Create a separate, low-memory copy of an existing LASer Blender export."""
import argparse
from pathlib import Path
import subprocess

from blend_budget import DEFAULT_BUDGET_MIB
from scene_export import find_blender, run_blender


def recover(source, budget_mib=DEFAULT_BUDGET_MIB):
    source = Path(source).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != '.blend':
        raise ValueError('Drag an existing LASer .blend file onto recover_blend.cmd.')
    if budget_mib < 0:
        raise ValueError('Choose a nonnegative texture budget in MiB.')
    blender = find_blender()
    if not blender:
        raise RuntimeError('Install the same or a newer Blender version and set LASER_BLENDER if needed.')
    destination = source.with_name(source.stem + '_safe.blend')
    suffix = 2
    while destination.exists():
        destination = source.with_name(f'{source.stem}_safe_{suffix}.blend')
        suffix += 1
    print(f'Opening in background with {blender}', flush=True)
    run_blender(blender, 'recover', source, destination, budget_mib)
    print(f'Open this copy in Blender: {destination}')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='Path to an existing LASer scene.blend')
    parser.add_argument('budget_mib', type=int, nargs='?', default=DEFAULT_BUDGET_MIB,
                        help='Combined texture budget in MiB. 0 keeps full resolution.')
    options = parser.parse_args()
    try:
        recover(options.source, options.budget_mib)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Recovery failed. The original file is unchanged.\n{exc}\n')
