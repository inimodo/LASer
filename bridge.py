"""Standard-library-only bridge from ComfyUI to the isolated LASer workers."""
from collections import deque
import os
from pathlib import Path
import queue
import subprocess
import threading
import uuid

ROOT = Path(__file__).resolve().parent
OUTPUT_MODES = ['scene-glb', 'scene-obj', 'scene-blend', 'scene-unity', 'tiles-glb', 'tiles-obj', 'tiles', 'all']


def clean(value):
    return value.strip().strip('"')


def _native_worker():
    if os.name == 'nt':
        root = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
        return root / 'LASer' / 'worker-3.15.3' / 'Scripts' / 'python.exe'
    return Path.home() / 'campus-env' / 'bin' / 'python'


def _compact_worker_mode(method, worker_python):
    if os.name == 'nt' and (worker_python.startswith('/') or (method == 'NKSR' and not worker_python)):
        return 'WSL2'
    return 'native'


def wsl_prefix(distro):
    return ['wsl.exe', '-d', distro, '--exec']


def _decode(data):
    if b'\x00' in data:
        return data.decode('utf-16-le', errors='replace').strip('\ufeff\r\n ')
    return data.decode('utf-8', errors='replace').strip()


def wsl_output(distro, *command):
    try:
        proc = subprocess.run(wsl_prefix(distro) + list(command), capture_output=True, timeout=30)
        value = _decode(proc.stdout)
        if proc.returncode == 0 and value:
            return value
        reason = _decode(proc.stderr) or value or f'exit code {proc.returncode}'
    except (OSError, subprocess.TimeoutExpired) as exc:
        reason = str(exc)
    raise RuntimeError(
        f'WSL2 worker check failed for "{distro}" ({command[0]}): {reason[:500]}\n'
        'For native Windows select Poisson, use native mode and clear worker_python. '
        'For NKSR check wsl -l -v, select the installed distro and run setup_wsl.sh there. '
        'No reconstruction method was substituted.')


def wslpath(value, distro):
    if not value or str(value).startswith('/'):
        return str(value)
    return wsl_output(distro, 'wslpath', '-a', '-u', str(Path(value).resolve()))


def interpreter(worker_python='', distro=None):
    python = clean(worker_python)
    if distro is not None:
        if os.name != 'nt':
            raise RuntimeError('WSL2 needs Windows-hosted ComfyUI. Select native Poisson otherwise.')
        if not distro.strip():
            raise ValueError('Enter the distribution shown by wsl -l -v.')
        if not python:
            python = wsl_output(distro, 'printenv', 'HOME') + '/campus-env/bin/python'
        return wsl_prefix(distro) + [python]
    exe = Path(python).expanduser() if python else _native_worker()
    if not exe.is_file():
        raise FileNotFoundError(f'No native worker at {exe}. Run setup_windows.cmd and leave '
                                'worker_python blank, or set it to the worker executable.')
    # Ignore the portable ComfyUI Python configuration, including PYTHONHOME.
    return [str(exe.resolve() if os.name == 'nt' else exe.absolute()), '-E', '-s', '-X', 'utf8']


def temp_root():
    import folder_paths
    root = Path(folder_paths.get_temp_directory()) / 'laser'
    root.mkdir(exist_ok=True, parents=True)
    return root


def run_logged(stage, cmd):
    """Keep reading during cancellation checks, even when the worker is quiet."""
    log = temp_root() / f'{stage}-{uuid.uuid4().hex[:10]}.log'
    tail = deque(maxlen=3)
    errors = deque(maxlen=3)
    messages = queue.Queue()
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted as check_interrupt
        from comfy.utils import ProgressBar
    except ImportError:
        check_interrupt = None
    bar = None
    with log.open('w', encoding='utf-8') as stream:
        def record(text):
            print(f'[LASer/{stage}] {text}', flush=True)
            print(text, file=stream, flush=True)

        record(f'Log: {log}')
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace')
        except OSError as exc:
            record(str(exc))
            raise RuntimeError(f'{stage}: could not start worker. {exc}\nLog: {log}') from exc

        def read():
            try:
                for line in proc.stdout:
                    messages.put(line.rstrip())
            finally:
                messages.put(None)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            while True:
                if check_interrupt:
                    check_interrupt()
                try:
                    line = messages.get(timeout=.25)
                except queue.Empty:
                    continue
                if line is None:
                    break
                record(line)
                if line:
                    tail.append(line)
                    if 'Error:' in line or ' FAILED ' in line or line.startswith(('Warning:', 'Missing or incompatible:')):
                        errors.append(line)
                if check_interrupt and line.startswith('LASER_PROGRESS '):
                    _, done, total, _ = line.split(' ', 3)
                    if bar is None:
                        bar = ProgressBar(int(total))
                    bar.update_absolute(int(done), int(total))
            if proc.wait():
                if tail and errors and tail[-1] != errors[-1]:
                    errors.append(tail[-1])
                detail = '\n'.join(errors or tail)[-1200:]
                raise RuntimeError(f'LASer {stage} failed (exit {proc.returncode}).\n{detail}\nLog: {log}')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            reader.join(timeout=2)
            if not reader.is_alive():
                proc.stdout.close()
    return log
