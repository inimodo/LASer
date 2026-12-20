"""Use native CUDA for the UV pass even with CPU geometry, if available."""
from campus_core import raster_surface


class TextureRasterizer:
    def __init__(self, mode, ordinal=0):
        self.mode = mode
        self.device = None
        self.reason = ''
        if mode != 'CPU':
            try:
                import warp as wp
                wp.config.quiet = True
                wp.init()
                if wp.is_cuda_available():
                    self.device = wp.get_device(f'cuda:{ordinal}')
                else:
                    if mode == 'CUDA required':
                        raise RuntimeError('No CUDA device available to NVIDIA Warp')
                    self.reason = 'No CUDA device available to NVIDIA Warp'
                    self.device = wp.get_device('cpu')
            except Exception as exc:
                self._unavailable(exc)

    def _unavailable(self, exc):
        if self.mode == 'CUDA required':
            raise RuntimeError(f'CUDA atlas baking unavailable. Rerun setup_windows.cmd and check '
                               f'the NVIDIA driver or select CPU. {exc}') from exc
        self.reason = str(exc)
        self.device = None
        print(f'Automatic atlas selection: using CPU ({exc})', flush=True)

    @property
    def name(self):
        if self.device is None:
            return 'CPU'
        return f'CUDA · {self.device.name} ({self.device})' if self.device.is_cuda else 'CPU (Warp)'

    def __call__(self, vertices, faces, uv, size, *, row_start=0, rows=None):
        if self.device is not None:
            try:
                from cuda_atlas import rasterize
                return rasterize(vertices, faces, uv, size, self.device, row_start=row_start, rows=rows)
            except Exception as exc:
                self._unavailable(exc)
        return raster_surface(vertices, faces, uv, size, return_normals=True, row_start=row_start, rows=rows)


class ColorLookup:
    """Search dense scan colors on CUDA, with exact CPU handling of distant texels."""
    def __init__(self, points, rasterizer):
        self.points = points
        self.rasterizer = rasterizer
        self.gpu = self.cpu = None
        self.cuda_hits = 0

    def _cpu(self, targets, distance):
        import numpy as np
        from scipy.spatial import cKDTree
        from campus_core import cpu_threads
        if self.cpu is None:
            self.cpu = cKDTree(self.points)
        d, idx = self.cpu.query(targets, workers=cpu_threads(), distance_upper_bound=distance)
        return np.where(np.isfinite(d), idx, -1)

    def query(self, targets, distance):
        import numpy as np
        device = getattr(self.rasterizer, 'device', None)
        if device is not None and device.is_cuda:
            try:
                from cuda_atlas import SampleIndex
                if self.gpu is None:
                    self.gpu = SampleIndex(self.points, device)
                radius = min(distance, 1.6)
                idx = self.gpu.query(targets, radius)
            except Exception as exc:
                self.rasterizer._unavailable(exc)
                self.gpu = None
            else:
                missed = idx < 0
                self.cuda_hits += int(len(idx)-np.count_nonzero(missed))
                if distance > radius and missed.any():
                    idx[missed] = self._cpu(targets[missed], distance)
                return idx
        return self._cpu(targets, distance)
