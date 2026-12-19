"""Use native CUDA for the UV pass even with CPU geometry, if available."""
from campus_core import raster_surface


class TextureRasterizer:
    def __init__(self, mode):
        self.mode = mode
        self.device = None
        self.reason = ''
        if mode != 'CPU':
            try:
                import warp as wp
                wp.config.quiet = True
                wp.init()
                if wp.is_cuda_available():
                    self.device = wp.get_device('cuda:0')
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
        return f'CUDA · {self.device.name}' if self.device.is_cuda else 'CPU (Warp)'

    def __call__(self, vertices, faces, uv, size, *, row_start=0, rows=None):
        if self.device is not None:
            try:
                from cuda_atlas import rasterize
                return rasterize(vertices, faces, uv, size, self.device, row_start=row_start, rows=rows)
            except Exception as exc:
                self._unavailable(exc)
        return raster_surface(vertices, faces, uv, size, return_normals=True, row_start=row_start, rows=rows)
