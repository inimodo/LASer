"""Native aerial presets, shared by ComfyUI and the Windows launcher."""
QUALITY = {
    'Detailed': dict(voxel_m=.075, triangle_budget=480000, max_points_per_tile=800000, texture_size='4096'),
    'Maximum': dict(voxel_m=.05, triangle_budget=900000, max_points_per_tile=1200000, texture_size='8192'),
    'Preview': dict(voxel_m=.12, triangle_budget=180000, max_points_per_tile=400000, texture_size='1024'),
}
