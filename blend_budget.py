"""Plan the combined Blender texture footprint. No Blender or worker dependencies."""
from collections import Counter

MIB = 1024**2
DEFAULT_BUDGET_MIB = 3072


def mip_bytes(width, height):
    """Estimate RGBA8 residency including the mip chain, independent of PNG compression."""
    total = 0
    while True:
        total += 4 * width * height
        if width == height == 1:
            return total
        width, height = max(1, width//2), max(1, height//2)


def fit(size, edge):
    longest = max(size)
    if longest <= edge:
        return size
    return tuple(max(1, round(n*edge/longest)) for n in size)


def building_image(record):
    # A deduplicated image can be shared by different types of objects.
    return any(obj['name'].startswith('building_') for obj in record['objects'])


def image_limit(plan, record):
    return plan['max_edge_px'] if building_image(record) else plan['standard_edge_px']


def texture_plan(sizes, budget_mib=DEFAULT_BUDGET_MIB, *, buildings=None):
    """Allow buildings twice the linear resolution under a shared scene budget."""
    if buildings is None:
        counts = Counter((size, False) for size in sizes)
    else:
        counts = Counter(zip(sizes, buildings, strict=True))
    if not counts or any(min(size) < 1 for size, _ in counts):
        raise ValueError('Expected at least one valid Blender texture.')
    if budget_mib < 0:
        raise ValueError('Blender texture budget cannot be negative.')

    initial = sum(n*mip_bytes(*size) for (size, _), n in counts.items())
    resize = budget_mib > 0 and initial > budget_mib*MIB
    prioritize = resize and len({building for _, building in counts}) > 1

    def limit(edge, building):
        return edge if building or not prioritize else max(1, edge//2)

    def usage(edge):
        return sum(n*mip_bytes(*fit(size, limit(edge, building)))
                   for (size, building), n in counts.items())

    edge = max(max(size) for size, _ in counts)
    if resize:
        low, high = 1, edge * (2 if prioritize else 1)
        if usage(low) > budget_mib*MIB:
            raise ValueError('Too many textures for the Blender budget. Use a smaller scan.')
        while high-low > 1:
            mid = (low+high)//2
            if usage(mid) <= budget_mib*MIB:
                low = mid
            else:
                high = mid
        edge = low if low < 64 else low//16*16
    return dict(budget_mib=budget_mib, texture_count=sum(counts.values()),
                max_edge_px=max(min(max(size), limit(edge, b)) for size, b in counts),
                standard_edge_px=limit(edge, False),
                resized=sum(n for (size, b), n in counts.items() if max(size) > limit(edge, b)),
                estimated_original_bytes=initial, estimated_texture_bytes=usage(edge))


def describe(plan):
    return (f'Blender textures including mipmaps (estimate): '
            f'{plan["estimated_original_bytes"]/MIB:.1f} -> {plan["estimated_texture_bytes"]/MIB:.1f} MiB. '
            f'{plan["resized"]} of {plan["texture_count"]} resized. Opens in Solid mode.')


def record_textures(info, plan, records):
    info['blend_from_local_xyz'] = ['x', 'y', 'z']
    info['blend_textures'] = plan
    info['blend_viewport'] = 'Solid with vertex colors'
    packed = {}
    for record in records:
        edge = min(max(record['size']), image_limit(plan, record))
        for obj in record['objects']:
            packed[obj['name']] = edge
    for asset in info['assets']:
        asset['blender_texture_size'] = packed[asset['name']]
