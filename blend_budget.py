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


def texture_plan(sizes, budget_mib=DEFAULT_BUDGET_MIB):
    """Use one common edge limit to preserve detail on smaller assets and tile seams."""
    counts = Counter(sizes)
    if not counts or any(min(size) < 1 for size in counts):
        raise ValueError('Expected at least one valid Blender texture.')
    if budget_mib < 0:
        raise ValueError('Blender texture budget cannot be negative.')

    def usage(edge):
        return sum(n*mip_bytes(*fit(size, edge)) for size, n in counts.items())

    edge = max(max(size) for size in counts)
    initial = usage(edge)
    if budget_mib and initial > budget_mib*MIB:
        low, high = 1, edge
        if usage(low) > budget_mib*MIB:
            raise ValueError('Too many textures for the Blender budget. Use a smaller scan.')
        while high-low > 1:
            mid = (low+high)//2
            if usage(mid) <= budget_mib*MIB:
                low = mid
            else:
                high = mid
        edge = low if low < 64 else low//16*16
    return dict(budget_mib=budget_mib, texture_count=sum(counts.values()), max_edge_px=edge,
                resized=sum(n for size, n in counts.items() if max(size) > edge),
                estimated_original_bytes=initial, estimated_texture_bytes=usage(edge))


def describe(plan):
    return (f'Blender textures including mipmaps (estimate): '
            f'{plan["estimated_original_bytes"]/MIB:.1f} -> {plan["estimated_texture_bytes"]/MIB:.1f} MiB. '
            f'{plan["resized"]} of {plan["texture_count"]} resized. Opens in Solid mode.')
