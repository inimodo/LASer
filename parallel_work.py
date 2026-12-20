"""Bound concurrent geometry work and isolate each CUDA device's context and image cache."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import multiprocessing

from campus_core import cpu_threads, thread_limit


@contextmanager
def geometry_workers(count):
    # A full-resolution roof can need several GB of temporary storage.
    cores = cpu_threads()
    workers = min(4, max(1, cores//4), max(1, count))
    if workers == 1:
        yield map
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def distribute(fn, items):
            def limited(item):
                token = thread_limit.set(cores//workers)
                try:
                    return fn(item)
                finally:
                    thread_limit.reset(token)
            return pool.map(limited, items)
        yield distribute


def cuda_cards(mode):
    if mode == 'CPU':
        return []
    try:
        import warp as wp
        wp.config.quiet = True
        wp.init()
        return [(card.ordinal, max(1, card.sm_count)) for card in wp.get_cuda_devices()]
    except Exception:
        # Single-device initialization handles required CUDA and CPU fallback.
        return []


def distribute_atlases(assets, cards):
    """Use CUDA multiprocessor counts as relative weights. Keep an object's LODs together."""
    cards = sorted(cards, key=lambda x: -x[1])[:len(assets)]
    jobs = {gpu: [] for gpu, _ in cards}
    loads = dict.fromkeys(jobs, 0)
    def cost(i):
        item = assets[i]
        return max(1, item.get('triangles', 0)) + (100000 if item['class'] == 'building' else 0)
    for i in sorted(range(len(assets)), key=cost, reverse=True):
        gpu, _ = min(cards, key=lambda pair: loads[pair[0]]/pair[1])
        jobs[gpu].append(i)
        loads[gpu] += cost(i)
    for ids in jobs.values():
        ids.sort()
    return jobs


def _device_job(args, work, gpu, ids, threads):
    from stage_worker import read_info, bake_batch
    from acceleration import TextureRasterizer
    thread_limit.set(threads)
    info = read_info(args.mesh_folder)
    info['assets'] = [info['assets'][i] for i in ids]
    atlas = TextureRasterizer(args.acceleration, gpu)
    return bake_batch(args, work, info, atlas, preview=0 in ids)


def parallel_bake(args, work, info, cards):
    """Pass just IDs and paths between processes. Merge results in original order."""
    jobs = distribute_atlases(info['assets'], cards)
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(_device_job, args, work, gpu, ids, max(1, cpu_threads()//len(jobs)))
                   for gpu, ids in jobs.items()]
        batches = [f.result() for f in futures]
    merged = dict(batches[0], assets=info['assets'])
    for ids, batch in zip(jobs.values(), batches):
        for i, asset in zip(ids, batch['assets']):
            merged['assets'][i] = asset
        for raster, row in zip(merged.get('orthophotos', []), batch.get('orthophotos', [])):
            raster['used'] |= row['used']
    merged['atlas_device'] = ' + '.join(batch['atlas_device'] for batch in batches)
    merged['warnings'] = list(dict.fromkeys(w for batch in batches for w in batch['warnings']))
    reasons = [b['atlas_cpu_reason'] for b in batches if b.get('atlas_cpu_reason')]
    if reasons:
        merged['atlas_cpu_reason'] = ' / '.join(reasons)
    return merged
