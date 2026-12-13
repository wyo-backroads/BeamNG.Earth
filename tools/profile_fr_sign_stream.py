"""Time one cold sign build and two revisit reads in a fresh output cache.

Input maps and elevation use the selected normal data cache. Each invocation
runs one worker equivalent. This measures server work, not client render time.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))


def memory():
    """The watchdog counts PSS on Linux. Also report RSS and high water if available."""
    result = {}
    for file in ('status', 'smaps_rollup'):
        try:
            for line in (Path('/proc/self')/file).read_text().splitlines():
                name, _, value = line.partition(':')
                if name in ('Pss', 'VmRSS', 'VmHWM'):
                    result[name+'_MiB'] = round(int(value.split()[0])/1024., 1)
        except OSError:
            pass
    return result


def profile(args):
    import blockworker
    import dem
    import geodesy
    import grading
    import mapdata
    import netfetch
    import revisit
    import roads
    import signstream
    lat, lon = args.at
    frame = geodesy.EnuFrame(lat, lon)
    md = mapdata.MapData(str(args.cache), release=args.release, use_switch=True,
                         fetcher=netfetch.Fetcher(offline=not args.fetch))
    terrain = dem.Dem(str(args.cache/'dem'), fetch_workers=2, fetcher=md.fetcher)

    def raw(la, lo):
        return terrain.sample(la, lo, grading.PROFILE_ZOOM)

    grader = grading.Grader(frame, md, raw)
    grader.tunnel_raw, grader.dem = raw, terrain

    def elev(la, lo):
        return grader.apply(la, lo, raw(la, lo)+grading.terrain_bumps(la, lo, grader), grading.ROAD_LIFT)

    def cell(k):
        return md.cell(k, layers=('roads',), kind='demand').layers.get('roads')

    bridges = roads.ChainView(roads.ChainStore(roads.BridgeProfiles, cell, elev), frame)
    x, y = args.tile
    report = dict(at=args.at, tile=args.tile, source_release=md.release, initial=memory(), trials=[])
    try:
        with TemporaryDirectory() as cache, patch.object(blockworker, '_s', SimpleNamespace(cache_dir=cache)):
            key = revisit.key('signs', 'benchmark', md.release, lat, lon, x, y)
            for trial in range(3):
                with TemporaryDirectory() as out:
                    calls = []
                    def generate():
                        calls.append(1)
                        return signstream.build_tile(md, frame, 1, x, y, elev, out, '/temp',
                                                     mph=False, country='FR', bridges=lambda: bridges)
                    t, cpu = time.perf_counter(), time.process_time()
                    result = blockworker._revisit_tile(
                        'signs', key, 1, x, y, out, '/temp', f'signs_1_{x}_{y}.json', generate,
                        lambda r: {'n': int(r[1])}, lambda path, extra: (path, extra['n']),
                        files_of=blockworker._vfs_files)
                    timing = dict(trial=trial, elapsed_s=round(time.perf_counter()-t, 5),
                                  cpu_s=round(time.process_time()-cpu, 5), hit=not calls, **memory())
                    digest = sha256()
                    files = sorted(Path(out).glob('*'))
                    for file in files:
                        digest.update(file.name.encode())
                        digest.update(file.read_bytes())
                    report['trials'].append(dict(timing, meshes=result[1] if result else 0,
                                                 bytes=sum(f.stat().st_size for f in files),
                                                 sha256=digest.hexdigest()))
    finally:
        md.close()
    trials = report['trials']
    report['verified'] = ([r['hit'] for r in trials] == [False, True, True] and trials[0]['meshes'] > 0
                          and len({r['sha256'] for r in trials}) == 1)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--at', nargs=2, type=float, required=True, metavar=('LAT', 'LON'))
    p.add_argument('--tile', nargs=2, type=int, default=[0, 0])
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--fetch', action='store_true')
    p.add_argument('--release')
    p.add_argument('--out', type=Path, required=True)
    options = p.parse_args()
    os.environ.update(BNE_FR_ROADS='on', BNE_EU_ROAD_DETAILS='on')
    results = profile(options)
    options.out.write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
    if not results['verified']:
        sys.exit('Missing, inconsistent or incomplete revisit. See the output report.')
