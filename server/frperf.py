"""Opt-in local France diagnostics. Never send reports or save raw game logs."""
from collections import Counter, deque
import functools
import json
import os
from pathlib import Path
import re
import threading
import time

ENABLED = os.environ.get("BNGEARTH_PERF_REPORT") == "1"
_stages = {}
_mesh = [0, 0, 0]
_lock = threading.Lock()
_next = 0.0


def mesh_written(size):
    """Serialized files and bytes, including collision. Never count these as GPU memory."""
    with _lock:
        _mesh[0] += 1
        _mesh[1] += size
        _mesh[2] = max(_mesh[2], size)


def stage(name, seconds):
    """One small cumulative snapshot per active process per ten seconds at most."""
    global _next
    now = time.monotonic()
    with _lock:
        row = _stages.setdefault(name, [0, 0., 0.])
        row[0] += 1
        row[1] += seconds * 1000.
        row[2] = max(row[2], seconds * 1000.)
        if now < _next:
            return
        _next = now + 10
        data = {k: [n, round(t, 3), round(mx, 3)] for k, (n, t, mx) in _stages.items()}
        meshes = _mesh.copy()
    try:
        print("FR421 " + json.dumps({"worker": os.getpid(), "ms": data, "cdae": meshes}, separators=(",", ":")), flush=True)
    except OSError:
        pass


def timed(name):
    def decorate(fn):
        if not ENABLED:
            return fn
        @functools.wraps(fn)
        def wrapped(*a, **kw):
            start = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                stage(name, time.perf_counter() - start)
        return wrapped
    return decorate


def server_sample(server, args):
    try:
        import psutil
        rss = round(psutil.Process().memory_info().rss / 1048576, 1)
    except Exception:
        rss = None
    return dict(server=True, farWorkers=args.workers, serverCores=len(server.server_cpus or ()),
                borrowLoad=bool(server.boost_cpus), borrowCatchup=bool(server.catchup_cpus),
                terrainInflight=len(server.hm_inflight), tileInflight=len(server.tile_inflight),
                serverRSSMiB=rss, map=server.mapdata.cell_stats() if server.mapdata else {})


class Tail:
    def __init__(self, path):
        self.path = Path(path)
        self.offset, self.identity, self.pending = 0, None, b""
        try:
            st = self.path.stat()
            self.offset, self.identity = st.st_size, st.st_ino
        except OSError:
            pass

    def read(self):
        try:
            with self.path.open("rb") as f:
                st = os.fstat(f.fileno())
                if self.identity != st.st_ino or self.offset > st.st_size:
                    self.offset, self.pending = 0, b""
                self.identity = st.st_ino
                if st.st_size - self.offset > 2**20:
                    self.offset, self.pending = st.st_size - 2**20, b""
                f.seek(self.offset)
                lines = (self.pending + f.read(2**20)).split(b"\n")
                self.pending = lines.pop()[-8192:]
                self.offset = f.tell()
                return [s.decode(errors='replace') for s in lines]
        except OSError:
            return []


class Session:
    def __init__(self, folder, user_dir, env, server_log):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.tails = [Tail(Path(user_dir) / "beamng.log")]
        if server_log:
            self.tails.append(Tail(server_log))
        self.workers, self.events, self.counts, self.peak = {}, deque(maxlen=120), Counter(), {}
        self.stop = threading.Event()
        self.start = time.monotonic()
        self.data = dict(build="France V4.2.1 Optimized / 1.11.2",
                         configuration={k: env.get(k) for k in (
                             "BNE_FR_CLIFF_MODE", "BNE_CLIFFS", "BNE_FR_COVER", "BNE_VEG_OVERHAUL",
                             "BNE_FR_ROADS", "BNE_FR_HOUSES", "BNE_EU_ROAD_DETAILS",
                             "BNGEARTH_CONTACT_SET", "BNGEARTH_GROUND_SET")})
        info = Path(__file__).resolve().parents[1] / "FRANCE_BUILD.json"
        if info.is_file():
            self.data["package"] = json.loads(info.read_text(encoding="utf8"))

        manifest = Path(__file__).resolve().parents[1] / 'atlas' / 'manifest.json'
        if env.get("ATLAS_SCENERY_HOME") and manifest.exists():
            build = json.loads(manifest.read_text(encoding="utf8"))
            self.data.update(build="BeamNG.Earth/Scenery " + build["scenery"], edition="scenery",
                             compatibility=build, roads="1.11.2", regions=["FR", "NZ"],
                             gameVersion=env.get("ATLAS_GAME_VERSION"), workersRequested=env.get("ATLAS_WORKERS"), runtimeCheck="Await client sample")
            self.data["configuration"].pop("BNE_FR_CLIFF_MODE", None)

    def line(self, text):
        if 'Atlas drive placed' in text:
            self.data['spotlight'] = 'placement acknowledged by game'
        if 'Atlas drive unavailable' in text:
            self.data['spotlight'] = 'unsafe or unavailable, use normal play or copy coordinates'
        if "FR421 " in text:
            try:
                obj = json.loads(text.split("FR421 ", 1)[1])
                if "worker" in obj:
                    self.workers[obj["worker"]] = (obj["ms"], obj.get("cdae", [0,0,0]))
                    if len(self.workers) > 64:
                        self.workers.pop(next(iter(self.workers)))
                    return
                if obj.get("server") or obj.get("client"):
                    obj["elapsedSec"] = round(time.monotonic()-self.start, 2)
                    self.events.append(obj)
                    if obj.get('server'):
                        self.data["effectiveWorkers"] = obj.get('farWorkers')
                    if obj.get('client'):
                        self.data["gameSettings"] = {k:obj.get(k) for k in ('vegetation','distant','signs','cuts','natural','contact','patches')}
                    for k, v in obj.items():
                        if k != "elapsedSec" and type(v) in (float, int):
                            self.peak[k] = max(self.peak.get(k, v), v)
            except (ValueError, KeyError, TypeError, AttributeError):
                self.counts["bad sample"] += 1
        lower = text.lower()
        for label, needle in (("device loss", "device_lost"), ("device lost", "device lost"),
                              ("allocation", "out of memory"), ("allocation failure", "allocation failed"),
                              ("cliff contact warning", "cliff_contact_v"), ("invalid path", "texture invalid filepath"),
                              ("late terrain", "late terrain"), ("crash", "a crash has happened"),
                              ("graphics changes", "change setting graphicoverallquality"),
                              ("warning", "|w|"), ("error", "|e|"), ("hitches", "perf hitch ")):
            if needle in lower:
                self.counts[label] += 1
        m = re.search(r'VRAM high (\d+) MiB of (\d+)', text)
        if m:
            self.peak["gameSampledVramMiB"] = max(self.peak.get("gameSampledVramMiB", 0), int(m[1]))
            self.data["capacityMiB"] = int(m[2])
        if "|vulkan|" in lower:
            self.data["apiEvidence"] = "Vulkan log messages"
        if "perf hitch " in text:
            m = re.search(r'perf hitch (\d+) ms', text)
            if m:
                self.events.append(dict(hitchMs=int(m[1]), elapsed=round(time.monotonic()-self.start, 2)))

    def save(self):
        for log in self.tails:
            for line in log.read():
                self.line(line)
        total = {}
        meshes, volume, peak = 0, 0, 0
        for sample, (files, size, largest) in self.workers.values():
            meshes += files
            volume += size
            peak = max(peak, largest)
            for key, (n, t, mx) in sample.items():
                a, b, c = total.get(key, (0, 0, 0))
                total[key] = (a+n, b+t, max(c, mx))
        timings = {k: dict(n=n, meanMs=round(t/n, 3), maxMs=mx) for k,(n,t,mx) in total.items() if n}
        self.data["serializedCdae"] = dict(files=meshes, bytes=volume, largestBytes=peak)
        self.data.update(elapsedSec=round(time.monotonic()-self.start), counts=dict(self.counts),
                         stages=timings, peaks=self.peak, recent=list(self.events))
        if any(e.get("client") for e in self.events):
            self.data["runtimeCheck"] = "Client sample received"
        report = json.dumps(self.data, indent=2)
        summary = [self.data["build"], "Sampled peaks and cumulative stage wall times. Overlapping stages are not additive.",
                   "Missing data means unavailable. Object counts and serialized bytes do not measure GPU memory."]
        for k, v in self.data.items():
            if k not in ("recent", "stages"):
                summary.append(k + "  " + json.dumps(v))
        summary += ["", "Generation stages", f"{'stage':26s} {'samples':>8s} {'mean ms':>11s} {'peak ms':>11s}"]
        for key in sorted(timings):
            row = timings[key]
            summary.append(f"{key:26s} {row['n']:8d} {row['meanMs']:11.2f} {row['maxMs']:11.2f}")
        for key in ("server", "client"):
            summary.append("Latest " + key + "  " + json.dumps(next((v for v in reversed(self.events) if v.get(key)), None)))
        for name, data in (("session.json", report), ("summary.txt", "\n".join(summary))):
            tmp = self.folder / (name + ".tmp")
            tmp.write_text(data, encoding="utf8")
            tmp.replace(self.folder / name)

    def run(self):
        while True:
            try:
                self.save()
            except Exception as exc:
                print("Performance snapshot skipped", type(exc).__name__)
            if self.stop.is_set():
                break
            self.stop.wait(10)
