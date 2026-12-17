"""The only launch supervisor. Never targets a process by name for termination."""
import ctypes
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import threading
import time
import zipfile

from . import intent, readiness, releases
from .activation import Activation
from .releases import BASE, BUILD, FILE, read, save

ROOT = BASE.parent
DEFAULT = dict(cover='dense', workers=0)
CLOSED = 'Close BeamNG.drive, its launcher and any Earth server, then retry.'


def capacity(gb, threads):
    # Background far tiles only. Existing cpupin and budget modules own the near/physics split.
    return min(1 if gb <= 10 else 2 if gb <= 20 else 3, max(1, threads // 4))


def config(home, user, pref, drive=''):
    import budget
    gb = budget.total_gb() or 16
    workers = pref['workers'] or capacity(gb, os.cpu_count() or 4)
    settings = read(user/'settings/beamngEarth.json', {})
    import experimental
    explicit = experimental.saved_bool(settings.get('expVegOverhaul'))
    veg = explicit is not False and pref['cover'] != 'legacy'
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith(('BNE_', 'BNGE', 'ATLAS_', 'PYTHON'))}
    env.update(BNE_EU_ROAD_DETAILS='on', BNE_TOWNSIGNS='off', BNE_FR_ROADS='on', BNE_FR_HOUSES='on',
               BNE_FR_HOUSES_INFER='on', BNE_VEG_OVERHAUL='on' if veg else 'off',
               BNE_FR_COVER=pref['cover'] if veg else '', BNE_TELEMETRY='off',
               ATLAS_SCENERY_HOME=str(home), ATLAS_WORKERS=str(workers), ATLAS_DRIVE=drive,
               BNGEARTH_PERF_REPORT='1', PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1')
    regional = ROOT/'build/regional-pr505-eb73b0f7'
    if (regional/'manifest.json').exists():
        env['BNE_REGIONAL_DIR'] = str(regional)
    opts = ['--regional-poles', 'europe', '--workers', str(workers), '--cache-dir', str(home/'cache'),
            '--update-check', 'off', '--telemetry', 'off']
    return env, opts


def game_open():
    import launcher
    pids = launcher.game_pids()
    return pids is None or bool(pids) or launcher.game_launcher_running()


def check_closed():
    import launcher
    if game_open() or launcher.server_port_busy():
        raise ValueError(CLOSED)


def check_game_version(exe):
    """Block known incompatible old clients. The server retains its own protocol checks."""
    file = exe.parent/'Bin64/BeamNG.drive.x64.exe'
    if not file.exists():
        file = exe
    api = ctypes.WinDLL('version')
    name = str(file)
    n = api.GetFileVersionInfoSizeW(name,None)
    if n <= 0:
        return None
    buf = ctypes.create_string_buffer(n)
    ptr = ctypes.POINTER(ctypes.c_uint32)()
    size = ctypes.c_uint()
    if not api.GetFileVersionInfoW(name,0,n,buf) or not api.VerQueryValueW(
            buf,chr(92),ctypes.byref(ptr),ctypes.byref(size)) or size.value<16 or ptr[0]!=0xFEEF04BD:
        return None
    version=(ptr[2]>>16, ptr[2]&65535)
    if version[0]==0 and 0<version[1]<41:
        raise ValueError('This private candidate targets BeamNG.drive 0.41. Check your game version.')
    return '.'.join(map(str,version))


def guard(user):
    options = read(user/'settings/settings.json', {})
    db = read(user/'mods/db.json', {})
    if options.get('disableModsAfterUpdate') or db.get('mods', {}).get('beamng_earth', {}).get('active') is False:
        raise ValueError('Enable mods and BeamNG.Earth in the game first. Exit the game and retry.')


class Owner:
    """Assign the Scenery process tree to a Windows job. Game is a separate child of Atlas."""
    def __init__(self, argv, env, log):
        from ctypes import wintypes as wt
        k = self.k = ctypes.WinDLL('kernel32', use_last_error=True)
        k.CreateJobObjectW.restype = wt.HANDLE
        self.job = wt.HANDLE(k.CreateJobObjectW(None, None))
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Win64, BasicLimitInformation.LimitFlags
        limit = (ctypes.c_uint32 * 36)()
        limit[4] = 0x2000
        if not self.job or not k.SetInformationJobObject(self.job, 9, ctypes.byref(limit), ctypes.sizeof(limit)):
            raise OSError('Cannot create private process group')
        try:
            self.child = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            if not k.AssignProcessToJobObject(self.job, wt.HANDLE(self.child._handle)):
                self.child.terminate()
                raise OSError('Cannot isolate server')
        except Exception:
            k.CloseHandle(self.job)
            raise

    def close(self):
        self.k.CloseHandle(self.job)
        self.child.wait(12)


class Session:
    def __init__(self, home):
        self.home = home
        self.sc = home/'BeamNG.Earth-Scenery'
        self.original = home/'Original'
        self.target = self.original/BUILD['original']/FILE
        self.diagnostics = self.sc/'performance'
        self.diagnostics.mkdir(exist_ok=True, parents=True)
        self.act = Activation(home)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.busy = self.cancellable = False
        self.edition = None
        self.status = 'Close BeamNG and retry recovery.' if self.act.journal.exists() else ''
        self.prefs = read(self.sc/'preferences.json', DEFAULT)
        self.owned = None
        self.installed = False
        self.local = None
        self.runtime = ''
        self.failure = False

    def locate(self):
        self.installed = releases.trusted(self.target)
        for path in (Path(os.environ.get('ATLAS_SOURCE', '.')).parent/FILE, Path.home()/'Downloads'/FILE):
            if releases.trusted(path):
                self.local = path
                break

    def log(self, text):
        self.status = text
        path = self.sc/'atlas.log'
        try:
            if path.exists() and path.stat().st_size > 256000:
                path.replace(path.with_suffix('.previous'))
            with path.open('a', encoding='utf8') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S ')+text+'\n')
        except OSError:
            pass  # A locked or full log must never terminate the game server.

    def enqueue(self, action, data):
        with self.lock:
            if action == 'cancel':
                if self.cancellable:
                    self.stop.set()
                return
            if self.busy:
                raise ValueError('Already starting or playing. Close the game before switching.')
            if action == 'settings':
                pref = dict(cover=data.get('cover'), workers=int(data.get('workers',0)))
                if pref['cover'] not in ('dense','scatter','legacy') or pref['workers'] not in range(4):
                    raise ValueError('Unsupported preference')
                if data.get('recommended'):
                    pref['restore'] = True
                save(self.sc/'preferences.json', pref)
                self.prefs = pref
                return
            if action not in ('recover','original','scenery'):
                raise ValueError('Unknown action')
            key = data.get('id')
            if key and (action != 'scenery' or key not in intent.cards()):
                raise ValueError('This destination is unavailable. Use Play Scenery or copy coordinates.')
            if action == 'original' and data.get('approved') is not True and not releases.trusted(self.target):
                self.installed = False
                raise ValueError('Confirm the official download first.')
            self.edition = action
            self.game_version = None
            self.launched = time.time()
            self.runtime = ''
            self.stop.clear()
            self.busy = self.cancellable = True
            self.failure = False
            self.status = 'Checking installation…'
            threading.Thread(target=self.run, args=(action,key), daemon=True).start()

    def run(self, action, key):
        import launcher
        try:
            check_closed()
            self.act.restore()
            (self.sc/'drive.json').unlink(missing_ok=True)
            if action == 'recover':
                self.log('Previous installation restored.')
                return
            if not launcher.windows_steam_running():
                raise ValueError('Open Steam, then try again.')
            game = Path(launcher.windows_game_dir() or '')/'BeamNG.drive.exe'
            if not game.is_file() or not game.is_absolute():
                raise ValueError('BeamNG.drive was not found. Start it once through Steam and close it.')
            if action == 'scenery':
                self.game_version = check_game_version(game)
            user = Path(launcher.user_folder())
            guard(user)
            if action == 'original':
                self.log('Checking official Windows release…')
                releases.acquire(self.target, self.stop, self.progress, self.local)
                self.installed = releases.trusted(self.target)
            if self.stop.is_set():
                return
            check_closed()
            self.act.start(user, action, bool(key))
            if action == 'scenery':
                readiness.check_copies(user)
            if action == 'original':
                self.official(user)
            else:
                self.scenery(user, game, key)
        except Exception as exc:
            self.failure = True
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__ + ' • Check the installation, network and available space.'
            self.log(detail + (' Try normal play or Copy coordinates.' if key else ''))
        finally:
            self.cancellable = False
            try:
                if self.owned:
                    self.owned.close()
                    self.owned = None
                (self.sc/'drive.json').unlink(missing_ok=True)
                if self.act.journal.exists() and not game_open() and not launcher.server_port_busy():
                    self.act.restore()
                    if self.status.startswith("Game closed."):
                        self.log("Session ended. Previous mod restored.")
                if self.stop.is_set() and not self.failure:
                    self.log('Launch cancelled.')
            except Exception:
                self.log('Close the game and retry recovery. Your previous installation is backed up.')
            self.busy = False

    def progress(self, text):
        self.status = text

    def official(self, user):
        self.cancellable = False
        self.log('Original edition running. Follow its own prompts and close it before switching.')
        clean = {k:v for k,v in os.environ.items() if not k.upper().startswith(('BNE_', 'BNGE','ATLAS_','PYTHON'))}
        proc = subprocess.Popen([str(self.target),'--user-dir',str(user),'--cache-dir',str(self.original/'cache')],
                                cwd=self.target.parent, env=clean, creationflags=subprocess.CREATE_NEW_CONSOLE)
        code = proc.wait()
        if code:
            raise ValueError('The original application exited with code '+str(code)+'. Close it and retry.')
        self.log('Original application closed.')

    def scenery(self, user, game, key):
        import launcher
        logs = self.sc/'logs'
        logs.mkdir(exist_ok=True)
        path = logs/'server.log'
        if path.exists():
            path.replace(logs/'previous-start.log')
        for old in sorted(self.diagnostics.glob('20??????-??????-??????'))[:-7]:
            if old.is_dir() and set(p.name for p in old.iterdir()) <= {'session.json','summary.txt','world-start.json'}:
                shutil.rmtree(old)
        # Seed missing defaults in the isolated profile only. On the next restart the
        # game's saved choices still control the server, including explicit false.
        settings_path = user/'settings/beamngEarth.json'
        saved = read(settings_path, None if settings_path.exists() else {'version':5})
        if not isinstance(saved, dict):
            raise ValueError('Unreadable Scenery settings. Preserve and repair the settings file first.')
        if self.prefs.get('restore'):
            saved.update(expVegOverhaul=True, naturalCliffs=True, cliffRoadCuts=True, expCliffWalls=True,
                         expDropRails=True, roadSigns=True, expRoadRevamp=False)
        saved.setdefault('expVegOverhaul', True)
        save(settings_path,saved)
        if self.prefs.pop('restore', False):
            save(self.sc/'preferences.json',self.prefs)
        sid = secrets.token_hex(24)
        env, opts = config(self.sc, user, self.prefs, sid if key else '')
        if self.prefs['cover'] != 'legacy':
            env.pop('BNE_VEG_OVERHAUL', None)
            env['BNE_FR_COVER'] = self.prefs['cover']
        env['BNGEARTH_GAME_DIR'] = str(game.parent)
        env['ATLAS_GAME_VERSION'] = self.game_version or 'unverified'
        self.log('Refreshing Scenery assets and starting the local server. First preparation can take several minutes.')
        py = ROOT/'.venv/Scripts/python.exe'
        cmd = [str(py),'-u','-X','utf8',str(ROOT/'start.py'),'--user-dir',str(user),'--',*opts]
        with (logs/'startup.log').open('wb') as logfile:
            self.owned = Owner(cmd, env, logfile)
        child = self.owned.child
        deadline = time.monotonic()+480
        while not self.stop.is_set():
            if (logs/'startup.log').stat().st_size>0:
                self.status = 'Preparing assets and waiting for the local server…'
            if launcher.wait_server_ready(child, str(path), timeout=1):
                break
            if child.poll() is not None or time.monotonic()>deadline:
                raise ValueError('Scenery could not start. Check logs/startup.log and logs/server.log in the Scenery folder.')
        if self.stop.is_set():
            return
        import bmplaunch
        guard(user)
        if Path(launcher.user_folder()).resolve() != user.resolve():
            raise ValueError('The BeamNG user folder changed during installation. Close the game and retry.')
        self.log('Verifying installed Earth scripts, level files and textures…')
        installed = readiness.verify_install(ROOT, user)
        if self.stop.is_set():
            return
        if game_open():
            raise ValueError(CLOSED)
        if child.poll() is not None or bmplaunch.windows_listening(launcher.SERVER_PORT) is False:
            raise ValueError('The local Earth server stopped listening. Check logs/server.log and retry.')
        if key:
            intent.offer(self.sc, sid, key)
        self.cancellable = False
        start = time.monotonic()
        watch = readiness.Monitor(user, path, start)
        self.log(watch.message(start) +
                 (' Leave the start at its default for this Spotlight drive.' if key else ''))
        game_proc = subprocess.Popen([str(game)], cwd=game.parent)
        seen, last, saved_snapshot = False, start, None
        while True:
            time.sleep(2)
            now = time.monotonic()
            pids = launcher.game_pids()
            # Steam and the renderer chooser can exit well before the actual game appears.
            seen = seen or bool(pids)
            if pids is None or pids or game_proc.poll() is None or launcher.game_launcher_running():
                last = now
            elif now-last > (17 if seen else 120):
                break
            try:
                status = watch.poll(bool(pids), now)
                if child.poll() is not None:
                    status = 'Server stopped. Close the game and check logs/server.log.'
                    if watch.state != 'stopped':
                        watch.transition('stopped', now)
                if status != self.status:
                    self.log(status)
                if key and now-start > 600 and (self.sc/'drive.json').exists():
                    (self.sc/'drive.json').unlink(missing_ok=True)
                reports = sorted(self.diagnostics.glob('20*/session.json'))
                if reports and reports[-1].stat().st_mtime >= self.launched:
                    report = read(reports[-1], {})
                    dest = reports[-1].with_name('world-start.json')
                    snapshot = dict(watch.snapshot(), installed=installed)
                    if saved_snapshot != (dest, snapshot):
                        save(dest, snapshot)
                        saved_snapshot = (dest, snapshot)
                    self.runtime = report.get('runtimeCheck','') if watch.state == 'confirmed' else ''
                    if self.runtime and report.get('effectiveWorkers'):
                        self.runtime += ' • Distant workers '+str(report['effectiveWorkers'])
                    if self.runtime and report.get('gameSettings'):
                        self.runtime += ' • Vegetation overhaul '+('on' if report['gameSettings'].get('vegetation') else 'off')
                    if report.get('spotlight'):
                        self.runtime += ' • '+report['spotlight']
            except Exception as exc:
                # Nonessential telemetry must not unwind the supervisor and close the Windows job.
                self.runtime = 'Startup diagnostics unavailable ('+type(exc).__name__+'). Check logs/server.log.'
        if not seen:
            raise ValueError('BeamNG.drive did not start. Check Steam and the renderer selection.')
        if 'confirmed' not in watch.events:
            self.failure = True
            self.log('Game closed without a confirmed Earth terrain block. Export summary for the startup checks.')
        else:
            self.log('Game closed. Restoring the previous mod…')
        self.runtime = ''

    def share(self):
        files = sorted(self.diagnostics.glob('20*/session.json'))
        if not files:
            raise ValueError('Start a Scenery session first.')
        data = read(files[-1], {})
        with zipfile.ZipFile(self.diagnostics/'Atlas-summary.zip','w',zipfile.ZIP_DEFLATED) as out:
            # No paths, raw events, coordinates, account names or free-text log lines.
            safe = {k:data[k] for k in ('build','compatibility','roads','regions','workersRequested','runtimeCheck',
                    'effectiveWorkers','gameSettings','counts','stages','serializedCdae','elapsedSec','peaks') if k in data}
            out.writestr('session.json', json.dumps(safe, indent=2))
            world = read(files[-1].with_name('world-start.json'))
            if world:
                out.writestr('world-start.json', json.dumps(world, indent=2))
