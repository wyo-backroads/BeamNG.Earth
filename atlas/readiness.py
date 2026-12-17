"""Atlas Scenery only. Check the mounted files and follow one launch, without probing the game port."""
import re
import zipfile

from frperf import Tail

from .releases import read

ENTRY = 'scripts/beamng_earth/modScript.lua'
CORE = 'lua/ge/extensions/beamngEarth/core.lua'
LEVEL = 'levels/beamng_earth/'
REQUIRED = (ENTRY, CORE, 'lua/ge/extensions/beamngEarth/net.lua',
            'lua/ge/extensions/beamngEarth/atlas-places.json', LEVEL+'main/items.level.json',
            LEVEL+'info.json', LEVEL+'art/terrains/beamngEarth_flat_1024.png',
            LEVEL+'art/terrains/beamngEarth_layer_1024.png', LEVEL+'art/terrains/main.materials.json')


def check_copies(user):
    """A second enabled Earth package can mount different Lua over the installed one."""
    mods = user/'mods'
    db = read(mods/'db.json', {}).get('mods', {})
    for path in [*(mods/'unpacked').glob('*'), *mods.glob('*.zip'), *(mods/'repo').glob('*.zip')]:
        if path == mods/'unpacked/beamng_earth' or db.get(path.stem.lower(), {}).get('active') is False:
            continue
        if path.is_dir():
            clash = (path/CORE).is_file() or (path/ENTRY).is_file()
        else:
            try:
                with zipfile.ZipFile(path) as z:
                    clash = any(n.lower().replace(chr(92), '/').lstrip('/') in (CORE.lower(), ENTRY.lower())
                                for n in z.namelist())
            except (OSError, zipfile.BadZipFile):
                continue  # A damaged third-party mod is outside Atlas's control.
        if clash:
            raise ValueError('Another Earth copy may override Scenery. Disable '+path.name+
                             ' in Mod Manager or move it outside mods, close BeamNG and retry.')


def verify_install(root, user):
    """The installer checked the inputs. Check the live unpacked output before launching the game."""
    import install
    import modtextures
    src = root/'mod/beamng_earth'
    dest = user/'mods/unpacked/beamng_earth'
    for rel in REQUIRED:
        if not (dest/rel).is_file() or not (dest/rel).stat().st_size:
            raise ValueError('Incomplete Earth installation. Missing '+rel+'. Close BeamNG and retry.')
    textures = modtextures.manifest(root/'mod/texture_sources/textures.json')
    stamp = modtextures.read_stamp(dest)
    required = {k for k, v in textures.items() if not v.get('requires_any') and '/cliff/' not in k}
    if (not stamp or not required <= stamp.keys() <= textures.keys()
            or not all(isinstance(v, dict) and v.get('key') for v in stamp.values())
            or not modtextures.current(dest, stamp)):
        raise ValueError('Earth texture verification failed. Check disk space and logs/startup.log, then retry.')
    skip = modtextures.generated(stamp)
    if install.tree_hash(src, skip, ignore=install._ignore_mod_source) != install.tree_hash(dest, skip):
        raise ValueError('Installed Earth files differ from this build. Close BeamNG and retry the asset refresh.')
    return dict(lua=sum(1 for _ in (dest/'lua').rglob('*.lua')), generatedTextures=len(stamp))


class Monitor:
    """Track protocol progress per transport. Export fixed labels only, never raw game log lines."""
    marker = re.compile(r'earthd: Atlas startup: ([a-z-]+) (\d+)(?: (\d+))?\s*$')

    def __init__(self, user, log, now):
        self.game = Tail(user/'beamng.log')
        self.server = Tail(log)
        self.start = self.since = now
        self.running = self.level = self.peer = self.block = None
        self.events = {}
        self.probes = 0
        self.state = 'listening'
        self.note('listening', now)

    def note(self, event, now):
        self.events.setdefault(event, round(now-self.start, 1))

    def transition(self, event, now):
        self.state, self.since = event, now
        self.note(event, now)

    def game_line(self, line, now):
        if 'arcanox_inputHelper' in line and 'nil value' in line:
            self.note('arcanoxError', now)
        if 'more than 60 upvalues' in line and 'trees.lua' in line:
            self.note('treeCompileError', now)
        if 'beamngEarth' in line and ('message hello failed:' in line or 'message _connected failed:' in line):
            self.note('clientInitError', now)
        if 'beamngEarth_core loaded' in line:
            self.note('coreLoaded', now)
        if 'Atlas startup: extensions registered' in line:
            self.note('registered', now)
        if 'Atlas startup: level entered' in line or 'starting levelPath: /levels/beamng_earth/' in line:
            self.note('level', now)
            self.level = now
        if 'Atlas startup: terrain imported ' in line:
            self.note('gameImport', now)
        if 'Atlas startup: terrain import failed' in line:
            self.note('importError', now)
        if 'Atlas startup: core unavailable' in line:
            self.note('coreUnavailable', now)

    def server_line(self, line, now):
        if "the game cannot find the world's files" in line:
            self.note('folderMismatch', now)
        if 'anchor request ' in line and ' failed during ' in line and self.peer:
            self.transition('generationError', now)
        m = self.marker.search(line)
        if not m:
            return
        event, peer, block = m.groups()
        if event == 'no-hello':
            self.probes += 1
        elif event == 'incompatible' and not self.peer:
            self.transition(event, now)
        elif event == 'hello':
            self.peer, self.block = peer, None
            self.transition(event, now)
        elif peer == self.peer:
            if event == 'disconnected':
                self.peer = self.block = None
                self.transition(event, now)
            elif event == 'requested':
                self.block = None
                self.transition(event, now)
            elif event == 'dispatched' and block:
                self.block = block
                self.transition(event, now)
            elif event == 'confirmed' and block and block == self.block:
                self.transition(event, now)

    def snapshot(self):
        return dict(state=self.state, firstSeenSeconds=self.events.copy(), connectionsWithoutHello=self.probes)

    def poll(self, running, now):
        if running and self.running is None:
            self.running = now
            self.note('gameProcess', now)
        for line in self.game.read():
            self.game_line(line, now)
        for line in self.server.read():
            self.server_line(line, now)
        return self.message(now)

    def message(self, now):
        t = now-self.since
        level_wait = self.level is not None and now-self.level >= 12
        if 'folderMismatch' in self.events:
            return 'Earth and the game use different user folders. Close both and restart Atlas.'
        if self.state == 'confirmed':
            return 'Earth client confirmed the terrain block.'
        if 'treeCompileError' in self.events and not self.peer:
            return 'Trees failed to compile in game. Check Mod Manager for an older Earth copy, then restart Atlas.'
        if 'coreUnavailable' in self.events and not self.peer:
            return 'Earth level opened without its Lua core. Return to the menu and check for disabled or conflicting mods.'
        if 'clientInitError' in self.events and self.state in ('listening', 'hello', 'disconnected'):
            return 'Earth Lua initialization failed. Check beamng.log and export the startup summary.'
        if self.state == 'incompatible':
            return 'Incompatible Earth client. Check Mod Manager for an older Earth copy, then restart Atlas.'
        if self.state == 'disconnected':
            return 'Earth client disconnected. Waiting for it to reconnect…'
        if self.state == 'generationError':
            return 'Terrain generation failed. Check logs/server.log and export the summary.'
        if self.state == 'dispatched':
            if 'importError' in self.events or t > 45:
                return 'Terrain sent but import unconfirmed. Check beamng.log and export the summary.'
            return 'Terrain sent. Waiting for the game to import it…'
        if self.state == 'requested':
            if t > 90:
                return 'Terrain is still pending. Check the network and logs/server.log. Atlas will keep waiting.'
            return 'Earth requested terrain. Generating the first block…'
        if self.state == 'hello':
            if level_wait and t > 12:
                return 'Earth connected but the level has not requested terrain. Check beamng.log for Lua errors.'
            return 'Earth client connected. Choose Freeroam → BeamNG.Earth.'
        if level_wait or (self.running is not None and now-self.running >= 45):
            detail = 'Earth core loaded but did not connect.' if 'coreLoaded' in self.events else 'No Earth handshake.'
            if 'arcanoxError' in self.events:
                detail += ' Arcanox also reported a Lua error.'
            return detail+' Check mods are enabled. Retry with only BeamNG.Earth active and export the summary.'
        return 'Server listening. Choose a renderer and wait for the Earth client before entering Freeroam.'
