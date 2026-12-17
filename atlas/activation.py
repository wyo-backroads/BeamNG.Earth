"""Same-volume, recoverable activation. Keep the installation that was already there intact."""
from pathlib import Path
import shutil
from .releases import save, read

CORE = ('mods/unpacked/beamng_earth', 'mods/beamng_earth.zip', 'temp/beamngEarth',
        'settings/beamngEarth.json', 'settings/beamngEarth_places.json', 'settings/beamngEarth_lastpos.json',
        'settings/beamngEarth_addons.json', 'settings/beamngEarth_treeshapes.json')


def paths(folder):
    return set(CORE).union(p.relative_to(folder).as_posix() for p in (folder/'settings').glob('beamngEarth*.json'))


def move(src, dst):
    if src.exists():
        if dst.exists():
            raise ValueError('Both copies exist. Close BeamNG and inspect the Atlas recovery folder.')
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)


class Activation:
    def __init__(self, home):
        self.journal = home / 'active.json'

    def start(self, user, edition, spawn=False):
        if self.journal.exists() or edition not in ('scenery', 'original'):
            raise ValueError('Recovery required first.')
        user = user.resolve()
        vault = user.parent / ('.Atlas-' + user.name)
        slot = vault / edition
        original = vault / 'previous'
        if original.exists() and any(not p.is_dir() for p in original.rglob('*')):
            raise ValueError('An existing Atlas backup needs recovery.')
        for folder in (user, original, slot):
            for name in paths(folder):
                path = folder / name
                if path.resolve() != path.absolute() or not path.resolve().is_relative_to(folder):
                    raise ValueError('Linked mod paths need manual review. No change made.')
        names = sorted(paths(user) | paths(slot))
        present = [n for n in names if (user/n).exists()]
        j = dict(user=str(user), edition=edition, present=present, state='saving', spawn=spawn)
        save(self.journal, j)
        for n in present:
            move(user/n, original/n)
        # Only inherit preferences from a recognizable previous Scenery install.
        prior = original / CORE[0] / 'lua/ge/extensions/beamngEarth/cliffcontact.lua'
        if edition == 'scenery' and not slot.exists() and prior.exists() and 'normal.normal.dds' in prior.read_text('utf8') and 'stamp.generation' in prior.read_text('utf8'):
            for n in CORE[3:6]:
                if (original/n).is_file():
                    (slot/n).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(original/n, slot/n)
        # Journal before first activation move. A partial activation has only edition files in user.
        j['state'] = 'using'
        save(self.journal, j)
        for n in names:
            if spawn and n in CORE[4:6]:
                continue
            move(slot/n, user/n)
        if spawn:
            for n in CORE[4:6]:
                if (slot/n).is_file():
                    (user/n).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(slot/n, user/n)

    def restore(self):
        if not self.journal.exists():
            return
        j = read(self.journal)
        if not j or j['edition'] not in ('scenery', 'original') or j['state'] not in ('saving', 'using', 'restoring'):
            raise ValueError('Unreadable Atlas recovery journal.')
        user = Path(j['user'])
        vault = user.parent / ('.Atlas-' + user.name)
        slot = vault / j['edition']
        if j['state'] == 'using':
            for n in sorted(paths(user)):
                if j.get('spawn') and n in CORE[4:6]:
                    # The ephemeral drive's recents never become the preferred start.
                    if (user/n).exists():
                        target = slot/'last-drive'/n
                        target.parent.mkdir(parents=True, exist_ok=True)
                        (user/n).replace(target)
                else:
                    move(user/n, slot/n)
            j['state'] = 'restoring'
            save(self.journal, j)
        for n in j['present']:
            if n not in paths(vault/'previous') and n not in paths(user):
                raise ValueError('Unexpected recovery path.')
            move(vault/'previous'/n, user/n)
        self.journal.unlink()
