"""Bundled entry. Only Windows CPython 3.12 in this version's private directory runs this file."""
import hashlib
import json
import os
import sys
import time
import traceback
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOME = ROOT.parent.parent
SOURCE = Path(sys.argv[1])


def install():
    import msvcrt
    with (ROOT/'install.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK,1)
        with zipfile.ZipFile(SOURCE) as z:
            expected = json.loads(z.read('payload.json'))
            for name, sha in expected.items():
                target = ROOT/name
                if target.resolve() != target or not target.is_relative_to(ROOT):
                    raise ValueError('Unexpected linked path')
                if target.is_file():
                    with target.open('rb') as f:
                        if hashlib.file_digest(f,'sha256').hexdigest() == sha:
                            continue
                data = z.read(name)
                if hashlib.sha256(data).hexdigest() != sha:
                    raise ValueError('Damaged package')
                target.parent.mkdir(exist_ok=True,parents=True)
                temp = target.with_name(target.name+'.install')
                temp.write_bytes(data)
                temp.replace(target)
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK,1)


def seed():
    region = ROOT/'atlas/region'
    meta = json.loads((region/'manifest.json').read_bytes())
    pages = HOME/'BeamNG.Earth-Scenery/cache/pagesdata/regional'
    for p in sorted(region.rglob('*')):
        if not p.is_file():
            continue
        dest = pages/p.name if p.name=='manifest.json' else pages/meta['built']/p.relative_to(region)
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp = dest.with_name(dest.name+str(os.getpid())+'.seed')
            tmp.write_bytes(p.read_bytes())
            try:
                tmp.rename(dest)
            except FileExistsError:
                tmp.unlink()


def verify():
    import io
    from atlas import app, session, intent
    from atlas.releases import BUILD, save
    env, args = session.config(HOME/'BeamNG.Earth-Scenery',ROOT,session.DEFAULT)
    os.environ.update(env)
    import start, install, fast, earthfast, franceroads, vegoverhaul, cliffstock, vegetation, earthd, blockworker
    import duckdb, numpy, fsspec, truststore, certifi
    from PIL import Image
    assert earthfast.VERSION == BUILD['native']
    fast.require(BUILD['native'],'Scenery')
    assert franceroads.ON and vegoverhaul.ON and vegetation.FR_COVER == 'dense'
    franceroads.require_native()
    vegoverhaul.require_native()
    buf = io.BytesIO()
    Image.new('L',(32,32),128).save(buf,'PNG')
    maps = earthfast.cliff_contact_maps(buf.getvalue())
    assert len(maps)>0 and all(cliffstock.valid_dds(d) for d in maps)
    py = start.prepared_python()
    assert os.path.samefile(py,sys.executable)
    flags = start.server_flags(py)
    assert '--workers' in flags
    cmd,_,_,_,refused = start.server_command(py,str(ROOT),['--']+args,flags,False)
    assert refused is None, refused
    web, _ = app.serve(HOME/'qa')
    web.shutdown()
    assert (ROOT/'mod/beamng_earth/lua/ge/extensions/beamngEarth/atlas-places.json').exists()
    save(HOME/'verified.json',dict(build=BUILD, dds=[len(d) for d in maps], trees=vegetation.FR_COVER,
                                   drives=list(intent.cards()), python=sys.version.split()[0], server='cli checked',
                                   windowsNative=earthfast.VERSION, workers=env['ATLAS_WORKERS']))


if __name__ == '__main__':
    try:
        install()
        # On a clean machine CPython already looked for imports on the then-empty
        # server and site-packages paths during startup. Forget negative finders.
        import importlib
        importlib.invalidate_caches()
        os.environ['ATLAS_SOURCE'] = str(SOURCE)
        os.environ['ATLAS_SCENERY_HOME'] = str(HOME/'BeamNG.Earth-Scenery')
        if sys.argv[2:] == ['--self-test']:
            verify()
        else:
            seed()
            from atlas.app import run
            run(HOME)
    except Exception:
        (HOME/'startup.txt').write_text(traceback.format_exc().replace(str(HOME),'<Atlas>'),encoding='utf8')
        sys.exit(30)
