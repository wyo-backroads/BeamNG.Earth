"""Isolated CI client for the extracted world server. Never runs in player sessions."""
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import struct
import time

# Only test inputs. No locations enter the mod or its generator.
SITES = (('France',49.34,0.38), ('New Zealand',-38.14,176.25))


def seed(cache):
    """A non-flat, deterministic Terrarium DEM in an otherwise empty disposable cache."""
    from PIL import Image
    import numpy as np
    from mtrelease import MT_RELEASE, release_dir
    # Include the road cells used by the late tunnel-floor check. This fixture
    # intentionally has no roads and cannot validate real scenery coverage.
    import mapdata, mapcells, overture
    db = object.__new__(mapdata.MapData)
    db.cache_dir, db.release = str(cache), overture.effective()
    roads = mapdata._layer_arrays(overture.empty('roads'))
    roads['provenance'] = np.array('null')  # Standard empty-layer record.
    for _, lat, lon in SITES:
        for key in mapcells.cells_for_bbox(lat-.03,lon-.045,lat+.03,lon+.045):
            for db.pmtiles in (None, True):
                db._store(db.path(key, 'roads'), roads)
        for z in range(6, 17):
            x = int((lon+180)/360*2**z)
            y = int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)*2**(z-1))
            # A smooth hill, computed at the same world positions at each zoom.
            n = 2 if z >= 15 or z == 6 else 1
            for i in range(x-n, x+n+1):
                path = cache/'dem'/'mapterhorn'/release_dir(MT_RELEASE)/str(z)/str(i)
                path.mkdir(parents=True,exist_ok=True)
                for j in range(y-n, y+n+1):
                    dx = ((i + (np.arange(512)+.5)/512)/2**z-(lon+180)/360)*40075017
                    dy = ((j + (np.arange(512)+.5)/512)/2**z-(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2)*40075017
                    q = np.rint((32900+16*np.cos(dx/360)+12*np.sin(dy[:,None]/220))*256).astype(np.int32)
                    rgb=np.stack((q>>16,q>>8,q),axis=-1).astype(np.uint8)
                    Image.fromarray(rgb).save(path/f'{j}.webp',lossless=True,method=0)


def exercise(user, log):
    """Perform a framed hello, request a real block, verify its height samples, commit, and query the world."""
    from PIL import Image
    address=re.search(r'^earthd listening on 127\.0\.0\.1:(\d+) session (\S+) ',log.read_text('utf8',errors='replace'),re.M)
    assert address
    port,sid=int(address[1]),address[2]
    assert port and str(user) in address.string.split(address.group(0),1)[1].splitlines()[0]
    # A port probe must not be mistaken for the game.
    with socket.create_connection(('127.0.0.1',port),timeout=5):
        pass
    def send(**payload):
        body=json.dumps(payload).encode()
        sock.sendall(struct.pack('<I',len(body))+body)
    def receive(desired):
        until=time.monotonic()+120
        while time.monotonic()<until:
            sock.settimeout(max(1,until-time.monotonic()))
            head=stream.read(4)
            if len(head)!=4:
                raise RuntimeError('Server disconnected while awaiting '+desired)
            size,=struct.unpack('<I',head)
            assert 0<size<=16*1024*1024
            msg=json.loads(stream.read(size))
            if msg['type']==desired:
                return msg
            if msg['type'] in ('anchor_error','user_dir_mismatch','terrain_error'):
                raise RuntimeError(str(msg)[:320])
        raise TimeoutError(desired)
    results=[]
    with socket.create_connection(('127.0.0.1',port),timeout=5) as sock, sock.makefile('rb') as stream:
        send(type='hello',protocol=4,format=4,modVersion='0.4.0',userPath=str(user),
             vegOverhaul=1,vegFlat=True,vegFar=1,geoTiles=17,roadGeo=1,roadPatch=1,
             terrainFiles=1,streamLease=1,deckPieces=1,waterguard=1,readySet=1)
        hello=receive('hello')
        assert hello['sessionId']==sid and hello['protocol']==4 and hello['format']==4
        assert hello['vegOverhaul'] and hello['frLandscape']['profile']=='dense'
        send(type='world_reset')
        for request,(label,lat,lon) in enumerate((*SITES,SITES[0]),1):
            if request > 1:
                send(type='world_reset')
            send(type='prepare_anchor',requestId=request,lat=lat,lon=lon,purpose='teleport',cx=0,cy=0)
            msg=receive('anchor_ready')
            assert msg['requestId']==request
            tr=msg['terrain']
            assert tr['heightmap'].startswith('/temp/beamngEarth/'+sid+'/')
            path=(user/tr['heightmap'][1:]).resolve()
            assert path.is_relative_to(user.resolve())
            with Image.open(path) as im:
                assert im.size==(hello['blockSize'],)*2 and im.size==(tr['size'],)*2, im.size
                lo,hi=im.getextrema()
                assert hi>lo, 'Empty or flat generated block'
            aid=msg['anchorId']
            send(type='commit_anchor',anchorId=aid)
            send(type='commit_terrain',anchorId=aid,cx=tr['cx'],cy=tr['cy'])
            send(type='ground',id=request,anchorId=aid,pts=[0,0,20,20])
            res=receive('ground_result')
            assert res['id']==request and len(res['z'])==2 and all(type(z) in (float, int) and math.isfinite(z) for z in res['z']),res
            assert abs(res['z'][0]-res['z'][1]) > 0.1
            row=dict(site=label,anchor=aid,size=tr['size'],sampleRange=[lo,hi],
                     heights=res['z'],sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            print('CI world check',row,flush=True)
            results.append(row)
    assert results[0]['heights'] == results[2]['heights']
    for _ in range(50):
        evidence=log.read_text('utf8',errors='replace')
        if 'Atlas startup: no-hello ' in evidence and evidence.count('Atlas startup: confirmed ') == 3:
            break
        time.sleep(.1)
    else:
        raise AssertionError('Missing server confirmation for terrain commit or probe')
    assert ' ERROR earthd:' not in evidence
    return results


def lua_client(user, log, tests):
    """Drive the installed Lua client over TCP. Only the game APIs and LuaSocket interface are emulated."""
    from atlas.readiness import Monitor
    from lupa.luajit21 import LuaRuntime
    from PIL import Image
    lua = LuaRuntime(encoding=None, unpack_returned_tuples=True)
    mod = user/'mods/unpacked/beamng_earth'
    sources = {p.relative_to(mod).as_posix().encode():p.read_bytes() for p in mod.rglob('*.lua')}
    compile_lua = lua.eval(b'function(s,n) assert(loadstring(s,"@"..n)) end')
    for name, code in sources.items():
        compile_lua(code, name)
    lua.execute((tests/'stubs.lua').read_bytes())
    g = lua.globals()
    g.json = lua.execute((tests/'minijson.lua').read_bytes())
    materials = 'levels/beamng_earth/art/shapes/beamngEarth/cliff_materials.src.json'
    g.cliffSource = (mod/materials).read_bytes()
    g.source = lua.table_from(sources)
    g.userPath = str(user).encode()
    _,g.lat,g.lon = SITES[0]
    evidence = log.read_text('utf8',errors='replace')
    port = int(re.search(r'^earthd listening on 127\.0\.0\.1:(\d+) ',evidence,re.M)[1])
    assert str(user) in evidence
    monitor = Monitor(user, log, time.monotonic())
    imported = []
    def check_file(path):
        if not path.startswith(b'/temp/beamngEarth/'):
            return False
        live=(user/path[1:].decode()).resolve()
        return live.is_relative_to(user.resolve()) and live.is_file()
    def check_map(path):
        if path.startswith(b'/temp/beamngEarth/'):
            assert check_file(path)
            with Image.open(user/path[1:].decode()) as image:
                low, high = image.getextrema()
                assert high > low and image.size == (1024,1024)
                imported.append((low,high))
    g.checkFile, g.checkMap = check_file, check_map
    with socket.create_connection(('127.0.0.1',port),timeout=5) as sock:
        def recv(n):
            sock.settimeout(.01)
            try:
                data = sock.recv(n)
            except TimeoutError:
                return None, b'timeout', b''
            return (None, b'timeout', data) if data else (None,b'closed',b'')
        g.recv, g.send = recv, sock.sendall
        lua.execute((tests/'atlas_live.lua').read_bytes())
        until = time.monotonic()+90
        while time.monotonic()<until:
            if g.step():
                break
        else:
            raise TimeoutError('Installed Lua did not commit its first block')
        assert imported
        for _ in range(100):
            monitor.poll(False, time.monotonic())  # No BeamNG process on this runner.
            if monitor.state == 'confirmed':
                break
            time.sleep(.05)
        else:
            raise AssertionError('No server confirmation from installed Lua')
    assert {'hello','requested','dispatched','confirmed'} <= monitor.events.keys(), monitor.snapshot()
    result = dict(compiled=len(sources), manualExtensions=g.manualCount, treeUpvalues=g.captures,
                  startup=monitor.snapshot(),
                  heightRange=imported[0], gameAPIs='stubbed', transport='loopback')
    print('CI installed Lua',result,flush=True)
    return result
