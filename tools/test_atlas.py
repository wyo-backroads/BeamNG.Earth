"""Run from the repository using python -m unittest tools.test_atlas."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from unittest.mock import patch, Mock
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'server')]
from atlas import activation, app, intent, readiness, releases, session
from atlas.releases import read, save


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'École privée'
        self.user = self.root/'current'
        self.home = self.root/'App data'
        self.j = activation.Activation(self.home)
        self.settings = self.user/'settings/beamngEarth.json'
        self.mod = self.user/activation.CORE[0]/'my edits'
        self.cache = self.user/'temp/beamngEarth/v1-evidence'
        self.normal = self.user/'mods/unrelated.zip'
        for p in (self.settings,self.mod,self.cache,self.normal):
            save(p,{'before':True})

    def test_three_switches(self):
        for version in ('scenery','original','scenery'):
            self.j.start(self.user,version)
            self.assertEqual(read(self.normal),{'before':True})
            self.assertFalse(self.cache.exists())
            self.assertFalse(self.mod.exists())
            self.assertEqual(read(self.settings,version),version)
            save(self.settings,version)
            self.j.restore()
            for p in (self.mod,self.settings,self.normal,self.cache):
                self.assertEqual(read(p),{'before':True})

    def test_rollback_every_move(self):
        original=activation.move
        for position in range(1,13):
            def interruption(src,dst):
                original(src,dst)
                if mock.call_count == position:
                    raise OSError()
            with patch.object(activation,'move',side_effect=interruption) as mock:
                try:
                    self.j.start(self.user,'scenery')
                    save(self.settings,{'after':True})
                    self.j.restore()
                except OSError:
                    pass
            activation.Activation(self.home).restore()
            for p in (self.mod,self.settings,self.normal,self.cache):
                self.assertEqual(read(p),{'before':True})

    def test_spawn_preserves_last_place(self):
        p=self.user/activation.CORE[5]
        self.j.start(self.user,'scenery')
        save(p,123)
        self.j.restore()
        self.j.start(self.user,'scenery',True)
        self.assertEqual(read(p),123)
        save(p,234)
        self.j.restore()
        self.j.start(self.user,'scenery')
        self.assertEqual(read(p),123)
        self.j.restore()

    def test_session_bound(self):
        with patch.dict(os.environ,ATLAS_SCENERY_HOME=str(self.home),ATLAS_DRIVE='session'):
            for key in intent.cards():
                intent.offer(self.home,'session',key)
                self.assertEqual(intent.take(),key)
                self.assertIsNone(intent.take())
            for kw in (dict(edition='original'),dict(build='4.2.1'),dict(until=1),dict(id='paris'),dict(session='old')):
                intent.offer(self.home,'session','le-torpt')
                path=self.home/'drive.json'
                save(path,dict(read(path),**kw))
                self.assertIsNone(intent.take())
                self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                intent.offer(self.home,'session','Auckland')
            intent.offer(self.home,'session','margny')
            os.environ['ATLAS_DRIVE']=''
            self.assertIsNone(intent.take())

    def test_consent_and_duplicate(self):
        s=session.Session(self.home)
        with self.assertRaises(ValueError):
            s.enqueue('original',{})
        with self.assertRaises(ValueError):
            s.enqueue('original',{'id':'margny','approved':True})
        with patch.object(threading.Thread,'start'):
            s.enqueue('scenery',{})
            with self.assertRaises(ValueError):
                s.enqueue('scenery',{})

    def test_launch_failure_restores(self):
        import launcher
        s=session.Session(self.home)
        game=self.root/'BeamNG.drive.exe'
        game.touch()
        with patch.object(session,'check_game_version'),patch.object(session,'check_closed'), patch.object(launcher,'windows_steam_running',return_value=True), \
            patch.object(launcher,'windows_game_dir',return_value=str(self.root)), \
            patch.object(launcher,'user_folder',return_value=str(self.user)), \
            patch.object(launcher,'server_port_busy',return_value=False),patch.object(session,'game_open',return_value=False), \
            patch.object(s,'scenery',side_effect=OSError('test')):
            s.run('scenery','le-torpt')
            self.assertTrue(s.failure)
            self.assertEqual(read(self.mod),{'before':True})
            self.assertFalse(s.act.journal.exists())

    def test_feeds(self):
        def row(v,**kw):
            return dict(tag_name=v,name=v,body='Text\n![tracker](https://invalid)\n---\n@private',published_at='2026-01-20',**kw)
        rows=[row('scenery-v4.2.2'),row('v1.11.4-beta',prerelease=True),row('v1.11.5-beta.dev.7'),
              row('scenery-v4.2.4',draft=True),row('scenery-v4.2.0',prerelease=True),row('scenery-v4.2.3.dev')]
        for name,tag in [('original','v1.11.4-beta'),('scenery','scenery-v4.2.2')]:
            r=releases.published(name,rows)
            self.assertEqual([a['tag'] for a in r],[tag])
            self.assertEqual(r[0]['body'],'Text')
            self.assertEqual(releases.published(name,[]),[])

    def test_offline_and_rate_limit(self):
        for err in [OSError('offline'),HTTPError('x',429,'limited',{},None),HTTPError('x',304,'cached',{},None)]:
            save(self.home/'news.json',dict(items=[{'title':'cached'}],etag='old',offline=True))
            with patch.object(releases.urllib.request,'build_opener') as opener:
                opener.return_value.open.side_effect=err
                data=releases.refresh(self.home,'original')
                self.assertEqual(data['items'][0]['title'],'cached')
                self.assertEqual(data['offline'],getattr(err,'code',0)!=304)
                self.assertGreater(data['retry'],time.time())

    def test_invalid_download(self):
        f=self.home/'bad.exe'
        save(f,'junk')
        target=self.home/'old.exe'
        save(target,'prior')
        with self.assertRaises(ValueError):
            releases.acquire(target,threading.Event(),lambda text:None,existing=f)
        self.assertEqual(read(target),'prior')
        self.assertFalse((self.home/'pending.exe').exists())
        for url in ['http://objects.githubusercontent.com/path','https://github.com.malicious.example/',
                    'https://objects.githubusercontent.com@invalid/']:
            with self.assertRaises(ValueError):
                releases.VerifiedRedirect().redirect_request(None,None,302,'',{},url)

    def test_updates_retired(self):
        import launcher
        import updates
        called=Mock()
        self.assertIsNone(updates.check('1.0.0',called))
        called.get.assert_not_called()
        self.assertFalse(launcher.update_at_start(None,check=called,download=called))
        called.assert_not_called()
        source=(ROOT/'server/earthd.py').read_text()
        self.assertNotIn('updatesmod.check(',source)
        self.assertNotIn('update_now',source)
        lua=(ROOT/'mod/beamng_earth/lua/ge/extensions/beamngEarth/core.lua').read_text()
        self.assertNotIn('drawUpdate',lua)
        self.assertNotIn('updateInfo',lua)

    def test_capacity(self):
        self.assertEqual([session.capacity(gb,32) for gb in (8,16,32,64)],[1,2,3,3])
        self.assertEqual(session.capacity(64,4),1)

    def test_ui(self):
        a=app.App(self.home)
        self.assertEqual(len(a.places),3)
        self.assertEqual({p['country'] for p in a.places},{'FR'})
        self.assertNotEqual(a.index,app.App(self.home).index)
        for p in a.places:
            self.assertTrue((releases.BASE/'ui'/p['art']).is_file())

    def test_saved_setting(self):
        save(self.settings,dict(expVegOverhaul=False,version=5))
        with patch.dict(os.environ,BNE_FR_CLIFF_MODE='D',BNE_CLIFFS='off',BNE_ROADSYS='yes'):
            env,opts=session.config(self.home,self.user,session.DEFAULT)
            self.assertEqual(env['BNE_VEG_OVERHAUL'],'off')
            for var in ('BNE_FR_CLIFF_MODE','BNE_CLIFFS','BNE_ROADSYS'):
                self.assertNotIn(var,env)
            self.assertNotIn('--launch-game',opts)


    def test_earth_copy_detection(self):
        with zipfile.ZipFile(self.user/'mods/other.zip','w') as z:
            z.writestr(readiness.CORE, 'old code')
        with self.assertRaisesRegex(ValueError, 'other.zip'):
            readiness.check_copies(self.user)
        save(self.user/'mods/db.json', {'mods': {'other': {'active': False}}})
        readiness.check_copies(self.user)
        save(self.user/'mods/unpacked/old'/readiness.ENTRY, {})
        with self.assertRaisesRegex(ValueError, 'old'):
            readiness.check_copies(self.user)

    def test_preflight(self):
        root=self.root/'installation'
        src=root/'mod/beamng_earth'
        dest=self.user/'mods/unpacked/beamng_earth'
        self.mod.unlink()
        for rel in readiness.REQUIRED:
            save(src/rel, {})
            save(dest/rel, {})
        tex='art/texture.dds'
        save(root/'mod/texture_sources/textures.json', {'textures': {tex:{}}})
        save(dest/tex, {})
        save(dest/'.bne_textures.json', {tex:dict(key='test',size=2,sha256=hashlib.sha256(b'{}').hexdigest())})
        self.assertEqual(readiness.verify_install(root,self.user)['generatedTextures'],1)
        save(dest/readiness.CORE, {'other':True})
        with self.assertRaisesRegex(ValueError, 'differ'):
            readiness.verify_install(root,self.user)
        save(dest/readiness.CORE, {})
        save(dest/tex, {'damaged':True})
        with self.assertRaisesRegex(ValueError, 'texture'):
            readiness.verify_install(root,self.user)
        (dest/readiness.ENTRY).unlink()
        with self.assertRaisesRegex(ValueError, 'Missing'):
            readiness.verify_install(root,self.user)

    def test_session_start(self):
        log=self.root/'server.log'
        game=self.user/'beamng.log'
        game.write_text('beamngEarth_core loaded\n')
        log.write_text('INFO earthd: Atlas startup: hello 39481\n')
        w=readiness.Monitor(self.user,log,0)
        w.poll(False,120)
        self.assertEqual(w.state,'listening')
        self.assertNotIn('coreLoaded',w.events)
        with log.open('a') as f:
            f.write('client connected\nINFO earthd: Atlas startup: no-hello 10000\nclient disconnected\n')
        self.assertNotIn('No Earth handshake',w.poll(True,200))
        self.assertEqual(w.probes,1)
        with game.open('a') as f:
            f.write("attempt to index global 'arcanox_inputHelper' (a nil value)\n")
        self.assertIn('Arcanox',w.poll(True,250))
        self.assertEqual(w.state,'listening')
        with log.open('a') as f:
            f.write('INFO earthd: Atlas startup: hello 10001\nINFO earthd: Atlas startup: requested 10001\n')
            f.write('INFO earthd: Atlas startup: dispatched 10001 2\nINFO earthd: Atlas startup: confirmed 10001 1\n')
        self.assertIn('Waiting for the game',w.poll(True,252))
        self.assertIn('unconfirmed',w.poll(True,300))
        with log.open('a') as f:
            f.write('INFO earthd: Atlas startup: confirmed 10001 2\n')
        self.assertIn('client confirmed',w.poll(True,305))
        w.server_line('INFO earthd: Atlas startup: disconnected 10001',306)
        w.server_line('INFO earthd: Atlas startup: hello 10002',307)
        w.server_line('INFO earthd: Atlas startup: confirmed 10001 2',308)
        self.assertEqual(w.state,'hello')
        self.assertNotIn('10001',json.dumps(w.snapshot()))
        w.game_line('GELua.clientStartMission| starting levelPath: /levels/beamng_earth/main.level.json',309)
        self.assertIn('not requested',w.message(323))
        w.server_line("the game cannot find the world's files",325)
        self.assertIn('different user folders',w.message(326))

    def test_game_errors(self):
        w=readiness.Monitor(self.user,self.root/'server.log',0)
        w.game_line('GELua.beamngEarth| Atlas startup: core unavailable',3)
        self.assertIn('without its Lua core', w.message(4))
        w.game_line('beamngEarth/trees.lua:2770: function has more than 60 upvalues',5)
        self.assertIn('failed to compile', w.message(6))
        w.server_line('INFO earthd: Atlas startup: hello 10001',7)
        w.game_line('GELua.beamngEarth| message hello failed: fixture',8)
        self.assertIn('Lua initialization', w.message(9))

    def test_export_start(self):
        s=session.Session(self.home)
        folder=s.diagnostics/'20261217-000000-000000'
        save(folder/'session.json', {'recent':[{'line':'private'}]})
        w=readiness.Monitor(self.user,self.home/'logs/server.log',0)
        w.game_line('private name: beamngEarth_core loaded',1)
        save(folder/'world-start.json', w.snapshot())
        s.share()
        with zipfile.ZipFile(s.diagnostics/'Atlas-summary.zip') as z:
            self.assertIn('coreLoaded',json.loads(z.read('world-start.json'))['firstSeenSeconds'])
            self.assertNotIn(b'private',b''.join(z.read(k) for k in z.namelist()))

if __name__=='__main__':
    unittest.main()
