"""Run with the extracted Windows Python only. No game, Steam, real user profile or downloads."""
from pathlib import Path
import os
import sys
import runpy

tools=Path(__file__).resolve().parent
root=Path(sys.executable).parents[2]
os.chdir(root)
from atlas import session
from atlas.releases import BUILD, save
import start, launcher
from atlas import readiness

def check(test):
    profile = test/('QA é space '+str(os.getpid()))
    home = profile/'Atlas'
    user = profile/'User'
    user.mkdir(parents=True)
    home.mkdir()
    save(user/'settings/beamngEarth.json', {'version':5,'expVegOverhaul':True})
    world=runpy.run_path(str(tools/'atlas_world_check.py'))
    world['seed'](home/'cache')
    env,argv = session.config(home,user,session.DEFAULT)
    env.pop('BNE_VEG_OVERHAUL')
    env['LOCALAPPDATA']=str(profile)
    env['BNGEARTH_PREP_OFFLINE']='1'
    env['ATLAS_SCENERY_HOME']=str(home)
    applied,ids=start.server_env(str(user),env)
    assert applied.get('BNE_VEG_OVERHAUL')=='on' and applied.get('BNE_ROADSIGNS')=='on', ids
    assert applied.get('BNE_SPEED_TAPERS')!='on'
    cmd = [sys.executable,"-u","-X","utf8",str(root/'start.py'),'--user-dir',str(user),'--',*argv,'--offline','--port','0']
    # Thin offline host used as a stand-in for a PC without any stock content.
    log=home/'logs/server.log'
    with (test/'bootstrap.log').open('wb') as output:
        job=session.Owner(cmd,env,output)
        try:
            ok=launcher.wait_server_ready(job.child,str(log),port=0,timeout=410)
            assert ok,'No fresh post-bind marker'
            assert (user/'mods/unpacked/beamng_earth/lua/ge/extensions/beamngEarth/atlas-places.json').exists()
            assert 'profile=dense mapped=True' in log.read_text('utf8',errors='replace')
            files=readiness.verify_install(root,user)
            terrain=world['exercise'](user,log)
            sys.path.append(str(test/'qa-only'))
            lua=world['lua_client'](user,log,tools.parent/'mod/tests')
            save(test/'server-verified.json',dict(ready=True,flags=ids,native=BUILD['native'],
                                                commit=BUILD['commit'],installed=files,terrain=terrain,lua=lua))
        finally:
            job.close()
            if log.exists():
                (test/'ready.log').write_bytes(log.read_bytes()[-12000:])


if __name__=='__main__':
    import traceback
    test=Path(sys.argv[1])
    try:
        check(test)
    except BaseException:
        (test/'server-error.txt').write_text(traceback.format_exc(), encoding='utf8')
        raise
