"""Offline deterministic cell and tile comparisons. No claim about live map inputs."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server/tests'))
import test_vegetation as fixture
from test_vegetation import veg, geodesy


def reference(ref):
    os.environ['BNGE_PARITY_REF'] = ref
    return fixture._dev_vegetation()


def run():
    baseline, nz = reference('f0fc7b80'), reference('v1.11.4-beta')
    sites = [('Auckland',-36.8485,174.7633),('Rotorua',-38.1368,176.2497),('Christchurch',-43.5309,172.6365),
             ('West Coast',-42.467,171.199),('Southern Alps',-43.463,170.186),('Harbour Bridge',-36.830,174.745),
             ('Paris',48.858,2.345),('Baltimore',39.29,-76.58),('Berlin',52.52,13.405),
             ('Sydney',-33.87,151.21),('Madrid',40.4168,-3.7038),('London',51.5074,-.1278),('Paris return',48.858,2.345)]
    t = fixture.ElsewhereParityTest()
    for label, lat, lon in sites:
        compare = nz if abs(lat+40)<7 and 165<lon<179 else baseline
        rng = np.random.default_rng(78)
        inputs = (rng.integers(0,4,4096),lat,lon,rng.choice([10,20,30,50],4096),rng.random(4096),rng.random(4096))
        names = []
        for module in (veg,nz):
            g = module.nz_groups(*inputs)
            names.append(np.array(module.tile_groups(g))[g])
        assert np.all(names[0]==names[1])
        cells, files = [],[]
        for module in (veg,compare):
            key,md,dem=t.place(lat,lon)
            cover=md.cd.layers["landcover"]
            cover.data=np.zeros((0,0),np.uint8)
            cover.dx=cover.dy=1.
            v=module.Vegetation(md,None)
            v.dem=dem
            a=v.cell(key)
            groups=module.tile_groups(a.group) if module is not baseline else module.groups_list()
            species = np.array(groups)[a.group]
            cells.append((a,species))
            frame = geodesy.EnuFrame(lat, lon)
            e,n,_=frame.geodetic_to_enu(a.lat,a.lon,np.zeros(len(a)))
            digest=hashlib.sha256()
            for i in (0,len(a)//2,len(a)-1):
                tx,ty=int(e[i]//module.TILE),int(n[i]//module.TILE)
                rows=module.tile_items(frame,tx,ty,v,lambda c: True,
                      lambda la,lo: np.full(np.shape(la),12.0),as_json=True)
                with tempfile.TemporaryDirectory() as tmp:
                    module.write_tile(tmp,'v',1,tx,ty,rows,flat=True)
                    data=next(Path(tmp).glob('*.json')).read_bytes()
                    json.loads(data)
                    digest.update(data)
            files.append(digest.hexdigest())
        a,b=(c[0] for c in cells)
        same=all(np.array_equal(getattr(a,f),getattr(b,f)) for f in ('lon','lat','height','radius','rank','yaw','kind','scale'))
        match=np.array_equal(cells[0][1],cells[1][1])
        def records(c):
            rows, names=c
            return {(float(x),float(y),int(k)):str(name) for x,y,k,name in zip(rows.lon,rows.lat,rows.kind,names)}
        left,right=map(records,cells)
        shared=left.keys() & right.keys()
        same_types=sum(left[k]==right[k] for k in shared)
        print(label, lat,lon,len(a),len(b),len(shared),same_types,same,match,files[0]==files[1],
              sorted(set(str(k) for k in cells[0][1] if k.startswith('nz_'))),flush=True)
        if compare is baseline:
            assert same and match and files[0]==files[1]
        else:
            assert any(k.startswith('nz_') for k in cells[0][1])


if __name__=='__main__':
    run()
