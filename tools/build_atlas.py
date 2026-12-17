"""Private Windows target using the exact V4.2.1 CPython distribution, with a small Win64 entry."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from package_france421 import ROOT, git, package


def mark():
    """32-bit multi-resolution Windows icon from the Atlas double summit."""
    import struct
    parts = []
    for n in (16,32,48,64):
        raw = bytearray()
        for row in range(n):
            for col in range(n):
                x,y=(col+.5)*40/n-3, (n-row-.5)*40/n-5
                gold = ((0<=x<=19 and 2<=y<=27 and x>=15-(y-2)*.60 and
                         x<=min(15+(y-2)*.58,19-(y-9)*.61)) or
                        (9<=y<=27 and abs(x-23)<=(y-9)*.612 and abs(x-23)>=(y-21)*.5))
                raw.extend((114,191,255,255) if gold else (28,24,12,255))
        mask = bytes(n*((n+31)//32)*4)
        hdr = struct.pack('<IiiHHIIiiII',40,n,n*2,1,32,0,len(raw),0,0,0,0)
        parts.append((n,hdr+raw+mask))
    directory = struct.pack('<HHH',0,1,len(parts))
    offset = 6+16*len(parts)
    for n,body in parts:
        directory += struct.pack('<BBBBHHII',n,n,0,0,1,32,len(body),offset)
        offset += len(body)
    return directory+b''.join(b for _,b in parts)


def resource(manifest):
    version = manifest['atlas']
    v = version.replace('.', ',')+',0'
    return f'''1 ICON "atlas.ico"\n1 VERSIONINFO
FILEVERSION {v}
PRODUCTVERSION {v}
FILEOS 0x40004L
FILETYPE 1
BEGIN
 BLOCK "StringFileInfo"
 BEGIN
 BLOCK "040904b0"
 BEGIN
 VALUE "ProductName", "Atlas"
 VALUE "FileDescription", "Atlas - BeamNG.Earth/Scenery {manifest['scenery']} (Community launcher)"
 VALUE "FileVersion", "{version}"
 VALUE "ProductVersion", "{version}"
 VALUE "OriginalFilename", "Atlas.exe"
 END
 END
 BLOCK "VarFileInfo"
 BEGIN
 VALUE "Translation", 0x409, 1200
 END
END
'''


def array(digest):
    return '{'+','.join(str(b) for b in digest)+'}'


def build(args, work):
    metadata = json.loads((ROOT/'atlas/manifest.json').read_bytes())
    meta = dict(metadata,commit=git('rev-parse','HEAD'))
    if git('merge-base',meta['baseline'],'HEAD')!=meta['baseline'] or package.version()!=meta['foundation']:
        raise ValueError('Unexpected Scenery foundation')
    if git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Commit the source first')
    tree = {line.split('\t',1)[1] for line in git('ls-tree','-r','HEAD').splitlines() if '\t' in line}
    runtime = json.loads((ROOT/'tools/france421-inputs.json').read_bytes())
    region = json.loads((ROOT/'tools/atlas-region.json').read_bytes())
    for folder,pins in ((args.inputs,runtime),(args.regional,region)):
        for name,sha in pins.items():
            if sha256((folder/name).read_bytes()).hexdigest()!=sha:
                raise ValueError(name)
    zpath = work/'payload.zip'
    files = {}
    header = []
    def store(name,content,boot=False):
        if name in files or '..' in Path(name).parts or name.startswith(('/','\\')) or ':' in name:
            raise ValueError(name)
        info = zipfile.ZipInfo(name, (2026,1,1,0,0,0))
        z.writestr(info,content,compress_type=zipfile.ZIP_STORED if boot else zipfile.ZIP_DEFLATED,compresslevel=None if boot else 5)
        digest = sha256(content)
        files[name] = digest.hexdigest()
        if boot:
            offset = info.header_offset+30+len(name.encode('ascii'))
            header.append('{L"'+name+'",%d,%d,%s},' % (offset,len(content),array(digest.digest())))
    with zipfile.ZipFile(zpath,'w') as z:
        store('atlas_boot.py',(ROOT/'atlas_boot.py').read_bytes(),True)
        for whl in sorted(runtime,key=lambda n:not n.endswith('.zip')):
            boot = whl.endswith('.zip')
            prefix = '.venv/Scripts/' if boot else '.venv/Lib/site-packages/'
            with zipfile.ZipFile(args.inputs/whl) as dist:
                for name in dist.namelist():
                    if not name.endswith('/'):
                        data = dist.read(name)
                        if name=='python312._pth':
                            data=b'python312.zip\r\n.\r\n..\\Lib\\site-packages\r\n..\\..\r\n..\\..\\server\r\n'
                        store(prefix+name,data,boot)
        for name in sorted(set(package.collect()) | {n for n in tree if n.startswith('atlas/')}):
            if name not in tree or name.endswith(('.bat','.sh','.exe','.so','.c')) or name.startswith(('tools/','docs/research/')):
                continue
            if name.startswith('docs/') and not name.startswith('docs/licenses/'):
                continue
            if name in ('server/selfupdate.py','server/README.md','README.md'):
                continue
            data=(ROOT/name).read_bytes()
            if name=='atlas/manifest.json':
                data=json.dumps(meta,indent=2).encode()
            store(name,data)
        for name in region:
            store('atlas/region/'+name,(args.regional/name).read_bytes())
        places = json.loads((ROOT/'atlas/spotlight.json').read_bytes())
        store('mod/beamng_earth/lua/ge/extensions/beamngEarth/atlas-places.json',
              json.dumps(dict(places,build=meta['scenery']),ensure_ascii=False).encode())
        store('.venv/.requirements.sha256',files['server/requirements.txt'].encode())
        assert files['server/earthfast.pyd']==meta['native_sha256']
        for name in ('server/placedetails.py','server/earthd.py','start.py','atlas/ui/index.html',
                     'mod/beamng_earth/lua/ge/extensions/beamngEarth/atlas.lua','cliffstock.py','clifftextures.py','LICENSE','CREDITS.md'):
            assert name in files,name
        store('payload.json',json.dumps(files,sort_keys=True).encode())
    with zpath.open('rb') as f:
        import hashlib
        digest = hashlib.file_digest(f,'sha256').digest()
    (work/'payload.h').write_text(
        '#define BUILD_ID L"'+meta['scenery']+'-'+meta['commit'][:12]+'"\n#define PAYLOAD_LEN '+str(zpath.stat().st_size)+
        '\nstatic BYTE expected[]='+array(digest)+';\nstatic struct {const wchar_t *name;DWORD offset,len;BYTE sha[32];} entries[]={\n'+
        '\n'.join(header)+'\n{0}};\n',encoding='ascii')
    (work/'atlas.ico').write_bytes(mark())
    (work/'atlas.rc').write_text(resource(meta),encoding='ascii')
    subprocess.run([args.zig,'rc','/fo','atlas.res','atlas.rc'],cwd=work,check=True)
    subprocess.run([args.zig,'cc','-target','x86_64-windows-gnu','-Oz','-s','-Wl,--subsystem,windows','-I.',
                    str(ROOT/'atlas/bootstrap.c'),'atlas.res','-lbcrypt','-lshell32','-o','win.exe'],cwd=work,check=True)
    with args.dest.open('wb') as out:
        for path in [work/'win.exe',zpath]:
            with path.open('rb') as src:
                shutil.copyfileobj(src,out)
    with zipfile.ZipFile(args.dest) as result:
        if result.testzip() is not None:
            raise ValueError('Broken package')
    with args.dest.open('rb') as f:
        checksum=hashlib.file_digest(f,'sha256').hexdigest()
    args.dest.with_suffix('.exe.sha256').write_text(checksum+'  Atlas.exe\n',encoding='ascii')
    print(meta['commit'],len(files),args.dest.stat().st_size,checksum,flush=True)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs',type=Path)
    parser.add_argument('regional',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--zig',default='zig')
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as d:
        build(args,Path(d))
