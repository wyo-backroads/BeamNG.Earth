"""Build a portable France 4.2.1 ZIP from a clean checkout and pinned Windows inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

import package

ROOT = Path(package.ROOT)
BASE = '22c742b82bb25d6c20ffae3e32f2e1f51a683ea8'
WINDOWS_NATIVE = 'e1fab385ff32c8446096c81ce12106535a46d9050aa6f237cfb662e82aa7c4ea'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def build(inputs, dest):
    if package.version() != '1.11.2-beta' or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError("Expected clean France 1.11.2 checkout")
    commit = git('rev-parse', 'HEAD')
    if git('merge-base', BASE, commit) != BASE:
        raise ValueError("Wrong ancestry")
    hashes = json.loads(Path(__file__).with_name('france421-inputs.json').read_text())
    for path, digest in hashes.items():
        if sha256((inputs / path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    files = package.collect() + ['docs/FRANCE_V421.md', 'docs/FRANCE_V421_CRASH.md',
                                 'docs/FRANCE_V421_DRIVE.md']
    manifest = {}
    with ZipFile(dest, 'w', ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        def store(rel, data):
            if '..' in Path(rel).parts or rel.startswith('/') or rel in manifest:
                raise ValueError(rel)
            manifest[rel] = sha256(data).hexdigest()
            archive.writestr('BeamNG.Earth-1.11.2-beta/' + rel, data)

        tree = {line.split('\t', 1)[1]: line.split()[2] for line in
                git('ls-tree', '-r', 'HEAD').splitlines() if '\t' in line}
        import hashlib
        for name in files:
            data = (ROOT / name).read_bytes()
            blob = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
            if blob != tree.get(name) and name.endswith(".bat"):
                lf = data.replace(b"\r\n", b"\n")
                blob = hashlib.sha1(b"blob %d\0" % len(lf) + lf).hexdigest()
            if blob != tree.get(name):
                raise ValueError("Uncommitted file " + name)
            store(name, data)
        if manifest.get('server/earthfast.pyd') != WINDOWS_NATIVE:
            raise ValueError("Wrong native build")
        for path in hashes:
            runtime = path.endswith('.zip')
            prefix = '.venv/Scripts/' if runtime else '.venv/Lib/site-packages/'
            with ZipFile(inputs / path) as src:
                for name in src.namelist():
                    if name.endswith('/'):
                        continue
                    data = src.read(name)
                    if name == 'python312._pth':
                        data = b'python312.zip\r\n.\r\n..\\Lib\\site-packages\r\n..\\..\r\n..\\..\\server\r\n'
                    store(prefix + name, data)
        store('.venv/.requirements.sha256', manifest['server/requirements.txt'].encode())
        store('FRANCE_BUILD.json', json.dumps(dict(build='France V4.2.1 Optimized', version=package.version(),
              commit=commit, baseline=BASE, native=WINDOWS_NATIVE, windowsInputs=hashes), indent=2).encode())
        store('SHA256SUMS.txt', ''.join(f'{digest}  {name}\n' for name,digest in manifest.items()).encode())
    print(commit, len(manifest), 'entries', dest.stat().st_size, 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    build(args.inputs, args.dest)
