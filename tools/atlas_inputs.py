"""Acquire the same pinned Windows runtime on a hosted builder as on the offline builder."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen


def acquire(dest):
    pins = json.loads(Path(__file__).with_name('france421-inputs.json').read_bytes())
    dest.mkdir(exist_ok=True, parents=True)
    runtime = 'python-3.12.10-embed-amd64.zip'
    if runtime not in pins:
        raise ValueError('Check the Python build and ABI before changing the runtime.')
    with tempfile.TemporaryDirectory() as tmp:
        requirements = Path(tmp) / 'windows.txt'
        lines = []
        for filename, digest in pins.items():
            if filename == runtime:
                continue
            name, version, _ = filename.split('-', 2)
            lines.append(f'{name}=={version} --hash=sha256:{digest}')
        requirements.write_text('\n'.join(lines) + '\n', encoding='ascii')
        subprocess.run([sys.executable, '-m', 'pip', 'download', '--dest', str(dest),
                        '--only-binary=:all:', '--no-deps', '--require-hashes',
                        '--platform', 'win_amd64', '--python-version', '3.12',
                        '--implementation', 'cp', '--abi', 'cp312', '-r', str(requirements)], check=True)
    with urlopen('https://www.python.org/ftp/python/3.12.10/' + runtime, timeout=90) as response:
        data = response.read()
    if sha256(data).hexdigest() != pins[runtime]:
        raise ValueError('Unexpected CPython distribution')
    (dest / runtime).write_bytes(data)
    for name, digest in pins.items():
        if sha256((dest / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    print(f'Checked {len(pins)} Windows inputs')


if __name__ == '__main__':
    acquire(Path(sys.argv[1]))
