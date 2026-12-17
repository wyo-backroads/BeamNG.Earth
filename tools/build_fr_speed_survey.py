"""Pack the French DSR's surveyed, unconditional B14 and RAPPEL candidates."""

try:
    import npyfirst  # noqa: F401  (apply the server's numerical guard before NumPy)
except ModuleNotFoundError as exc:
    if exc.name != "npyfirst":
        raise
    if __package__:
        from . import npyfirst  # noqa: F401
    elif __name__ == "__main__":
        raise

import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

SERVER = Path(__file__).resolve().parents[1] / 'server'
sys.path.insert(0, str(SERVER))
from frspeedsurvey import SCALE, ROW  # noqa: E402


MEMBER = re.compile(r'sign_extract_([A-Z]{2,3})_(\d{4}-\d{2})\.csv')
TOKEN = r'"([a-zA-Z0-9]+)"\s*=>\s*(?:"([^"]*)"|NULL)'
CHAIN = re.compile(rf'{TOKEN}(?:\s*,\s*{TOKEN})*')
POINT = re.compile(r'([+-]?\d{1,2}\.\d{4})\s*,\s*([+-]?\d{1,3}\.\d{4})')


def speed(value):
    """Return a signed speed. A negative value identifies the exact RAPPEL plate."""
    if CHAIN.fullmatch(value) is None:
        return 0
    faces = tuple((code.upper(), text.strip().casefold()) for code, text in re.findall(TOKEN, value))
    keys = {code for code, _ in faces}
    if len(keys) != len(faces) or keys not in ({'B14'}, {'B14', 'M9Z'}):
        return 0
    values = dict(faces)
    limit = values['B14']
    if not limit.isascii() or not limit.isdecimal() or not 5 <= int(limit) <= 130:
        return 0
    if 'M9Z' in values:
        return -int(limit) if values['M9Z'] == 'rappel' else 0
    return int(limit)


def rows(archive, snapshot):
    points = {}
    with ZipFile(archive) as source:
        names = sorted(name for name in source.namelist() if (match := MEMBER.fullmatch(name))
                       and match[2] == snapshot)
        if not names:
            raise ValueError('The archive contains no CSVs for this survey month')
        for name in names:
            with io.TextIOWrapper(source.open(name), encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != ['code', 'coords']:
                    raise ValueError(f'Unexpected survey export columns in {name}')
                for row in reader:
                    match = POINT.fullmatch(row['coords'])
                    if match is None:
                        continue
                    lat, lon = map(float, match.groups())
                    if not (41.2 <= lat <= 51.25 and -5.4 <= lon <= 9.7):
                        continue
                    xy = round(lat*SCALE), round(lon*SCALE)
                    signed = speed(row['code'])
                    if xy in points and points[xy] != signed:
                        # Rounding can place different signs at the same coordinate.
                        signed = 0
                    points[xy] = signed
    return np.asarray([(lat, lon, value) for (lat, lon), value in sorted(points.items()) if value], dtype=ROW)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--snapshot', default='2025-11')
    parser.add_argument('--out', type=Path, default=SERVER/'data'/'fr_speed_survey.npy.gz')
    args = parser.parse_args()
    records = rows(args.archive, args.snapshot)
    with args.out.open('wb') as output:
        with gzip.GzipFile(fileobj=output, filename='', mode='wb', mtime=0) as stream:
            np.save(stream, records, allow_pickle=False)
    print(f'{len(records)} survey stations, of which {np.count_nonzero(records["speed"] < 0)} RAPPEL')
    print(f'Source SHA256 {hashlib.sha256(args.archive.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    main()
