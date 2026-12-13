"""Normalize the official 2025 SDNSD annex from a pinned local PDF.

See docs/FR_LIAISONS.md for the source and reproduction command. PDF
reading is confined to this optional offline rebuild step.
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
import fr_liaisons as policy

BASE = 'https://www.sdnsd.developpement-durable.gouv.fr/'
PDF = BASE + 'IMG/pdf/annexe2_liaisons_vertes_vf.pdf'
SHA256 = 'af358d813cc509e1823378f320343e794ab95e2b360c973d45928a0fb0f42089'
# Transcribed applicability, with the date on each decision rather than
# later publication dates. Only unambiguous, directed conditions are usable.
SCHEMES = [
    dict(record='NC 2020-18 p1', date='2020-08-11', route='A13',
         url=BASE + 'IMG/pdf/200811__a13_pont-audemer_sdsdi_avis-igr_et_pj.pdf',
         sha256='20a9bbeabf88da918a391a5e51ccdaa7324bf0705592247a8f49b14dd7d315c2',
         context='Bourneville/Toutainville. Pont-Audemer Est and Pont-Audemer Centre approved conditionally.',
         movements=[{'from': 'Paris', 'toward': 'Caen', 'exit': '26', 'legend': 'Brionne',
                     'scope': 'approval requires retention on this exit in this direction'}]),
    dict(record='NCVL 2023-60-2 p1', date='2024-02-22', route='A13',
         url=BASE + 'IMG/pdf/240224__a13_heudebouville_sdsdi_decision_approbation_igr_signefa.pdf',
         sha256='3ae10360cbec9edc584ff036cd5a5754e537a6328001c1cd9b45e6fe295e7ff3',
         context='Heudebouville only. PA de la Fringale correction. No applicable exit legend in the letter.',
         movements=[]),
]


def _rows(page):
    """The pinned spreadsheet exports class markers in a fixed column.

    The PDF sometimes joins adjacent text runs without a separator. Read
    individual character positions so route tokens survive long link titles.
    The visible title duplicates the two endpoint cells and may be clipped.
    """
    columns = (120, 150, 214, 323.5, 491.5, 848)
    spans = [s for block in page.get_text('rawdict')['blocks'] for line in block.get('lines', ())
             for s in line['spans']]
    rows = []
    for span in spans:
        x, y = span['origin']
        chars = span['chars']
        text = ''.join(c['c'] for c in chars)
        if x < columns[0]:
            baseline = y
            fields = [[text], [], [], [], [], []]
            rows.append(fields)
        elif (rows and abs(y-baseline) < 10 and text not in ('Nom de la liaison', 'Itinéraire', 'Observations')
              and not text.startswith(('Pôle', 'Liaisons '))):
            for j, (a, b) in enumerate(zip(columns, columns[1:]), 1):
                part = ''.join(c['c'] for c in chars if a <= c['origin'][0] < b).strip()
                if part:
                    fields[j].append(part)
    for fields in rows:
        values = [' '.join(' '.join(v).split()) for v in fields]
        if values[1] in ('III', 'IV', 'V'):
            yield values


def _name(cell):
    return re.split(r'\s+\(|\s+[0-9]+\)$', cell, maxsplit=1)[0]


def build(path):
    if path.stat().st_size != 4156352 or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Unknown SDNSD layout or revision. Review source before rebuilding.')
    import pymupdf
    links = []
    with pymupdf.open(path) as pdf:
        for page_no, page in enumerate(pdf, 1):
            for number, (start, cls, end, _, itinerary, note) in enumerate(_rows(page), 1):
                links.append(dict(record=f'p{page_no:03d}-{number:02d}', origin=_name(start),
                                  destination=_name(end), endpoints=[start, end], category=cls,
                                  itinerary=itinerary, note=note, runs=list(policy.runs(itinerary))))
    if len(links) != 4982 or sum(bool(r['itinerary']) for r in links) != 4979:
        raise ValueError('Unexpected number of SDNSD records')
    return dict(format=policy.FORMAT, revision='2025-07-25', order='ATDT2509061A',
                url=PDF, sha256=SHA256, attribution='Ministère chargé des transports, Licence Ouverte 2.0',
                links=links, schemes=SCHEMES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    parser.add_argument('--out', type=Path, default=policy.DATA)
    args = parser.parse_args()
    doc = build(args.pdf)
    raw = json.dumps(doc, separators=(',', ':'), ensure_ascii=False, sort_keys=True).encode('utf-8')
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb', mtime=0) as f:
        f.write(raw)
    packed = buf.getvalue()
    args.out.write_bytes(packed)
    print(len(doc['links']), 'rows,', sum(1 for row in doc['links'] if policy.usable(row)),
          'eligible,', len(packed), 'bytes, SHA-256', hashlib.sha256(packed).hexdigest())


if __name__ == '__main__':
    main()
