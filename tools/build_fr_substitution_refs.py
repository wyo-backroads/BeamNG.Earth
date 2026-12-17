"""Recover directed S itinerary fields from the inputs of the bundled French sign shards."""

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
import gzip
import json
from pathlib import Path
import pickle
import sys
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'server' / 'data'
sys.path.insert(0, str(ROOT / 'server'))

import exitsigns
import frsubstitution


def _records(shards):
    for path in sorted(shards.glob('*/*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            yield from json.load(handle)['objects']


def supplement(records, main, links):
    """Attach at packed sign stations whose source way and approved text are known."""
    def source(ways):
        return {way: refs for way, _, tags in ways
                if (refs := frsubstitution.source_refs(tags, exitsigns._direction(tags)))}

    main_refs, ramp_refs = source(main), source(links)
    for record in records:
        kind, details = record['k'], record['d']
        if kind == 'exit':
            fields = (('label', [details.get('ramp_id')], ramp_refs),
                      ('through_label', [details.get('main_id')], main_refs),
                      ('fr_through_label', [details.get('fr_continuation_id')], main_refs))
        elif kind == 'through':
            fields = (('label', details.get('main_ids', ()), main_refs),)
        else:
            continue
        for field, ways, indexed in fields:
            label = details.get(field)
            if not label or 'fr_itineraries' in label or not (refs := frsubstitution.common_refs(ways, indexed)):
                continue
            displayed = {ref for key in ('routes', 'names', 'fr_full_names') for text in label.get(key, ())
                         for ref in frsubstitution.tokens(text)}
            if displayed == set(refs):
                continue
            yield dict(id=record['id'], point=[record['lon'], record['lat']], kind=kind, field=field,
                       ways=list(ways), legend=frsubstitution.label_signature(label), refs=list(refs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ways', type=Path, required=True, help='Trusted sign-shard first-pass pickle')
    parser.add_argument('--shards', type=Path, default=DATA / 'fr_signs')
    parser.add_argument('--out', type=Path, default=frsubstitution.DATA)
    args = parser.parse_args()
    manifest = json.loads((args.shards / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['overlay'] != 'france' or manifest['format'] != 1:
        parser.error('Requires the France-only mapped sign overlay')
    with args.ways.open('rb') as source:
        main_ways, links, *_ = pickle.load(source)
    rows = sorted(supplement(_records(args.shards), main_ways, links), key=lambda r: (r['id'], r['field']))
    doc = dict(format=1, source=manifest['source'], license=manifest['license'],
               sign_overlay=manifest['built'], records=rows)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print(f'{len(rows)} matching mapped fields {dict(Counter(row["field"] for row in rows))}')


if __name__ == '__main__':
    main()
