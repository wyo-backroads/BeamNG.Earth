"""Keep explicit tourism symbols on the exact directed ways in the French sign index."""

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
import unicodedata

import build_sign_tags
import exitsigns


TOURIST_SYMBOLS = frozenset({
    'historic', 'world_heritage_site', 'conservation_area', 'fr:museum_of_france', 'fr:ranked_site',
    'fr:protected_coast', 'fr:briere_regional_park', 'fr:gascony_heathland_regional_park',
    'fr:northern_vosges_regional_park',
})


def name(value):
    return unicodedata.normalize('NFC', ' '.join(value.split()))


def destinations(tags, extra, direction):
    """Preserve empty symbol slots. Only an explicit label/symbol pairing is evidence."""
    if not direction:
        return {}
    names = [name(text) for text in tags.get('destination', '').split(';')]
    suffix = ':forward' if direction == 1 else ':backward'
    signed = tags.get('destination'+suffix)
    if signed is not None and [name(text) for text in signed.split(';')] != names:
        return {}
    slots = extra.get('destination:symbol', '').split(';')
    if len(names) != len(slots) or not all(names) or len({n.casefold() for n in names}) != len(names):
        return {}
    paired = {}
    for legend, slot in zip(names, slots):
        symbols = [token.strip().lower() for token in slot.split(',')]
        kept = list(dict.fromkeys(token for token in symbols if token in TOURIST_SYMBOLS))
        if kept:
            paired[legend] = kept
    return paired


def build(main, links, sign_tags, overlay):
    manifest = json.loads((overlay/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('overlay') != 'france':
        raise ValueError('Expected an additive French sign index')
    lookups = {}
    for kind, ways in (('through', main), ('exit', links)):
        found = {}
        for way, _, tags in ways:
            if way in sign_tags:
                direction = exitsigns._direction(tags)
                if labels := destinations(tags, sign_tags[way], direction):
                    found[way] = direction, labels
        lookups[kind] = found

    ramps, mainlines = {}, {}
    for path in sorted(overlay.glob('*/*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            objects = json.load(stream)['objects']
        for obj in objects:
            kind, row = obj['k'], obj['d']
            if kind not in lookups:
                continue
            label = row['label']
            mapped = {name(text).casefold() for text in label.get('fr_full_names') or label['names']}
            ids = (row['ramp_id'],) if kind == 'exit' else row.get('main_ids', ())
            for way in ids:
                direction, labels = lookups[kind].get(way, (0, {}))
                paired = {legend: icons for legend, icons in labels.items() if legend.casefold() in mapped}
                if not paired:
                    continue
                if kind == 'exit':
                    ramps.setdefault(way, {}).update(paired)
                else:
                    record = mainlines.setdefault(way, {'direction': direction, 'destinations': {}})
                    record['destinations'].update(paired)
    return dict(format=1, license=manifest['license'], source=manifest['source'],
                ramps=ramps, mainlines=mainlines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Pinned OSM PBF or trusted sign-index ways.pickle intermediate')
    parser.add_argument('overlay', type=Path, help='Existing French sign index from that snapshot')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.source.suffix == '.pickle':
        with args.source.open('rb') as stream:
            main_ways, links, _, _, _, _, sign_tags = pickle.load(stream)
    else:
        sign_tags = {}
        main_ways, links, *_ = build_sign_tags.first_pass(str(args.source), sign_tags)
    doc = build(main_ways, links, sign_tags, args.overlay)
    args.output.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2)+'\n', encoding='utf-8')
    print(f"{len(doc['ramps'])} exit ways, {len(doc['mainlines'])} mainline ways")


if __name__ == '__main__':
    main()
