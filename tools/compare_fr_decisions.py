"""Compare two trusted offline French motorway archives and index unresolved decisions.

Count incoming choices separately from branch legends. This measures evidence
and eligibility before placement. Run audit_fr_decisions.py --generated for
actual geometry. The optional report is from the newer builder's --report.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import zipfile


def read(path):
    with zipfile.ZipFile(path) as archive:
        rows = {}
        for name in sorted(archive.namelist()):
            for row in json.loads(archive.read(name)):
                key = row['id'], row['way']
                if key in rows:
                    raise ValueError(f'Duplicate ownership {key}')
                rows[key] = row
        if len(rows) != json.loads(archive.comment)['count']:
            raise ValueError('Catalogue count mismatch')
        return rows


def status(row):
    return 'absent' if row is None else 'eligible' if row['eligible'] else row['reason']


def proof(branch):
    return branch.get('provenance', {}).get('category') or branch.get('evidence') or 'unknown'


def summarize(previous, current, extra, writer):
    newly_named, evidence, gains, losses, combinations = (Counter() for _ in range(5))
    checks = Counter()
    writer.writerow(('node', 'incoming', 'lon', 'lat', 'before', 'after', 'left_to_right_ways',
                     'branch_sources', 'continuity_gaps'))
    for key in sorted(previous.keys() | current.keys()):
        old, new = previous.get(key), current.get(key)
        row = new or old
        before, after = status(old), status(new)
        categories = []
        gaps = []
        if new:
            prior = {b['way']: b for b in old['branches']} if old else {}
            for b in new['branches']:
                source = proof(b)
                categories.append(source)
                evidence[source] += 1
                p = b.get('provenance', {})
                checks['official_itinerary_support'] += bool(p.get('scheme'))
                checks['additional_provider_match'] += bool(b.get('provider_matches'))
                gaps.extend(p.get('continuity_gaps', ()))
                checks['conflicting_evidence_arms'] += bool(b.get('conflicts'))
                prev = prior.get(b['way'])
                if prev and not prev['names'] and b['names'] and new['eligible']:
                    newly_named[source] += 1
            checks['two_feeders'] += bool(new.get('feeders'))
            checks['reviewed'] += bool(new['verified'])
        if after == 'eligible' and before != after:
            gains[before] += 1
            combinations[' + '.join(sorted(categories))] += 1
        if before == 'eligible' and after != before:
            losses[after] += 1
        if old and old['verified']:
            checks['reviewed_unchanged'] += bool(new and new['eligible'] and new['verified']
                and [(b['way'], b['names'], b['route'], b.get('toll')) for b in new['branches']]
                == [(b['way'], b['names'], b['route'], b.get('toll')) for b in old['branches']])
        writer.writerow((*key, *row['approach'][-1], before, after,
                         '|'.join(str(b['way']) for b in row['branches']), '|'.join(categories),
                         '|'.join(map(str, sorted(set(gaps))))))
    for r in extra:
        writer.writerow((r['id'], r['way'], *r['point'], 'outside_plan', r['reason'],
                         '|'.join(map(str, r['arms'])), '', ''))
    return dict(scope='Source inventory only. No placement or visibility credit.',
                license='© OpenStreetMap contributors, ODbL 1.0. See server/data/fr_signs.NOTICE.md.',
                before=Counter(map(status, previous.values())), after=Counter(map(status, current.values())),
                additional_review=Counter(r['reason'] for r in extra), became_eligible=gains,
                gains_by_evidence_pair=combinations, withheld=losses,
                previously_unnamed_now_eligible_arms=newly_named, all_arm_evidence=evidence,
                checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous', type=Path)
    parser.add_argument('current', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_bytes()) if args.report else {}
    old, new = read(args.previous), read(args.current)
    with zipfile.ZipFile(args.current) as archive:
        hashes = json.loads(archive.comment)['inputs_sha256']
    if report and (report['kept'] != len(new) or report['inputs'] != hashes):
        parser.error('Mismatched generation report')
    with args.csv.open('w', newline='', encoding='utf-8') as f:
        totals = summarize(old, new, report.get('omitted', ()), csv.writer(f))
    totals['archive_sha256'] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.previous, args.current)]
    args.out.write_text(json.dumps(totals, ensure_ascii=False, sort_keys=True, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
