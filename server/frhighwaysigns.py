"""French motorway sign faces and connected supports, composed in metres.

One plan supplies both the placement envelope and the rendered geometry. Unknown
colours/distances remain unknown; explicit register data takes precedence over
the conservative generated layout. No US sign dimensions or square filler faces.
"""
import copy
from functools import lru_cache
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re

import numpy as np

import dmath
import dnp
import signmesh as sm
import frdestinations
import frrouterefs
from frroadmesh import BOARD_FACE_Y
from frscenery_signs import BROWN as SCENIC_BROWN, CREAM as SCENIC_CREAM
import frservices
from frsubstitution import tokens as _itinerary_tokens

GAP = .065
TOLL_BAND = .36
TOLL_BADGE_HEIGHT = .46
TOLL_BADGE_CAP = .29
TOLL_BADGE_GAP = .05
PICTOGRAM_WIDTH = .38
PICTOGRAM_GAP = .065
MARK_GUTTER = .14
ITINERARY_CAP = .23
ITINERARY_GAP = .10
# Leave a small opening between a speed cabinet and an exit panel mounted above it.
LANE_STACK_RISE_M = 1.55
# One small separation per printed layer keeps the artwork on its own panel.
LEGEND_Y = BOARD_FACE_Y - sm.PRINT_GAP_M
INSET_FACE_Y = LEGEND_Y
INSET_LEGEND_Y = INSET_FACE_Y - sm.PRINT_GAP_M
MATERIALS = sm.MATERIALS + ['bne_fr_highway_blue', 'bne_fr_highway_green',
                           'bne_fr_highway_glyph_yellow', sm.PRINT_PREFIX + 'highway_blue',
                           SCENIC_BROWN, SCENIC_CREAM]
BLUE, GREEN, YELLOW_GLYPH, BLUE_INK, BROWN, CREAM = range(len(sm.MATERIALS), len(MATERIALS))
LIGHT_LETTERS = ('blue', 'green', 'brown', 'grey')
TOURIST_DATA = Path(__file__).with_name('data') / 'fr_tourist_destination_symbols.json'
# The château's official access directions and the signed OSM A10 Exit 16 ramp
# both identify this route. Other roads labelled for the commune are independent.
REVIEWED_TOURISM = {'1135558978': {'Chambord': ['castle']}}


def full_label(label):
    if not label or not label.get('fr_full_names'):
        return label
    label = dict(label, names=label['fr_full_names'])
    if label.get('fr_full_distances'):
        label['distances'] = label['fr_full_distances']
    return label


def face_font(colour):
    return 'fr_motorway' if colour in ('blue', 'green') else 'l1'


def refs(content):
    routes = frrouterefs.compact(content.get('routes', ()))
    posted = frrouterefs.compact(content.get('fr_posted_route_refs', ()))
    return [ref for ref in dict.fromkeys((*routes, *posted)) if ref[0] != 'S']


def itinerary_refs(label):
    """Directed S itineraries from explicit reference fields and complete legend rows."""
    if not label:
        return ()
    codes = list(_itinerary_tokens(label.get('fr_itinerary')))
    if isinstance(label.get('fr_itineraries'), (list, tuple)):
        codes.extend(code for value in label['fr_itineraries'] for code in _itinerary_tokens(value))
    else:
        for field in ('fr_posted_route_refs', 'routes'):
            codes.extend(ref for ref in frrouterefs.compact(label.get(field, ())) if ref.startswith('S'))
        for field in ('fr_full_names', 'names'):
            codes.extend(code for value in label.get(field, ()) for code in _itinerary_tokens(value))
    return tuple(dict.fromkeys(codes))


def departmental(content):
    own = [ref for ref in refs(content) if not ref.startswith('E')]
    return bool(own) and all(ref.startswith('D') for ref in own)


def branch_lane_count(content):
    value = content.get('fr_branch_lanes')
    return value if type(value) is int and 1 <= value <= 5 and not content.get('ref') else 0


def legend_shape(value, font, italic_suffix=''):
    """Unit-cap glyph positions for legends with small letters or an italic suffix."""
    source = frdestinations.legend_chars(value)
    if not italic_suffix and not any(scale != 1. for _, scale in source):
        return None
    chars = sm.font_text(''.join(c for c, _ in source), font)
    face = sm.face_font(font)
    stretch, spacing = face['horizontal_scale'], face['letter_spacing']
    pairs = face.get('kerning', {})
    cursor, previous, old_scale = 0., '', 1.
    shapes, left, right = [], float('inf'), -float('inf')
    italic_start = len(chars)-len(italic_suffix)
    for i, (char, (_, scale)) in enumerate(zip(chars, source)):
        cursor += pairs.get(previous+char, 0.)*stretch*min(scale, old_scale)
        glyph = sm.glyph_for(char, font)
        l, b, r, t = glyph['bounds']
        if r > l and t > b:
            shapes.append((glyph, cursor, scale, bool(italic_suffix) and i >= italic_start))
            left = min(left, cursor+l*stretch*scale)
            right = max(right, cursor+r*stretch*scale)
        cursor += (glyph['advance']+spacing)*stretch*scale
        previous, old_scale = char, scale
    return shapes, left, right


def legend_width(value, font):
    shaped = legend_shape(value, font)
    return shaped[2]-shaped[1] if shaped else sm.measure(value, font)[0]


def _mapped_symbols(source, names):
    raw = source.get('symbols', source.get('destination:symbol', ()))
    if isinstance(raw, str):
        raw = raw.split(';')
    if not isinstance(raw, (list, tuple)) or len(raw) != len(names):
        raw = ('',)*len(names)
    by_name = source.get('symbols_by_name')
    if not isinstance(by_name, dict) or not by_name:
        return raw
    mapped = {frdestinations.key(name): symbol for name, symbol in by_name.items()}
    return [symbol or mapped.get(frdestinations.key(name), '') for name, symbol in zip(names, raw)]


def _destination_symbols(source, names):
    return [frdestinations.pictogram(name, symbol) for name, symbol in zip(names, _mapped_symbols(source, names))]


@lru_cache(maxsize=1)
def _tourist_catalogue():
    try:
        raw = TOURIST_DATA.read_bytes()
        data = json.loads(raw)
        if data['format'] == 1:
            return hashlib.sha256(raw).hexdigest()[:16], data['ramps'], data.get('mainlines', {})
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None, {}, {}


def tourism_version():
    return _tourist_catalogue()[0]


def _tagged_tourism(tags):
    if not any(k in tags for k in ('destination:symbol', 'destination:symbol:forward', 'destination:symbol:backward')):
        return {}
    import exitsigns

    direction = exitsigns._direction(tags)
    suffix = {1: ':forward', -1: ':backward'}.get(direction, '')
    names = symbols = None
    for key in ('destination', 'destination:street'):
        plain = tags.get(key)
        names = tags.get(key+suffix, plain)
        if names:
            # A generic symbol list describes the generic names only. A
            # direction-specific list may select a different set or order.
            symbols = tags.get('destination:symbol'+suffix,
                               tags.get('destination:symbol') if names == plain else None)
            break
    if (not isinstance(names, str) or not isinstance(symbols, str) or '|' in names or '|' in symbols):
        return {}
    names, symbols = names.split(';'), symbols.split(';')
    if len(names) != len(symbols):
        return {}
    return {name: [symbol] for name, symbol in zip(names, symbols) if name.strip() and symbol.strip()}


def _annotate_tourism(label, mapped):
    if not label or not mapped or label.get('fr_blocks') or label.get('route_only'):
        return label
    indexed = {frdestinations.key(name): symbols for name, symbols in mapped.items()}
    approved = dict(label.get('fr_tourist_names') or {})
    for name in full_label(label).get('names', ()):
        if name in approved:
            continue
        for symbol in indexed.get(frdestinations.key(name), ()):
            if kind := frdestinations.tourist_kind(name, symbol=symbol):
                approved[name] = kind
                break
    return dict(label, fr_tourist_names=approved) if approved != (label.get('fr_tourist_names') or {}) else label


def with_tourist_destinations(obj):
    """Enrich existing destination names using the same exact directed source ways."""
    exit, through = obj.get('exit'), obj.get('through')
    if not (exit or through):
        return obj
    _, ramps, mainlines = _tourist_catalogue()

    def main_symbols(way, tags):
        entry = mainlines.get(str(way), {})
        if entry and 'oneway' in tags:
            from exitsigns import _direction

            if _direction(tags) != entry.get('direction'):
                return {}
        return entry.get('destinations', {})

    if exit:
        rid = exit.get('ramp_id')
        ramp_symbols = ramps.get(str(rid), {}) | _tagged_tourism(exit.get('ramp_tags') or {})
        ramp_symbols |= REVIEWED_TOURISM.get(str(rid), {})
        main_tags = exit.get('main_tags') or {}
        sources = (('label', ramp_symbols),
                   ('through_label', main_symbols(exit.get('main_id'), main_tags) | _tagged_tourism(main_tags)),
                   ('fr_through_label', main_symbols(exit.get('fr_continuation_id'), {})))
        changes = {}
        for field, mapped in sources:
            label = exit.get(field)
            enriched = _annotate_tourism(label, mapped)
            if enriched is not label:
                changes[field] = enriched
        return dict(obj, exit=dict(exit, **changes)) if changes else obj

    # A through station spans several way IDs when its exact attachment point
    # falls on a split. Only an unambiguous way can supply catalogue metadata.
    ways = through.get('main_ids', ())
    if len(ways) == 1:
        label = through.get('label')
        enriched = _annotate_tourism(label, main_symbols(ways[0], through.get('main_tags') or {}))
        if enriched is not label:
            return dict(obj, through=dict(through, label=enriched))
    return obj


def tourist_names(content):
    """Attraction styling for individual, already mapped legends."""
    content = full_label(content) or {}
    names = content.get('names', ())
    colour = content.get('colour')
    approved = {frdestinations.key(n): kind for n, kind in (content.get('fr_tourist_names') or {}).items()}
    blocks = content.get('fr_blocks') or ()
    approved.update((frdestinations.key(n), kind) for block in blocks
                    if block.get('colour') == 'brown'
                    for n, kind in tourist_names(block).items())
    if blocks:
        return {name: approved[k] for name in names if (k := frdestinations.key(name)) in approved}
    result = {}
    for name, symbol in zip(names, _mapped_symbols(content, names)):
        kind = approved.get(frdestinations.key(name)) or frdestinations.tourist_kind(
            name, colour=colour, symbol=symbol)
        if kind:
            result[name] = kind
    return result


def _tourist_symbol(kind):
    return {'castle': 'chateau', 'monument': 'monument'}.get(kind, '')


def reviewed_register(block):
    colour = block.get('colour', 'white')
    register = dict(names=[], colour=colour, italic=bool(block.get('italic')),
                    distances=block.get('distances', ()))
    if suffix := sm.clean(block.get('italic_suffix', '')):
        register['italic_suffix'] = suffix
    source_names = block.get('names', ())
    symbols = _destination_symbols(block, source_names)
    if colour == 'brown':
        tourist = tourist_names(block)
        symbols = [symbol or _tourist_symbol(tourist.get(name)) for name, symbol in zip(source_names, symbols)]
    raw_badges = block.get('route_badge', ())
    if isinstance(raw_badges, str):
        raw_badges = [raw_badges]
    if not isinstance(raw_badges, (tuple, list)):
        raw_badges = ()
    badges, marked = [], []
    for i, legend in enumerate(source_names):
        name = sm.clean(legend)
        if not name:
            continue
        register['names'].append(name)
        badge = ';'.join(frrouterefs.compact(raw_badges[i])) if i < len(raw_badges) else ''
        badges.append(badge)
        marked.append(symbols[i])
    if any(badges):
        register['route_badges'] = badges
    if any(marked):
        register['symbols'] = marked
    if block.get('toll') is True and colour == 'blue':
        register['toll'] = True
    return register


def activity_exit(content):
    """A numbered local activity-zone exit with no signed connecting route.

    A commune qualifying an industrial estate is not evidence of a signed
    green route to its centre. Never override mapped colour or route data.
    """
    names = content.get('names', ())
    if (not content.get('ref') or len(names) < 2 or content.get('fr_blocks')
            or content.get('colour') or refs(content) or frservices.names(content)):
        return False
    return any(re.match(r'^(?:Z ?A(?: ?C)?|Z ?I|ZONE INDUSTRIELLE|ZONE COMMERCIALE|'
                        r'(?:ZONE|PARC) D ACTIVITES?)\b', frdestinations.key(name)) for name in names)


def registers(content, exit=False, directional=False):
    """Explicit registers first; otherwise separate listed green/local poles."""
    supplied = content.get('fr_blocks')
    services = frservices.names(content) if exit else ()
    service_keys = {name.casefold() for name in services}
    service_registers = [dict(names=[name], colour='blue', italic=True, distances=(), service=True)
                         for name in services]
    if supplied:
        mapped = dict(symbols_by_name=content.get('symbols_by_name'))
        registers = [b for source in supplied if (b := reviewed_register(mapped | source))['names']]
        used = {name.casefold() for block in registers for name in block['names']}
        return registers + [block for block in service_registers if block['names'][0].casefold() not in used]
    raw_names = content.get('names', ())
    symbols = _destination_symbols(content, raw_names)
    destinations = [(i, name) for i, value in enumerate(raw_names)
                    if (name := sm.clean(value)) and not _itinerary_tokens(name)
                    and name.casefold() not in service_keys][:6]
    if content.get('route_only'):
        return []                 # a current route number is not a city destination
    tourist = tourist_names(content)
    heritage = [(i, name) for i, name in destinations if raw_names[i] in tourist]
    destinations = [(i, name) for i, name in destinations if raw_names[i] not in tourist]
    distances = content.get('distances', ())

    def mapped_distances(rows):
        return [distances[i] for i, _ in rows] if distances and len(distances) == len(raw_names) else ()

    brown = [dict(names=[name for _, name in heritage], colour='brown', italic=False,
                  distances=mapped_distances(heritage),
                  symbols=[symbols[i] or _tourist_symbol(tourist[raw_names[i]]) for i, _ in heritage])] if heritage else []
    if not destinations:
        return brown + service_registers
    if exit and activity_exit(content):
        return [dict(names=[n], symbols=[symbols[i]], colour='white', italic=False,
                     distances=mapped_distances([(i, n)])) for i, n in destinations] + brown
    colour = content.get('colour')
    if colour not in ('blue', 'green', 'white', 'yellow'):
        routes = refs(content)
        if directional or content.get('fr_expressway') or (exit and not any(r.startswith('A') for r in routes)):
            greens = [(i, n) for i, n in destinations if frdestinations.is_green(n)]
            whites = [(i, n) for i, n in destinations if not frdestinations.is_green(n)]
            return [dict(names=[n for _, n in group], symbols=[symbols[i] for i, _ in group],
                         colour=colour, italic=False, distances=())
                    for group, colour in ((greens, 'green'), (whites, 'white')) if group] + brown + service_registers
        colour = 'blue'
    if distances and len(distances) == len(raw_names):
        distances = mapped_distances(destinations)
    return [dict(names=[n for _, n in destinations], colour=colour, italic=False, distances=distances,
                 symbols=[symbols[i] for i, _ in destinations])] + brown + service_registers


def prop_registers(blocks, *, exit, overhead, confirmation):
    """Apply the Calais and A5 prop layouts to long lists of mapped destinations."""
    registers = []
    for block in blocks:
        count = len(block['names'])
        colour = block['colour']
        if confirmation and colour == 'blue' and count >= 5 and len(block['distances']) == count:
            plates = [(0, 3)] + [(i, i+1) for i in range(3, count)]
        elif count > 3 and ((overhead and colour == 'blue') or (exit and colour in ('blue', 'green', 'white'))):
            plates = [(0, 3), (3, count)]
        else:
            registers.append(block)
            continue
        registers.extend(dict(block, **{k: block[k][a:b] for k in ('names', 'distances', 'symbols', 'route_badges')
                                       if k in block})
                         for a, b in plates)
    return registers


def cartouche_width(ref):
    return max(.70, sm.measure(ref, 'l1')[0]*.22+.18)


def _cartouche_row_width(row):
    return sum(map(cartouche_width, row)) + .04*max(0, len(row)-1)


def _cartouche_rows(refs, width):
    rows = []
    row = []
    for ref in refs:
        if row and _cartouche_row_width([*row, ref]) > width:
            rows.append(row)
            row = []
        row.append(ref)
    if row:
        rows.append(row)
    return rows


def _itinerary_width(code, cap=ITINERARY_CAP):
    return max(.68, sm.measure(code, 'fr_motorway')[0]*cap+.15)


def _exit_badge_width(ref):
    return max(.88, .55+sm.measure(ref, 'l1')[0]*.23)


def compose(content, exit=False, distance='', lanes=2, roadside=False, confirmation=False, side=1):
    content = full_label(content)
    long_advance = roadside and confirmation and content.get('fr_advance_distance', '')
    full_size_advance = long_advance and content.get('fr_advance_full_size') is True
    if long_advance:
        distance = long_advance
        exit, confirmation = True, False
    route_refs = refs(content)
    numbered = sm.clean(content.get('ref', ''))
    department_refs = [ref for ref in route_refs if ref.startswith('D')]
    route_ref = department_refs[0] if exit and not numbered and len(department_refs) == 1 and departmental(content) else ''
    directional = confirmation and departmental(content) and not content.get('distances')
    branch_lanes = (branch_lane_count(content)
                    if exit and not (numbered or route_ref or roadside or distance) else 0)
    blocks = registers(content, exit, directional)
    reviewed = bool(content.get('fr_blocks'))
    reviewed_chip = frrouterefs.normalize(content.get('fr_itinerary'), 'S')
    if reviewed:
        # An authored detour register takes precedence over the general metadata.
        codes = () if reviewed_chip or any(b['colour'] == 'yellow' for b in blocks) else itinerary_refs(content)
    else:
        codes = itinerary_refs(content)
    mapped = tuple(code for code in codes if code != reviewed_chip)
    route_only = bool(not exit and content.get('fr_expressway') and content.get('route_only') and route_refs)
    if not blocks and not route_only and not mapped and not (exit and (numbered or route_refs)):
        return None
    if not reviewed:
        blocks = prop_registers(blocks, exit=exit, overhead=not (exit or roadside or confirmation),
                                confirmation=confirmation)
    lanes = max(1, min(5, int(lanes)))
    cap = .18 if long_advance and not full_size_advance else (.36 if exit or roadside else .40)
    margin = .24
    distance_widths = [max((legend_width(str(d), face_font(b['colour']))*cap for d in b['distances']),
                           default=0.) if confirmation else 0. for b in blocks]
    if confirmation and not reviewed and distance_widths:
        distance_widths = [max(distance_widths)]*len(blocks)
    widths = []
    for b, distance_width in zip(blocks, distance_widths):
        font = face_font(b['colour'])
        text = max(legend_width(n, font)*cap for n in b['names'])
        b['distance_width'] = distance_width+.26 if distance_width else 0.
        mark = max((_destination_mark_width(symbol, badge) for symbol, badge in _row_marks(b)), default=0.)
        b['badge_column'] = mark+MARK_GUTTER if mark else 0.
        widths.append(text + margin*2 + b['distance_width'] + b['badge_column'])
    mapped_through_lanes = content.get('fr_through_lane_count', lanes)
    arrow_lanes = branch_lanes or (lanes if mapped_through_lanes == lanes and
                                  not (exit or confirmation or roadside or route_only) else 0)
    face_lanes = branch_lanes or (lanes if blocks and not (exit or roadside) else 0)
    max_width = 7.2 if (exit and not branch_lanes) or roadside else 16.
    width = min(max_width, max(2.8, max(widths, default=0.), face_lanes*3.25))
    if route_ref:
        route_refs.remove(route_ref)
    route_rows = _cartouche_rows(route_refs, max_width)
    if content.get('fr_stacked_routes') or confirmation and any(b['distances'] for b in blocks):
        national = [ref for ref in route_refs if not ref.startswith('E')]
        europe = [ref for ref in route_refs if ref.startswith('E')]
        if len(national) == 1 and national[0].startswith('A') and len(europe) > 1:
            route_rows = [*_cartouche_rows(europe, max_width), national]
    if route_rows:
        route_width = max(map(_cartouche_row_width, route_rows))
        width = route_width if route_only else max(width, route_width)
    # Even an unnumbered bifurcation needs a pointing arrow on the
    # final roadside panel. Its advance board carries distance instead.
    header = bool(exit and not branch_lanes)
    chip, chip_width = reviewed_chip, .68
    if header and numbered and not chip and len(mapped) == 1:
        candidate, = mapped
        badge = ('N°' if full_size_advance else '')+numbered
        proposed = _itinerary_width(candidate, .21)
        right_space = 1.24 if distance else .88
        if (distance or side == 1) and .18 + _exit_badge_width(badge) + proposed + right_space <= width:
            chip, chip_width, mapped = candidate, proposed, ()
    itinerary_rows = [mapped[i:i+4] for i in range(0, len(mapped), 4)]
    for row in itinerary_rows:
        width = max(width, .36 + sum(_itinerary_width(code) for code in row) + ITINERARY_GAP*(len(row)-1))
    if max(widths, default=0.) > width:
        scale = max(.70, (width-margin*2)/(max(widths)-margin*2))
        cap *= scale
        for b in blocks:
            if b['distance_width']:
                b['distance_width'] = (b['distance_width']-.26)*scale+.26
            available = width-2*margin-b['distance_width']-min(.92, width*.28)
            if b['badge_column'] > available:
                b['badge_scale'] = max(.08, (available-MARK_GUTTER)/(b['badge_column']-MARK_GUTTER))
                b['badge_column'] = MARK_GUTTER+b['badge_scale']*(b['badge_column']-MARK_GUTTER)
    pitch = cap*1.55
    entry_arrow = content.get('fr_entry_arrow') if branch_lanes else None
    arrow_band = .90 if arrow_lanes and not entry_arrow else 0.
    panels = []
    # Exit arrows normally belong in the header. Lane arrows stay with the
    # normal destinations when an additional brown register is present.
    arrow_panel = next((i for i in range(len(blocks)-1, -1, -1) if blocks[i]['colour'] != 'brown'), len(blocks)-1)
    for i, b in enumerate(blocks):
        height = margin*2+len(b['names'])*pitch-(pitch-cap)
        if b.get('toll'):
            height += TOLL_BAND
        if i == arrow_panel:
            height += arrow_band
        panels.append(dict(b, height=height, cap=cap, margin=margin,
                           arrow_lanes=arrow_lanes if i == arrow_panel and not entry_arrow else 0))
    panels.extend(dict(colour='yellow', names=[], height=.55, itineraries=row) for row in itinerary_rows)
    if header:
        panels.insert(0, dict(colour='white', names=[], height=.58, header=True,
                             ref=numbered, route_ref=route_ref, distance=distance,
                             numbered_badge=full_size_advance,
                             itinerary=chip, itinerary_width=chip_width,
                             exit_arrow=not bool(distance), side=side))
    if entry_arrow:
        panels.insert(0, dict(colour='blue', names=[], height=.90, entry_arrow=entry_arrow))
    route_height = .44*len(route_rows)
    height = sum(p['height'] for p in panels)+GAP*max(0, len(panels)-1)
    cursor = height
    for p in panels:
        p['top'], p['bottom'] = cursor, cursor-p['height']
        cursor -= p['height']+GAP
    return dict(width=width, height=height+route_height, panels=panels,
                body_height=height, routes=route_refs, route_rows=route_rows, cap=cap, side=side,
                exit=exit, roadside=roadside, confirmation=confirmation, directional=directional,
                lanes=lanes, branch_lanes=branch_lanes, lane_distance=content.get('fr_lane_distance', ''))


def lane_count(pavements, q, travel, main_ids, tags=None, *, candidate=None):
    import throughsigns
    raw = str((tags or {}).get('lanes', ''))
    if re.fullmatch(r'[1-5]', raw):
        return int(raw)
    if candidate is None:
        candidate = throughsigns._candidate(pavements, q, travel, main_ids)
    if candidate is None:
        return 2
    # Fallback from the rendered full ribbon (paved shoulders included).
    return max(1, min(5, round((candidate[4]-5.)/3.5)))


def planned_panels(content, exit_label, lanes, distance, side):
    branch_lanes = branch_lane_count(exit_label or {}) if not distance else 0
    main_lanes = lanes-branch_lanes if 0 < branch_lanes < lanes else lanes
    panels = []
    for label, is_exit in ((content, False), (exit_label, True)):
        if not label:
            continue
        label = full_label(label)
        panel_lanes = lanes if is_exit else main_lanes
        plan = compose(label, is_exit, distance if is_exit else '', lanes=panel_lanes, side=side)
        if plan:
            panels.append(dict(label=label, exit=is_exit, side=side, fr_plan=plan,
                               width=plan['width'], height=plan['height'], fr_lanes=panel_lanes))
    return panels


def finalize(sign):
    """Retain planned lateral offsets after merging/repositioning assemblies."""
    sign = copy.deepcopy(sign)
    panels = []
    for p in sign['panels']:
        p['fr_plan'] = compose(p['label'], p['exit'], sign.get('distance', '') if p['exit'] else '',
            lanes=p.get('fr_lanes', sign.get('fr_lanes', 2)), side=p.get('side', sign.get('side', 1)))
        if p['fr_plan']:
            p['width'], p['height'] = p['fr_plan']['width'], p['fr_plan']['height']
            if advance := p.get('fr_advance'):
                upper = compose(advance['label'], exit=True, distance=advance['distance'])
                if upper is not None:
                    p['fr_advance_plan'] = upper
                    p['fr_advance_raise'] = p['height']+.10
                    p['width'] = max(p['width'], upper['width'])
                    p['height'] = p['fr_advance_raise']+upper['height']
            if p.get('fr_lane_stacked'):
                p['height'] += LANE_STACK_RISE_M
            panels.append(p)
    sign['panels'] = panels
    if not panels:
        return None
    # A mainline board spans the traffic lanes; exits sit beyond its right edge.
    main = [p for p in panels if not p['exit']]
    exits = [p for p in panels if p['exit']]
    if len(main) > 1:
        names, symbols, routes, tourist, itineraries = [], {}, [], {}, []
        for p in main:
            label = full_label(p['label'])
            codes = itinerary_refs(label)
            if codes or 'fr_itineraries' in label or not label.get('route_only'):
                itineraries.append(codes)
            if not label.get('route_only'):
                group = label.get('names', ())
                tourist.update(tourist_names(label))
                for name, symbol in zip(group, _mapped_symbols(label, group)):
                    if _itinerary_tokens(name):
                        continue
                    if name not in names:
                        names.append(name)
                    if symbol:
                        symbols.setdefault(name, symbol)
            routes.extend(r for r in refs(label) if r not in routes)
        first = next((p for p in main if not p['label'].get('route_only')), main[0])
        label = dict(first['label'], names=names[:6], routes=routes)
        # A common carriageway can have separate lane or station legends. Only
        # promote detours shared by all of them onto the combined through face.
        label['fr_itineraries'] = ([code for code in itineraries[0] if all(code in row for row in itineraries[1:])]
                                   if itineraries else [])
        label.pop('fr_itinerary', None)
        if label['names'] != list(full_label(first['label']).get('names', ())):
            label.pop('fr_blocks', None)
        for field in ('fr_full_names', 'fr_full_distances', 'fr_posted_route_refs', 'distances', 'symbols',
                      'symbols_by_name', 'destination:symbol'):
            label.pop(field, None)
        mapped = {name: symbols[name] for name in label['names'] if name in symbols}
        if mapped:
            label['symbols_by_name'] = mapped
        if tourist:
            label['fr_tourist_names'] = {name: tourist[name] for name in label['names'] if name in tourist}
        first['label'] = label
        plan = compose(first['label'], lanes=first.get('fr_lanes', 2))
        if plan is None:
            return None            # keep the individual approaches eligible for their own supports
        first.update(fr_plan=plan, width=plan['width'], height=plan['height'])
        main = [first]
        panels = main+exits
        sign['panels'] = panels
    if len(main) == len(exits) == 1 and exits[0]['fr_plan']['branch_lanes']:
        direction = exits[0].get('side', sign.get('side', 1))
        main[0]['offset'] = -direction*(exits[0]['width']+.30)/2
        exits[0]['offset'] = direction*(main[0]['width']+.30)/2
        if 'fr_entry_centres' in sign:
            panel = main[0]
            positions = [x-panel['offset'] for x in sign['fr_entry_centres']]
            for register in panel['fr_plan']['panels']:
                if (register.get('arrow_lanes') == len(positions)
                        and all(abs(x)+.46 <= panel['width']/2 for x in positions)):
                    register['lane_centres'] = positions
        if sign.get('fr_decision'):
            # Recomposition at the final mesh export must retain paint-relative
            # arrow positions even when one panel has much longer text.
            for panel in panels:
                for register in panel['fr_plan']['panels']:
                    if register.get('arrow_lanes'):
                        register['lane_centres'] = [x-panel['offset'] for x in panel['fr_lane_positions']]
        return sign
    for p in main:
        p['offset'] = 0.
    extent = max((p['width']/2 for p in main), default=0.)
    cursors = {-1: -extent, 1: extent}
    for p in sorted(exits, key=lambda p: (p.get('side', 1), str(p['label']))):
        side = p.get('side', 1)
        if main:
            p['offset'] = cursors[side]+side*(.30+p['width']/2)
            cursors[side] += side*(.30+p['width'])
    # If the assembly contains only exit panels, center their combined width.
    if not main:
        width = sum(p['width'] for p in exits)+.3*max(0, len(exits)-1)
        shift = (exits[0].get('side', 1)*(exits[0].get('fr_lanes', 2)-1)*3.25/2
                 if len(exits) == 1 else 0.)
        if len(exits) == 1 and not exits[0].get('fr_lane_stacked') and (count := exits[0].get('fr_lane_control')):
            side = exits[0].get('side', 1)
            positions = exits[0].get('fr_lane_positions', ())
            edge = max((side * q for q in positions), default=(count-1)*3.55/2)
            shift = side * (edge + .7 + width/2)
        cursor = -width/2+shift
        for p in exits:
            p['offset'] = cursor+p['width']/2
            cursor += p['width']+.3
    return sign


def colour_index(colour):
    return {'blue': BLUE, 'green': GREEN, 'white': sm.WHITE, 'yellow': sm.YELLOW, 'brown': BROWN}.get(colour, sm.WHITE)


def text(mesh, value, x, z, cap, width, colour='white', left=False, italic=False, right=False, font=None,
         y=LEGEND_Y, italic_suffix=''):
    font = font or face_font(colour)
    shaped = legend_shape(value, font, italic_suffix if value.endswith(italic_suffix) else '')
    ink = legend_width(value, font)*cap
    if left:
        x += min(ink, width)/2
    elif right:
        x -= min(ink, width)/2
    start = len(mesh.p)
    if shaped:
        shapes, lbound, rbound = shaped
        height = min(cap, width/max(rbound-lbound, .01))
        stretch = sm.face_font(font)['horizontal_scale']
        origin = x-(lbound+rbound)*height/2
        material = sm.print_ink(sm.GLYPH_WHITE if colour in LIGHT_LETTERS else sm.GLYPH)
        for glyph, cursor, scale, slanted in shapes:
            l, b, r, t = glyph['bounds']
            u0, v0, u1, v1 = glyph['uv']
            baseline = z+height/2-height*scale
            left_x = origin+(cursor+l*stretch*scale)*height
            right_x = origin+(cursor+r*stretch*scale)*height
            low_z, high_z = baseline+b*height*scale, baseline+t*height*scale
            low_shift, high_shift = (.18*(low_z-z), .18*(high_z-z)) if slanted else (0., 0.)
            mesh.face(material, [(left_x+low_shift,y,low_z),(right_x+low_shift,y,low_z),
                                 (right_x+high_shift,y,high_z),(left_x+high_shift,y,high_z)],
                      [(u0,v0),(u1,v0),(u1,v1),(u0,v1)])
    else:
        mesh.text(value, z, y, cap, width, white=colour in LIGHT_LETTERS,
                  font_key=font, x_offset=x, centre_ink=True, uppercase=False, printed=True)
    if italic:
        # A geometric slant is an illustration of L4, not a supplied L4 font.
        # The local sign basis is orthonormal, so transposing reverses its rotation.
        p = dnp.matmul(np.asarray(mesh.p[start:])-mesh.offset, mesh.axes.T)
        p[:, 0] += .18*(p[:, 2]-z)
        mesh.p[start:] = list(dnp.matmul(p, mesh.axes)+mesh.offset)


def arrow(mesh, x, z, height=.68, side=0, colour='blue'):
    """Broad French lane arrow; side=0 points down, ±1 points to an exit."""
    scale = height/.8
    shaft = [(-.085, .38), (.085, .38), (.085, .78), (-.085, .78)]
    head = [(-.34, .38), (0., 0.), (.34, .38)]
    angle = side*np.pi/4 if side else 0.
    cosine, sine = dmath.cos(angle), dmath.sin(angle)
    rot = np.array([[cosine, -sine], [sine, cosine]])
    mat = CREAM if colour == 'brown' else sm.print_ink(sm.WHITE if colour in LIGHT_LETTERS else sm.BLACK)
    for poly in (shaft, head):
        p = np.asarray(poly)*scale
        if side:
            p -= [0., .4*scale]
            p = dnp.matmul(p, rot.T)
            p += [0., .4*scale]
        mesh.face(mat, [(x+a, LEGEND_Y, z+b) for a, b in p])


def inset_board(mesh, width, height, z, colour, edge, radius):
    import frroadmesh as fr
    ink = BLUE_INK if colour == BLUE else sm.print_ink(colour)
    fr.board(mesh, width, height, z, ink, edge=sm.print_ink(edge), r=radius,
             body=False, face_y=INSET_FACE_Y)


def exit_badge(mesh, ref, x, z):
    width = max(.88, .55+sm.measure(ref, 'l1')[0]*.23)
    anchor = mesh.offset.copy()
    mesh.offset = anchor+dnp.matmul(np.array([x, 0., 0.]), mesh.axes)
    inset_board(mesh, width, .38, z, sm.WHITE, sm.BLACK, .18)
    # Original fork pictogram, kept separate from its number.
    left = -width/2+.13
    for pts in ([(0., -.12), (.04, -.12), (.04, .11), (0., .11)],
                [(.065, -.12), (.105, -.12), (.105, -.01), (.21, .10), (.18, .14), (.065, .015)],
                [(.15, .14), (.26, .14), (.26, .035)]):
        mesh.face(sm.print_ink(sm.BLACK), [(left+a, INSET_LEGEND_Y, z+b) for a, b in pts])
    text(mesh, ref, .14, z, .23, width-.46, y=INSET_LEGEND_Y)
    mesh.offset = anchor


def departmental_inset(mesh, ref, board_width, z, side):
    label = ref[0]+' '+ref[1:]
    width = max(.88, sm.measure(label, 'l1')[0]*.23+.22)
    anchor = mesh.offset.copy()
    x = -side*(board_width/2-.16-width/2)
    mesh.offset = anchor+dnp.matmul(np.array([x, 0., 0.]), mesh.axes)
    inset_board(mesh, width, .36, z, sm.YELLOW, sm.BLACK, .035)
    text(mesh, label, 0., z, .23, width-.14, y=INSET_LEGEND_Y)
    mesh.offset = anchor


def inset_route_width(ref, include_symbol=True):
    return max(.74, sm.measure(ref[0]+' '+ref[1:], 'fr_motorway')[0]*.23+.22)+(.33 if include_symbol else 0.)


def motorway_inset(mesh, ref, centre, z, include_symbol=True):
    import frroadmesh as fr

    width = inset_route_width(ref, include_symbol)
    anchor = mesh.offset.copy()
    mesh.offset = anchor+dnp.matmul(np.array([centre, 0., 0.]), mesh.axes)
    inset_board(mesh, width, .34, z, BLUE, sm.WHITE, .025)
    if include_symbol:
        fr.pictogram(mesh, 'motorway', -width/2+.19, z, .31, y=INSET_LEGEND_Y, white=True)
    shift = .33 if include_symbol else 0.
    text(mesh, ref[0]+' '+ref[1:], shift/2, z, .23, width-.14-shift, 'blue', y=INSET_LEGEND_Y)
    mesh.offset = anchor


def _row_marks(panel):
    return zip_longest(panel.get('symbols', ()), panel.get('route_badges', ()), fillvalue='')


def _route_marks(symbol, badge):
    route_refs = frrouterefs.compact(badge)
    motorway = next((ref for ref in route_refs if ref.startswith('A')), None) if symbol in ('', 'motorway') else None
    return '' if motorway else symbol, [(ref, ref == motorway) for ref in route_refs]


def _route_mark_width(ref, motorway):
    return _itinerary_width(ref, .20) if ref.startswith('S') else inset_route_width(ref, motorway)


def _destination_mark_width(symbol, badge):
    symbol, routes = _route_marks(symbol, badge)
    widths = ([PICTOGRAM_WIDTH] if symbol else []) + [_route_mark_width(*mark) for mark in routes]
    return sum(widths) + PICTOGRAM_GAP*max(0, len(widths)-1)


def _draw_destination_mark(mesh, symbol, badge, x, z, scale=1.):
    import frroadmesh as fr

    symbol, routes = _route_marks(symbol, badge)
    start_x, start = x, len(mesh.p)
    if symbol:
        white = symbol == 'motorway'
        w = PICTOGRAM_WIDTH
        anchor = mesh.offset.copy()
        mesh.offset = anchor+dnp.matmul(np.array([x+w/2, 0., 0.]), mesh.axes)
        inset_board(mesh, w, w, z, BLUE if white else sm.WHITE, sm.WHITE if white else sm.BLACK, .028)
        fr.pictogram(mesh, symbol, 0., z, w*.90, y=INSET_LEGEND_Y, white=white)
        mesh.offset = anchor
        x += w+PICTOGRAM_GAP
    for route, motorway in routes:
        width = _route_mark_width(route, motorway)
        centre = x+width/2
        if route.startswith('S'):
            itinerary_chip(mesh, route, centre, z, width, .34, .20)
        elif route.startswith('A'):
            motorway_inset(mesh, route, centre, z, motorway)
        else:
            bg = fr.route_colour(route)
            dark = bg in (sm.WHITE, sm.YELLOW)
            anchor = mesh.offset.copy()
            mesh.offset = anchor+dnp.matmul(np.array([centre, 0., 0.]), mesh.axes)
            inset_board(mesh, width, .34, z, bg, sm.BLACK if dark else sm.WHITE, .025)
            text(mesh, route[0]+' '+route[1:], 0., z, .23, width-.14, 'white' if dark else 'blue', y=INSET_LEGEND_Y)
            mesh.offset = anchor
        x += width+PICTOGRAM_GAP
    if scale < 1. and len(mesh.p) > start:
        points = np.asarray(mesh.p[start:])
        axis = mesh.axes[0]
        distance = (dnp.matmul(points-mesh.offset, axis)-start_x)*(scale-1.)
        mesh.p[start:] = list(points+distance[:, None]*axis)


def toll_inset(mesh, z):
    import frroadmesh as fr

    legend = 'péage'
    width = sm.measure(legend, 'din')[0]*TOLL_BADGE_CAP+.45
    stroke = .026
    radius = .055
    # The blue sign face also supplies the badge's background. Keep the
    # border and glyphs on one printed layer, with no solid inset between.
    outer = fr._outline(width, TOLL_BADGE_HEIGHT, z, radius)
    inner = fr._outline(width-2*stroke, TOLL_BADGE_HEIGHT-2*stroke, z, radius-stroke)
    for i in range(len(outer)):
        j = (i+1) % len(outer)
        mesh.face(sm.print_ink(sm.WHITE), [(x, INSET_LEGEND_Y, local_z)
                  for x, local_z in (outer[i], outer[j], inner[j], inner[i])])
    text(mesh, legend, 0., z, TOLL_BADGE_CAP, width-.25, 'blue', italic=True, font='din', y=INSET_LEGEND_Y)


def route_cartouches(mesh, rows, z):
    import frroadmesh as fr
    for i, row in enumerate(rows):
        sizes = [cartouche_width(ref) for ref in row]
        cursor = -(sum(sizes)+.04*(len(sizes)-1))/2
        for ref, width in zip(row, sizes):
            local = mesh.offset.copy()
            mesh.offset = local+dnp.matmul(np.array([cursor+width/2, 0., 0.]), mesh.axes)
            material = {'E': GREEN, 'D': sm.YELLOW, 'C': sm.WHITE,
                        'M': sm.CYAN_ROUTE, 'T': sm.CYAN_ROUTE}.get(ref[0], sm.RED)
            dark = material in (sm.YELLOW, sm.WHITE)
            fr.board(mesh, width, .36, z, material, edge=sm.BLACK if dark else sm.WHITE, r=.014)
            mesh.text(ref, z, LEGEND_Y, .23, width-.12, white=not dark,
                      font_key='l1' if dark else 'fr_motorway', centre_ink=True, printed=True)
            for x in (-width*.28, width*.28):
                mesh.box(sm.METAL, (x, .05, z-.23), (.018, .035, .10))
            mesh.offset = local
            cursor += width+.04
        # Adjacent rows share a central stay even when the lower row contains
        # multiple route cartouches of different widths.
        if i < len(rows)-1:
            mesh.box(sm.METAL, (0., .05, z+.22), (.028, .035, .10))
        z += .44


def draw(mesh, plan, x=0., bottom=0.):
    import frroadmesh as fr
    anchor = mesh.offset.copy()
    mesh.offset = anchor+dnp.matmul(np.array([x, 0., 0.]), mesh.axes)
    width = plan['width']
    for p in plan['panels']:
        z = bottom+(p['top']+p['bottom'])/2
        fr.board(mesh, width, p['height'], z, colour_index(p['colour']),
                 edge=CREAM if p['colour'] == 'brown' else sm.WHITE if p['colour'] in LIGHT_LETTERS else sm.BLACK, r=.035)
        if entry_arrow := p.get('entry_arrow'):
            arrow(mesh, entry_arrow*(width/2-.60), z-.34, .68, entry_arrow, 'blue')
            continue
        if p.get('header'):
            if p['ref']:
                number = ('N°' if p.get('numbered_badge') else '')+p['ref']
                badge_width = _exit_badge_width(number)
                exit_badge(mesh, number, -width/2+.16+badge_width/2, z)
                if p['itinerary']:
                    w = p['itinerary_width']
                    itinerary_chip(mesh, p['itinerary'], -width/2+.18+badge_width+w/2, z, w, .35, .21)
            elif p.get('route_ref'):
                departmental_inset(mesh, p['route_ref'], width, z, 1 if p['distance'] else p['side'])
            if p['distance']:
                if p['exit_arrow']:
                    # Keep the number badge and mapped detour code on the
                    # left, with the distance and turn in the free column.
                    label_width = min(1.05, width-p['badge_end']-.88)
                    text(mesh, p['distance'], width/2-.82-label_width/2, z, .24, label_width)
                else:
                    text(mesh, p['distance'], width/2-.65, z, .24, 1.05)
            if p['exit_arrow']:
                arrow(mesh, p['side']*(width/2-.45) if not p['distance'] else width/2-.40,
                      z-.23, .48, p['side'], 'white')
            continue
        if codes := p.get('itineraries'):
            widths = [_itinerary_width(code) for code in codes]
            left = -(sum(widths)+ITINERARY_GAP*(len(widths)-1))/2
            for code, w in zip(codes, widths):
                itinerary_chip(mesh, code, left+w/2, z, w, .35, ITINERARY_CAP)
                left += w+ITINERARY_GAP
            continue
        if p['colour'] == 'yellow' and len(p['names']) == 1 and re.fullmatch(r'S\s*\d+', p['names'][0]):
            # Alternate itinerary: a yellow S-number in a black inset.
            cap = p['cap']
            chip = max(1.1, sm.measure(p['names'][0], 'fr_motorway')[0]*cap+.22)
            itinerary_chip(mesh, p['names'][0], -width/2+.10+chip/2, z, chip, p['height']-.18, cap)
            continue
        cap = p['cap']
        badge_column = p['badge_column']
        badge_scale = p.get('badge_scale', 1.)
        marks = list(_row_marks(p))
        name_max = width-2*p['margin']-badge_column-p['distance_width']
        legend_width_max = max(legend_width(n, face_font(p['colour']))*cap for n in p['names'])
        badge_start = -(badge_column+min(legend_width_max, name_max))/2
        if p['distance_width']:
            badge_start = -width/2+p['margin']
        first_row = bottom+p['top']-p['margin']-cap/2
        for i, name in enumerate(p['names']):
            baseline = first_row-i*cap*1.55
            has_distance = plan['confirmation'] and i < len(p['distances'])
            style = dict(italic=p.get('italic', False), italic_suffix=p.get('italic_suffix', ''))
            if badge_column:
                symbol, badge = marks[i]
                mark_width = _destination_mark_width(symbol, badge)*badge_scale
                if mark_width:
                    mark_left = badge_start+(badge_column-MARK_GUTTER-mark_width)/2
                    _draw_destination_mark(mesh, symbol, badge, mark_left, baseline, badge_scale)
                text(mesh, name, badge_start+badge_column, baseline, cap, name_max,
                     p['colour'], left=True, **style)
            elif has_distance or plan['directional']:
                text(mesh, name, -width/2+p['margin'], baseline, cap, name_max,
                     p['colour'], left=True, **style)
            else:
                text(mesh, name, 0., baseline, cap, name_max, p['colour'], **style)
            if has_distance:
                distance_width = p['distance_width']
                text(mesh, str(p['distances'][i]), width/2-p['margin'], baseline, cap, distance_width,
                     p['colour'], right=True)
        if p.get('toll'):
            legend_bottom = first_row-(len(p['names'])-1)*cap*1.55-cap/2
            toll_inset(mesh, legend_bottom-TOLL_BADGE_GAP-TOLL_BADGE_HEIGHT/2)
        n = p.get('arrow_lanes', 0)
        for i in range(n):
            x_arrow = p['lane_centres'][i] if 'lane_centres' in p else width*((i+.5)/n-.5)
            arrow(mesh, x_arrow, bottom+p['bottom']+.13, .68, colour=p['colour'])
        if n == 2 and plan['lane_distance']:
            text(mesh, plan['lane_distance'], 0., bottom+p['bottom']+.35, .23, width/3, p['colour'], italic=True)
    route_cartouches(mesh, plan['route_rows'], bottom+plan['body_height']+.25)
    mesh.offset = anchor


def itinerary_chip(mesh, legend, x, z, width, height, cap):
    anchor = mesh.offset.copy()
    mesh.offset = anchor+dnp.matmul(np.array([x, 0., 0.]), mesh.axes)
    inset_board(mesh, width, height, z, sm.BLACK, sm.BLACK, .012)
    start = len(mesh.tm)
    mesh.text(legend, z, INSET_LEGEND_Y, cap, width-.12, white=True,
              font_key='fr_motorway', centre_ink=True, printed=True)
    mesh.tm[start:] = [YELLOW_GLYPH] * (len(mesh.tm)-start)
    mesh.offset = anchor


def mounts(sign, beam=None):
    """All panels, including shorter stacks, connect physically to one beam."""
    bottom = float(sign['bottom']-sign['centre'][2])
    if beam is None:
        if any(p.get('fr_lane_stacked') for p in sign['panels']):
            beam = bottom+1.30
        else:
            beam = bottom+max(p['height'] for p in sign['panels'])*.43
    rows = []
    for p in sign['panels']:
        top = bottom+max(raise_z+plan['body_height'] for plan, raise_z in panel_stacks(p))
        lo, hi = bottom+.08, max(top-.06, beam+.18)
        half_spacing = panel_mount_spacing(p)
        for xx in (-half_spacing, half_spacing):
            rows.append(dict(x=p['offset']+xx, bottom=lo, top=hi, beam=beam))
    return beam, rows


def panel_stacks(panel):
    start = LANE_STACK_RISE_M if panel.get('fr_lane_stacked') else 0.
    yield panel['fr_plan'], start
    if upper := panel.get('fr_advance_plan'):
        yield upper, start+panel['fr_advance_raise']


def panel_mount_spacing(panel):
    return min(plan['width'] for plan, _ in panel_stacks(panel))*.30


def support_plan(sign):
    beam, _ = mounts(sign)
    left, right = sign['poles']
    posts = list(zip((left, right), sign['bases']))
    if sign.get('fr_support') == 'cantilever':
        left = min(left, min(p['offset']-p['width']/2 for p in sign['panels'])-.35)
        posts = posts[1:]
    return dict(beam=beam, left=left, right=right, posts=posts)


def roadside_stacks(sign):
    """Compose the independent destination faces on one roadside support."""
    confirmation = sign['kind'] == 'confirmation'
    base = compose(sign['label'], not confirmation, sign.get('distance', ''), roadside=True,
                   confirmation=confirmation, side=sign.get('side', 1))
    if base is None:
        return ()
    stacks = [(base, 0.)]
    height = base['height']
    for partner in sign.get('fr_advance_partners', ()):
        upper = compose(partner['label'], True, partner['distance'], roadside=True, side=partner['side'])
        if upper is None:
            return ()
        stacks.append((upper, height+.10))
        height += .10+upper['height']
    if (sign['kind'] == 'advance' and
            (sign.get('french_shoulder') or 'fr_advance_arm' in sign or len(stacks) > 1)):
        # The shoulder is always on the right. A diverging arm may be
        # on the left, including on a second panel sharing the same post.
        for plan, _ in stacks:
            for p in plan['panels']:
                if not p.get('header') or not p.get('distance') or p['side'] not in (-1, 1):
                    continue
                edge = .16
                if p['ref']:
                    edge += _exit_badge_width(p['ref'])
                    if p['itinerary']:
                        edge += .04+_itinerary_width(p['itinerary'], .21)
                elif p['route_ref']:
                    ref = p['route_ref']
                    edge += max(.88, sm.measure(ref[0]+' '+ref[1:], 'l1')[0]*.23+.22)
                if plan['width']-edge >= 1.45:
                    p.update(exit_arrow=True, badge_end=edge)
    return stacks


def draw_advance_support(mesh, sign, stacks, bottom):
    """Connect every register to the arm or a beam with two grounded posts."""
    arm = sign['fr_advance_arm']
    x, left = arm['post'], arm['left']
    base = arm['base']-sign['centre'][2]-.18
    beam = arm['beam']-sign['centre'][2]
    top = beam+.27
    column_x, plate_x = (.14, .14) if sign.get('fr_deck') else (.18, .30)
    mesh.box(sm.METAL, (x, .39, (base+top)/2), (column_x, .18, (top-base)/2))
    mesh.box(sm.METAL, (x, .39, base+.23), (plate_x, .29, .12))
    if 'left_post' in arm:
        post = arm['left_post']
        low = arm['left_base']-sign['centre'][2]-.18
        mesh.box(sm.METAL, (post, .39, (low+top)/2), (column_x, .18, (top-low)/2))
        mesh.box(sm.METAL, (post, .39, low+.23), (plate_x, .29, .12))
    mesh.box(sm.METAL, ((x+left)/2, .39, beam), ((x-left)/2, .20, .21))
    bottom_rail = bottom+.04
    top_rail = bottom+max(offset+plan['body_height'] for plan, offset in stacks)-.04
    spacing = min(plan['width'] for plan, _ in stacks)*.30
    for rail in (-spacing, spacing):
        mesh.box(sm.METAL, (rail, .09, (bottom_rail+top_rail)/2),
                 (.040, .050, (top_rail-bottom_rail)/2))
        mesh.box(sm.METAL, (rail, .20, beam), (.065, .13, .070))
        for plan, offset in stacks:
            for panel in plan['panels']:
                z = bottom+offset+(panel['top']+panel['bottom'])/2
                mesh.box(sm.METAL, (rail, .046, z), (.080, .041, .032))


def draw_gantry_panels(mesh, sign, beam):
    mesh.transform(sign['centre'], sign['travel'])
    bottom = float(sign['bottom']-sign['centre'][2])
    if count := sign.get('fr_lane_control'):
        from frgantries import BEAM_DEPTH
        from frroaddecor import draw_lane_controls

        stacked = any(p.get('fr_lane_stacked') for p in sign['panels'])
        centre = bottom+.65 if stacked else max(bottom+.65, beam-.50)
        draw_lane_controls(mesh, count, count*3.55, centre, front=BEAM_DEPTH-.42,
                           positions=sign.get('fr_lane_positions', ()), speeds=sign.get('fr_lane_speeds', ()))
    _, rails = mounts(sign, beam)
    for rail in rails:
        lo, hi = rail['bottom'], rail['top']
        mesh.box(sm.METAL, (rail['x'], .10, (lo+hi)/2), (.035, .045, (hi-lo)/2))
        mesh.box(sm.METAL, (rail['x'], .32, beam), (.045, .24, .065))
    for panel in sign['panels']:
        half_spacing = panel_mount_spacing(panel)
        for plan, raise_z in panel_stacks(panel):
            for register in plan['panels']:
                z = bottom+raise_z+(register['top']+register['bottom'])/2
                for off in (-half_spacing, half_spacing):
                    mesh.box(sm.METAL, (panel['offset']+off, .05, z), (.07, .045, .045))
            draw(mesh, plan, panel['offset'], bottom+raise_z)


def build(exits, overheads, origin):
    from frgantries import BEAM_DEPTH

    mesh = sm.Mesh(origin)
    mesh.materials = MATERIALS
    for sign in exits:
        # A generic exit-gore tab is not a French direction panel. Reject
        # legacy or external layout rows as well as suppressing new plans.
        if sign['kind'] == 'ramp':
            continue
        mesh.transform(sign['centre'], sign['travel'])
        stacks = roadside_stacks(sign)
        if not stacks:
            continue
        bottom = float(sign.get('bottom', sign['centre'][2]+2.2)-sign['centre'][2])
        for plan, offset in stacks:
            draw(mesh, plan, bottom=bottom+offset)
        if 'fr_advance_arm' in sign:
            draw_advance_support(mesh, sign, stacks, bottom)
            continue
        plan, _ = stacks[0]
        # Posts stand at the planner's actual ground samples, not a fixed road Z.
        bases = sign.get('bases', [sign['centre'][2]]*2)
        offsets = sign.get('post_offsets', (-.32, .32))
        for i, x in enumerate(off*plan['width'] for off in offsets):
            base = float(bases[min(i, len(bases)-1)]-sign['centre'][2])-.22
            top = bottom+plan['body_height']-.07
            mesh.box(sm.METAL, (x, .10, (base+top)/2), (.045, .055, (top-base)/2))
            for p in plan['panels']:
                mesh.box(sm.METAL, (x, .045, bottom+(p['top']+p['bottom'])/2), (.09, .035, .035))
    for source in overheads:
        sign = finalize(source)
        if sign is None:
            continue
        mesh.transform(sign['centre'], sign['travel'])
        structure = support_plan(sign)
        left, right = structure['left'], structure['right']
        beam = structure['beam']
        reverse = finalize(source['fr_reverse']) if 'fr_reverse' in source else None
        if reverse:
            reverse_offset = sign['centre'][2]-reverse['centre'][2]
            beam = max(beam, mounts(reverse)[0]-reverse_offset)
        # Box-section gantry: continuous columns and a crossbeam behind the faces.
        for x, base in structure['posts']:
            start = float(base-sign['centre'][2])
            top = beam+.29
            column_x, plate_x = (.14, .14) if sign.get('fr_deck') else (.18, .30)
            mesh.box(sm.METAL, (x, BEAM_DEPTH, (start+top)/2), (column_x, .24, (top-start)/2))
            mesh.box(sm.METAL, (x, BEAM_DEPTH, start+.055), (plate_x, .35, .055))
        mesh.box(sm.METAL, ((left+right)/2, BEAM_DEPTH, beam), ((right-left)/2, .23, .22))
        draw_gantry_panels(mesh, sign, beam)
        if reverse:
            draw_gantry_panels(mesh, reverse, beam+reverse_offset)
    if not mesh.t:
        return None
    return (np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), mesh.materials, np.asarray(mesh.tm))
