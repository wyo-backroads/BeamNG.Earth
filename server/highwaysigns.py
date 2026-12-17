"""Exit, overhead destination and mile-marker signs of a road tile (from cody196's PR #363), from the weekly sign
shards (railtags.SignTags: tools/build_sign_tags.py over the OSM planet) and the tile's generated road geometry."""
import json
import logging
import math
from pathlib import Path
import threading
import time
from concurrent.futures import CancelledError

import numpy as np
import dmath
import dnp

import exitsigns
import milemarkers
import legacyshields
import routemarkers
import routerepeaters
import plazas
import railtags
import roads
import signroads
import signlayout
import signmesh
import signshards
import throughsigns
import travelboards

log = logging.getLogger('earthd.highwaysigns')
FRANCE_LAYOUT_VERSION = 34
FRANCE_OVERLAY_DIR = Path(__file__).with_name('data') / 'fr_signs'
MAX_SIGN_CONTEXTS = 4  # bounded owner sets if the urban or measured-width provider changes at teleport
FRANCE_MATCH_M = 150.
FRANCE_MAIN_TAGS = ('highway', 'ref', 'lanes', 'int_ref', 'oneway', 'motorroad', 'expressway')


def french_here(frame, box):
    """French layout membership at the tile's own position, even across an anchor's border."""
    import euguardrails

    if not euguardrails.enabled():
        return False
    import countrybounds

    x0, y0, x1, y1 = box
    samples = [frame.enu_to_geodetic(x, y, 0.) for x, y in
               ((x0, y0), (x0, y1), (x1, y0), (x1, y1), ((x0 + x1) / 2, (y0 + y1) / 2))]
    return 'FR' in countrybounds.bundled().codes_at([(la, lo) for la, lo, _ in samples])


def _open_french_overlay(path):
    if path is None:
        return None, frozenset()
    path = Path(path)
    try:
        manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None, frozenset()
    if not isinstance(manifest, dict) or manifest.get('format') != signshards.FORMAT or (
            manifest.get('zoom') != signshards.ZOOM or manifest.get('overlay', 'france') != 'france'):
        return None, frozenset()
    built = manifest.get('built')
    if not isinstance(built, str) or not built:
        return None, frozenset()
    cells = frozenset((int(p.parent.name), int(p.name[:-8])) for p in path.glob('*/*.json.gz')
                      if p.parent.name.isdecimal() and p.name[:-8].isdecimal())
    if not cells:
        return None, cells
    index = railtags.SignTags(None, None, local=str(path))
    index.built = 'local:' + built
    return index, cells


def _guide_search_box(box):
    x0, y0, x1, y1 = box
    m = max(exitsigns.QUERY_MARGIN + signlayout.MARGIN, routerepeaters.HALO_M)
    return x0 - m, y0 - m, x1 + m, y1 + m


def _query_bounds(frame, box):
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
    return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())


def _same_directed_station(a, b, kind):
    """The exact source way can cover more than one station. Match its position and travel, too."""
    scale = np.array([111320. * dmath.cos(math.radians(b['lat'])), 110540.])
    delta = (np.array([a['lon'], a['lat']]) - [b['lon'], b['lat']]) * scale
    if dnp.norm(delta) > FRANCE_MATCH_M:
        return False
    headings = []
    for obj in (a, b):
        path = np.asarray(obj[kind].get('approach', ()), dtype=float)
        if path.ndim != 2 or path.shape[0] < 2 or path.shape[1] != 2:
            return False
        start = path[-2] if kind == 'exit' else path[0]
        step = (path[-1] - start) * scale
        length = dnp.norm(step)
        if not length > 0.01:
            return False
        headings.append(step / length)
    return dnp.matmul(*headings) >= .85


def _supplement_itineraries(current, supplemental):
    """Fill absent diversion numbers from another record of the same directed sign."""
    import frhighwaysigns

    if (current.get('fr_blocks') or isinstance(current.get('fr_itineraries'), (list, tuple))
            or frhighwaysigns.itinerary_refs(current)):
        return current
    if refs := frhighwaysigns.itinerary_refs(supplemental):
        return dict(current, fr_itineraries=list(refs))
    return current


def _supplement_french_exit(official, local, country):
    current, supplemental = official['exit'], local['exit']
    if current.get('fr_mapped_fallback') and _same_directed_station(official, local, 'exit'):
        return dict(local, id=official['id'])
    if current.get('fr_bundled') or current.get('fr_reference'):
        return official
    main_ids = set(current.get('main_ids', ()))
    if not main_ids.intersection(supplemental.get('main_ids', ())):
        return official
    fields = {}
    tags = current.get('main_tags') or {}
    known = supplemental.get('main_tags') or {}
    missing_tags = {k: known[k] for k in FRANCE_MAIN_TAGS if known.get(k) and not tags.get(k)}
    if missing_tags:
        fields['main_tags'] = dict(tags, **missing_tags)
    main_id = supplemental.get('main_id')
    if not current.get('main_id') and main_id in main_ids:
        fields['main_id'] = main_id
    if not current.get('through_label') and not current.get('fr_through_label') and supplemental.get('fr_through_label'):
        fields['fr_through_label'] = supplemental['fr_through_label']
        if not current.get('fr_continuation_id') and supplemental.get('fr_continuation_id'):
            fields['fr_continuation_id'] = supplemental['fr_continuation_id']
    import frservices
    service_names = frservices.names(supplemental['label'])
    label = _supplement_itineraries(current['label'], supplemental['label'])
    known_services = {name.casefold() for name in frservices.names(label)}
    if any(name.casefold() not in known_services for name in service_names):
        label = dict(label, fr_services=frservices.names(label)+[
            name for name in service_names if name.casefold() not in known_services])
    if label is not current['label']:
        fields['label'] = label
    if not fields:
        return official
    if not _same_directed_station(official, local, 'exit') or country.at(official['lat'], official['lon']) != 'FR':
        return official
    return dict(official, exit=dict(current, **fields))


def _merge_french(live, local, country):
    """Add French source records without displacing official or reviewed content."""
    keep = list(live)
    by_id = {obj['id'] for obj in live}
    ramps, ways = {}, {}
    for i, obj in enumerate(live):
        if extra := obj.get('exit'):
            ramps.setdefault(extra.get('ramp_id'), []).append(i)
        elif extra := obj.get('through'):
            for way in extra.get('main_ids', ()):
                ways.setdefault(way, []).append(i)
    countries = country.codes_at([(r['lat'], r['lon']) for r in local])
    for obj, code in zip(local, countries):
        if code != 'FR':
            continue
        if extra := obj.get('exit'):
            ramp = extra.get('ramp_id')
            if not ramp:
                continue
            same_ramp = ramps.setdefault(ramp, [])
            if same_ramp:
                for i in same_ramp:
                    merged = _supplement_french_exit(keep[i], obj, country)
                    if merged is not keep[i]:
                        keep[i] = merged
                        break
                continue
            if obj['id'] in by_id:
                continue
            same_ramp.append(len(keep))
        elif extra := obj.get('through'):
            main = extra.get('main_ids', ())
            if not main:
                continue
            same_way = {i for way in main for i in ways.get(way, ())}
            matches = [i for i in same_way if _same_directed_station(keep[i], obj, 'through')
                       and country.at(keep[i]['lat'], keep[i]['lon']) == 'FR']
            if matches:
                if len(matches) == 1:
                    i = matches[0]
                    current = keep[i]['through']
                    label = _supplement_itineraries(current['label'], extra['label'])
                    if label is not current['label']:
                        keep[i] = dict(keep[i], through=dict(current, label=label))
                continue
            if obj['id'] in by_id:
                continue
            for way in main:
                ways.setdefault(way, []).append(len(keep))
        else:
            continue
        keep.append(obj)
        by_id.add(obj['id'])
    return keep


def _destination_fallbacks(objects, bounds):
    """Use the directed offline graph only after collecting published and reviewed destinations."""
    import frdestinationfallbacks
    from frmotorway_layout import _has_destinations

    candidates = list(frdestinationfallbacks.query(bounds))
    if not candidates:
        return objects

    result = list(objects)
    by_id = {obj['id'] for obj in result}
    exits, through = {}, {}
    for i, obj in enumerate(result):
        if extra := obj.get('exit'):
            exits.setdefault(extra['ramp_id'], []).append(i)
        elif (extra := obj.get('through')) and not extra['label'].get('fr_advance_distance'):
            for wid in extra['main_ids']:
                through.setdefault(wid, []).append(i)

    for obj in candidates:
        if extra := obj.get('exit'):
            ramp = extra['ramp_id']
            if ramp in exits:
                for i in exits[ramp]:
                    current = result[i]['exit']
                    inferred = extra['label']
                    names = _has_destinations(inferred)
                    routes = inferred.get('routes') if not current['label'].get('routes') else None
                    if (current.get('fr_reference') or current.get('fr_bundled') or
                            _has_destinations(current['label']) or not (names or routes) or
                            not _same_directed_station(result[i], obj, 'exit')):
                        continue
                    label = dict(current['label'])
                    if names:
                        label.update(names=inferred['names'])
                        label.pop('route_only', None)
                        for field in ('fr_full_names', 'symbols_by_name'):
                            if inferred.get(field) and not label.get(field):
                                label[field] = inferred[field]
                    if routes:
                        label['routes'] = routes
                    result[i] = dict(result[i], exit=dict(current, label=label,
                                                         fr_inferred_destination=extra['fr_inferred_destination']))
                continue
            if obj['id'] in by_id:
                continue
            exits[ramp] = [len(result)]
            obj = dict(obj, exit=dict(extra, fr_bundled=True, fr_only=True))
        else:
            extra = obj['through']
            neighbours = {i for wid in extra['main_ids'] for i in through.get(wid, ())}
            if (obj['id'] in by_id or any(_same_directed_station(result[i], obj, 'through') for i in neighbours)):
                continue
            for wid in extra['main_ids']:
                through.setdefault(wid, []).append(len(result))
            obj = dict(obj, through=dict(extra, fr_bundled=True, fr_only=True))
        by_id.add(obj['id'])
        result.append(obj)
    return result


class Source:
    """The sign records (SignTags) and the stable road neighbourhoods signs are placed in (signroads.Context)."""

    def __init__(self, md, tags=None, french_dir=FRANCE_OVERLAY_DIR):
        self.tags = tags if tags is not None else railtags.SignTags(md.cache_dir, md.fetcher)
        self.french_overlay, self._french_cells = _open_french_overlay(french_dir)
        self.md = md
        self.shields = legacyshields.Source(getattr(md, 'cache_dir', None))
        self.repeaters = routerepeaters.Source(md.raw_dir, md.fetcher) if hasattr(md, 'raw_dir') else None
        self.boards = travelboards.Source(md) if hasattr(md,'raw_dir') and hasattr(md,'cell') else None
        self.contexts = {}
        self._context_joins = None
        if hasattr(md, 'raw_dir') and getattr(md, 'fetcher', None) is not None:
            from frmotorway_layout import MainlineTags
            self.french_mainlines = MainlineTags(md.raw_dir, md.fetcher)
        else:
            self.french_mainlines = None
        self.lock = threading.Lock()
        self.warned = -float('inf')

    def close(self):
        pass

    def version(self):
        """The sign data's build in use, or None (none yet)."""
        legacy = self.shields.version()
        version = self.tags.version()
        result = (version, legacy) if legacy else version
        import euguardrails
        if euguardrails.enabled():
            import frdestinationfallbacks
            import frdistanceboards
            import frdecisions
            import frentrygantries
            import frhighwaysigns
            import frinterchange
            import frmillauapproachsigns
            import frnextservice
            import frrappel
            import frroaddecor
            import frscenery
            import frservices
            import frsos
            import frspeedsurvey
            import frsubstitution
            import frtollsource
            result = (result, FRANCE_LAYOUT_VERSION, frroaddecor.version(), frservices.version(),
                      frdistanceboards.version(), frtollsource.version(), frtollsource.gantry_version(), frsos.version(),
                      frscenery.version(), frnextservice.version(), frinterchange.version(), frrappel.version(),
                      frhighwaysigns.tourism_version(), frdestinationfallbacks.version(), frspeedsurvey.version(),
                      frsubstitution.version(), frmillauapproachsigns.VERSION, frentrygantries.version(),
                      frdecisions.version())
        return (result,travelboards.version()) if self.boards is not None else result

    def french_overlay_version(self, frame, box):
        """A cache stamp only for sign tiles that can actually use the local index."""
        if self.french_overlay is None or not self._french_cells or not (railtags.ON and railtags.SIGNS_ON):
            return ()
        import euguardrails

        if not euguardrails.enabled():
            return ()
        lon0, lat0, lon1, lat1 = _query_bounds(frame, _interchange_search_box(box))
        xa, ya = signshards.tile(lat1, lon0)
        xb, yb = signshards.tile(lat0, lon1)
        if not any((x, y) in self._french_cells for x in range(xa, xb + 1) for y in range(ya, yb + 1)):
            return ()
        if not french_here(frame, box):
            return ()
        import countrybounds

        return ('fr-sign-overlay', self.french_overlay.version(), countrybounds.signature())

    def context(self, urban, widths):
        # A late lane, rail or drive join replaces decoded road cells. Cached overlaps and
        # pavement plans would otherwise bypass the refreshed layers on the next sign tile.
        import mapdata

        key = (urban, widths)
        versions = getattr(self.md, 'versions', None)
        joins = mapdata._joins(versions()) if callable(versions) else None
        with self.lock:
            if joins != getattr(self, '_context_joins', None):
                self.contexts.clear()
                self._context_joins = joins
            if key not in self.contexts:
                if len(self.contexts) >= MAX_SIGN_CONTEXTS:
                    self.contexts.pop(next(iter(self.contexts)))
                self.contexts[key] = signroads.Context(
                    lambda cell: self.md.cell(cell, layers=('roads',), kind='demand').layers.get('roads'),
                    urban, widths)
            return self.contexts[key]

    def objects(self, frame, box, board_box=None):
        """The sign records in box (x0, y0, x1, y1 of frame), in the sign modules' form."""
        # Bundled references remain available when the optional weekly index is
        # unpublished, empty here, or temporarily unavailable.
        objects = milemarkers.query(frame, box)
        x0, y0, x1, y1 = box
        lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
        objects += self.shields.query(float(np.min(lon)), float(np.min(lat)), float(np.max(lon)), float(np.max(lat)))
        try:
            objects += self.tags.query(float(np.min(lon)), float(np.min(lat)), float(np.max(lon)), float(np.max(lat)))
        except (CancelledError, MemoryError):
            raise
        except Exception as error:
            import revisit
            revisit.fault(here=True)
            now = time.monotonic()
            if now - self.warned >= 60.:
                self.warned = now
                log.warning('OSM signs unavailable; bundled mile markers remain: %s: %s', type(error).__name__, error)
        if self.boards is not None:
            try:
                bla,blo=lat,lon
                if board_box is not None:
                    bx0,by0,bx1,by1=board_box
                    bla,blo,_=frame.enu_to_geodetic(np.array([bx0,bx1,bx0,bx1]),np.array([by0,by0,by1,by1]),0.)
                objects += self.boards.query(float(np.min(blo)),float(np.min(bla)),float(np.max(blo)),float(np.max(bla)))
            except (CancelledError, MemoryError):
                raise
            except Exception as error:
                import revisit
                revisit.fault(here=True)
                now=time.monotonic()
                if now-self.warned>=60.:
                    self.warned=now
                    log.warning('Welcome/recreation source unavailable; other signs continue: %s',error)
        if self.repeaters is not None:
            try:
                objects += self.repeaters.query(float(np.min(lon)), float(np.min(lat)),
                                                float(np.max(lon)), float(np.max(lat)), objects)
            except (CancelledError, MemoryError):
                raise
            except Exception as error:
                import revisit
                revisit.fault(here=True)
                now = time.monotonic()
                if now - self.warned >= 60.:
                    self.warned = now
                    log.warning('OSM route repeaters unavailable; indexed signs remain: %s', error)
        objects += travelboards.park_exit_boards(objects)
        return objects


def tile_objects(source, frame, tx, ty, french=False):
    """Guide-sign and mile-reference sources that may place a sign in this tile (an exit's signs stand up to
    exitsigns.APPROACH_M before its junction)."""
    x0, y0, x1, y1 = roads.tile_bbox(tx, ty)
    box = _guide_search_box((x0, y0, x1, y1))
    # Travel boards already own a placement cell, so they use the smaller
    # search instead of scanning forest data across the full exit margin.
    b = signlayout.MARGIN
    live = source.objects(frame, box, board_box=(x0-b, y0-b, x1+b, y1+b))
    if french:
        import frhighway_refs

        live = frhighway_refs.supplement(live, frame, box)
        bounds = _query_bounds(frame, box)
        overlay = getattr(source, 'french_overlay', None)
        if overlay is not None:
            import countrybounds

            try:
                local = overlay.query(*bounds, kinds=('exit', 'through'))
                if local:
                    live = _merge_french(live, local, countrybounds.bundled())
            except (CancelledError, MemoryError):
                raise
            except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
                log.debug('Bundled French sign index unavailable: %s', error)
        return _destination_fallbacks(live, bounds)
    return live


def _interchange_search_box(box):
    from frinterchange import QUERY_MARGIN_M

    x0, y0, x1, y1 = box
    m = QUERY_MARGIN_M
    return x0 - m, y0 - m, x1 + m, y1 + m


def _interchange_objects(source, frame, box, nearby):
    """Expand the directed-junction lookup without planning ordinary exit guides over that whole area."""
    import countrybounds
    import frhighway_refs
    import frsubstitution

    area = _interchange_search_box(box)
    bounds = _query_bounds(frame, area)
    index = getattr(source, 'french_overlay', None) or getattr(source, 'tags', None)
    extra = index.query(*bounds, kinds=('exit', 'through')) if index is not None else []
    objects = _merge_french(nearby, extra, countrybounds.bundled())
    primary = frhighway_refs.supplement(objects, frame, area)
    return frsubstitution.enrich(frhighway_refs.enrich(_destination_fallbacks(primary, bounds)))


def guide_layout(frame, objects, context, box, elev, chunks=(), left_hand=False, mph=True, french=False,
                 neighbour_margin=0., *, include_neighbours=False):
    """Plan neighbouring panels together, then give each final assembly one owner."""
    if french:
        import frhighwaysigns
        import frmotorway_layout
        import frsigndecks
        prepared = []
        for obj in objects:
            obj = frhighwaysigns.with_tourist_destinations(frmotorway_layout.full_exit_destinations(obj))
            extra = obj.get('exit', {})
            if extra.get('fr_through_label') and not extra.get('fr_reference'):
                obj = dict(obj, exit=dict(extra, through_label=extra['fr_through_label']))
            prepared.append(obj)
        objects = prepared
        through_labels = frmotorway_layout.index_through_labels(objects)
    else:
        objects = [obj for obj in objects if not obj.get('exit', {}).get('fr_only')]
    pad = signlayout.MARGIN + neighbour_margin
    area = (box[0]-pad, box[1]-pad, box[2]+pad, box[3]+pad)
    if french:
        import frservices
        overrides = frservices.space_guide_stations(frame, objects, area)
        if overrides:
            objects = [dict(obj, exit=dict(obj['exit'], fr_guide_stations=overrides[obj['id']]))
                       if obj['id'] in overrides else obj for obj in objects]
    exits, overheads, contexts, by_id, forks = [], [], {}, {}, {}
    for group in signlayout.groups(frame, objects):
        if french and len(group) > 1:
            fork = min(obj['id'] for obj in group)
            forks.update((obj['id'], fork) for obj in group)
        roadside, paired = [], []
        for obj in group:
            by_id[obj['id']] = obj
            pavements, mains = exitsigns.source_pavements(frame, obj, context, left_hand)
            if french:
                pavements = frsigndecks.pavements(pavements, chunks)
            contexts[obj['id']] = pavements
            kwargs = {}
            if french:
                extra = obj['exit']
                advance = extra.get('fr_advance_only_m')
                metres = extra.get('fr_guide_stations', (1000., 500.)) if advance is None else (advance,)
                stations = tuple((m, f'{m:g} m') for m in metres)
                kwargs = dict(profile=frmotorway_layout.roadside_size,
                              advance_stations=stations, roadside_side=1, ground_clearance=.45,
                              advance_only=advance is not None, french_shoulder=True, gore_panel=False)
                if exitsigns.is_expressway(extra.get('main_tags', {})):
                    kwargs['main_classes'] = (*exitsigns.MAIN_CLASSES, *exitsigns.EXPRESSWAY_CLASSES)
            placed = exitsigns.place(frame, [obj], (), area, elev, chunks, left_hand, mph,
                                      pavements=pavements, ramp_mains=mains, **kwargs)
            roadside.extend(placed)
            distance = '1/2 MILE' if mph else '500 m'
            replaces = any(s['kind'] == 'advance' and s['distance'] == distance for s in placed)
            if not french:
                paired.extend(throughsigns.place(frame, [obj], pavements, area, elev, chunks, mph,
                                                 allow_outside=replaces))
        replaced = set()
        if french:
            overheads.extend(frmotorway_layout.add_overheads(
                frame, roadside, {o['id']: o for o in group}, contexts, area, elev, chunks, replaced,
                through_labels=through_labels))
        stations = [] if french else sorted({(s['kind'], s['distance']) for s in roadside if s['kind'] != 'ramp' and s['style'] == 'exit'})
        for kind, distance in stations:
            panels = [s for s in roadside if s['kind'] == kind and s['distance'] == distance
                      and s['style'] == 'exit' and (s['id'], kind, distance) not in replaced]
            if len(panels) < 2:
                continue
            first = min(panels, key=lambda s: (s['side'], signlayout.label_key(s['label']), s['id']))
            assembly = throughsigns.branches(frame, by_id, panels, contexts[first['id']], area, elev, chunks)
            if assembly is not None:
                overheads.append(assembly)
                replaced.update((s['id'], kind, distance) for s in panels)
        for assembly in paired:
            key = assembly['id'], 'advance', assembly['distance']
            if key not in replaced:
                overheads.append(assembly)
                replaced.add(key)
        exits.extend(s for s in roadside if (s['id'], s['kind'], s['distance']) not in replaced)
    recovered_through = []
    for obj in sorted({o['id']: o for o in objects if o.get('through')}.values(), key=lambda o: o['id']):
        extra = obj['through']
        inferred = french and extra.get('fr_inferred_destination')
        if inferred:
            x, y = exitsigns._xy(frame, [extra['point']])[0]
            if not (area[0]-45. <= x <= area[2]+45. and area[1]-45. <= y <= area[3]+45.):
                continue
        pavements = throughsigns.source_pavements(frame, obj, context, left_hand)
        if french:
            pavements = frsigndecks.pavements(pavements, chunks)
        contexts[obj['id']], by_id[obj['id']] = pavements, obj
        if french:
            if extra['label'].get('fr_median') is True:
                continue
            sides, raised = frmotorway_layout.place_through(frame, obj, pavements, area, elev, chunks)
            if inferred:
                recovered_through.extend(sides + raised)
            else:
                exits.extend(sides)
                overheads.extend(raised)
        else:
            overheads.extend(throughsigns.place(frame, [obj], pavements, area, elev, chunks, mph))
    exits, overheads = signlayout.arrange(frame, exits, overheads, contexts, by_id, elev, chunks, forks=forks)
    if french:
        import frgantries
        import frhighway_refs
        exits, overheads = frhighway_refs.share_gantries(frame, exits, overheads, by_id, contexts, area, elev, chunks)
        overheads = frgantries.share_opposite(frame, overheads, by_id, contexts, elev, chunks)
        exits = frmotorway_layout.advance_cantilevers(frame, exits, overheads, by_id, contexts, elev, chunks, area=area)
        exits, overheads = frhighway_refs.place_reviewed_advances(frame, exits, overheads, by_id, contexts,
                                                                  area, elev, chunks)
        for sign in recovered_through:
            if frmotorway_layout._support_clear(sign, exits + overheads):
                (overheads if 'panels' in sign else exits).append(sign)
    if neighbour_margin or include_neighbours:
        return exits, overheads
    return ([s for s in exits if signlayout.owns(box, s)], [s for s in overheads if signlayout.owns(box, s)])


def _toll_mesh(md, frame, box, elev, context, chunks, left_hand, origin, nearby_guides):
    """Batch French toll approach boards in the optional highway-sign tile."""
    import frtolls
    import frtollsites

    _, advances = frtollsites.tile_layout(md, frame, box, elev, context, chunks, left_hand,
                                         guide_gantries=nearby_guides, include_sites=False)
    if not advances:
        return None
    mesh = signmesh.Mesh(origin)
    for sign in advances:
        frtolls.draw_advance(mesh, sign.centre, sign.travel, sign.lanes, width=sign.width,
                             name=sign.name, supports=sign.supports, roadside=sign.roadside,
                             distance_m=sign.distance_m, profile=sign.profile)
    if not mesh.t:
        return None
    return np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), mesh.materials, np.asarray(mesh.tm)


def _optional_french(name, build, default, *args, **kwargs):
    try:
        return build(*args, **kwargs)
    except (CancelledError, MemoryError):
        raise
    except Exception as error:
        import revisit
        revisit.fault(here=True)
        log.warning('French %s unavailable; other signs continue: %s', name, error)
        return default


def build_tile(md, frame, tx, ty, elev, chunks=(), left_hand=False, mph=True, urban=None, widths=None, french=False,
               out_dir=None, vfs_dir=None, faces=None, *, road_features=None):
    """Return (exit mesh, mile-marker mesh); optional scenery cannot stop road generation."""
    source = getattr(md, 'highway_signs', None)
    if source is None:
        return None, None
    try:
        box = roads.tile_bbox(tx, ty)
        objects = tile_objects(source, frame, tx, ty, french=french)
        objects = list({obj['id']: obj for obj in objects}.values())
        if not objects and not french:
            return None, None
        context = source.context(urban, widths)
        origin = (box[0], box[1], 0.)
        if french:
            import euguardrails
            import frdistanceboards
            import frdecisions
            import frentrygantries
            import frhighway_refs
            import frhighwaysigns
            import frinterchange
            import frinterchangewarnings
            import frmediansigns
            import frmotorwayentry
            import frmotorwayexit
            import frnextservice
            import frregulatory
            import frroaddecor
            import frroadmesh
            import frscenery
            import frservices
            import frsignlamps
            import frsignshoulder
            import frsubstitution
            import frtollsites
            import frtunnelgantries
            import frvms

            objects = frhighway_refs.enrich(objects)
            if getattr(source, 'french_mainlines', None) is not None:
                objects = source.french_mainlines.enrich(objects)
            objects = _optional_french('substitute routes', frsubstitution.enrich, objects, objects)
            objects = _optional_french('service-area data', frservices.enrich, objects,
                                       objects, frame, _guide_search_box(box))
            objects = [frhighwaysigns.with_tourist_destinations(obj) for obj in objects]
            decor_rows = _optional_french('traffic equipment data', frroaddecor.records, [], frame, box)
            tunnel_rows = []
            if road_features is not None:
                tunnel_rows = _optional_french('tunnel gantry approaches', frtunnelgantries.rows, [],
                                               frame, context, road_features, box, left_hand, chunks=chunks)
            inferred_displays = _optional_french('variable message board approaches', frvms.rows, tunnel_rows,
                                                 frame, context, box, left_hand, tunnel_rows=tunnel_rows,
                                                 objects=objects, road_features=road_features, chunks=chunks)
            decor_rows = [*decor_rows, *inferred_displays]
            decor_margin = frroaddecor.HALO_M if decor_rows else 0.
            planned = None

            def guides(margin=0.):
                nonlocal planned
                if planned is None:
                    reach = max(margin, decor_margin)
                    roadside, overheads = guide_layout(frame, objects, context, box, elev, chunks, left_hand, mph,
                                                       french=True, neighbour_margin=reach, include_neighbours=True)
                    x0, y0, x1, y1 = box
                    area = (x0-reach, y0-reach, x1+reach, y1+reach)
                    entries = _optional_french('motorway entry gantries', frentrygantries.placements, [],
                                               frame, context, area, elev, chunks, left_hand, roadside + overheads,
                                               owner_box=box)
                    planned = roadside, overheads + entries
                return planned

            def nearby_guides():
                margin = max(frtollsites.ADVANCE_GUIDE_HALO_M, frservices.STATION_MARGIN_M - signlayout.MARGIN)
                roadside, gantries = guides(margin)
                return [s for s in roadside + gantries
                        if euguardrails.country_at(frame, s['centre']) == 'FR']

            services = _optional_french('service boards', frservices.placements, [],
                                        frame, objects, context, box, elev, chunks, left_hand, nearby_guides)
            tolls = _optional_french('toll approach boards', _toll_mesh, None,
                                     md, frame, box, elev, context, chunks, left_hand, origin, nearby_guides)
            bearings, frames = guides()
            exits, overheads = ([s for s in batch if signlayout.owns(box, s)
                                 and euguardrails.country_at(frame, s['centre']) == 'FR'] for batch in (bearings, frames))
            occupied = bearings + frames
            distances = _optional_french('kilometre boards', frdistanceboards.place, [],
                                         frame, objects, context, box, elev, chunks, left_hand, occupied + services)
            exits.extend(distances)
            occupied += services + distances
            extra = _optional_french('interchange sources', _interchange_objects, objects, source, frame, box, objects)
            noise = frsignshoulder.NoiseSight(frame, elev, md, chunks) if hasattr(md, 'cell') else None
            diagrams = _optional_french('interchange boards', frinterchange.placements, [],
                                        frame, extra, context, box, elev, chunks, left_hand, occupied, noise=noise)
            occupied += diagrams
            decisions = _optional_french('motorway decisions', frdecisions.placements, [],
                                         frame, context, box, elev, chunks, left_hand, occupied, noise=noise)
            diagrams = diagrams + [s for s in decisions if 'interchange' in s]
            overheads.extend(s for s in decisions if 'panels' in s)
            frames = frames + [s for s in decisions if 'panels' in s]
            occupied += decisions
            regulatory = _optional_french('exit and bridge signs', frregulatory.placements, [],
                                          frame, context, road_features, box, elev, chunks, left_hand, occupied)
            occupied += regulatory
            warnings = _optional_french('interchange warning signs', frinterchangewarnings.placements, [],
                                        md, frame, context, road_features, box, elev, chunks, left_hand,
                                        occupied, regulatory)
            occupied += warnings
            median_signs = _optional_french('median direction signs', frmediansigns.placements, [],
                                           frame, objects, context, box, elev, chunks, left_hand, occupied)
            occupied += median_signs
            scenery = _optional_french('roadside scenery', frscenery.placements, [],
                                       frame, context, box, elev, chunks, left_hand, occupied, md)
            occupied += scenery
            next_service = _optional_french('next-service boards', frnextservice.placements, [],
                                            frame, context, box, elev, chunks, left_hand, occupied)
            occupied += next_service
            motorway_entry = _optional_french('motorway entry boards', frmotorwayentry.placements, [],
                                              frame, context, road_features, box, elev, chunks, left_hand, occupied)
            occupied += motorway_entry
            motorway_exit = _optional_french('motorway end boards', frmotorwayexit.placements, [],
                                             frame, context, road_features, box, elev, chunks, left_hand, occupied)
            parts = [frroadmesh.build_highways(exits, overheads, origin), tolls]
            for label, module, placement in (
                ('service board', frservices, services),
                ('interchange board', frinterchange, diagrams),
                ('regulatory', frregulatory, regulatory),
                ('interchange warning', frinterchangewarnings, warnings),
                ('median guide', frmediansigns, median_signs),
                ('roadside scenery', frscenery, scenery),
                ('next-service', frnextservice, next_service),
                ('motorway entry', frmotorwayentry, motorway_entry),
                ('motorway end', frmotorwayexit, motorway_exit),
            ):
                if placement:
                    parts.append(_optional_french(label + ' geometry', module.mesh, None, placement, origin))
            lights = (_optional_french('traffic equipment lamp clearance', frsignlamps.nearby, None,
                                       md, frame, box, elev, chunks, road_features, context, left_hand,
                                       frroaddecor.HALO_M + frroaddecor.DISPLAY_SEARCH_M + 10.)
                      if decor_rows and hasattr(md, 'cell') else None)
            parts.append(_optional_french('traffic equipment', frroaddecor.build, None,
                                          frame, context, box, elev, chunks, left_hand, frames, origin, decor_rows,
                                          lights=lights))
            return plazas.merge_many(parts), None
        exits, overheads = guide_layout(frame, objects, context, box, elev, chunks, left_hand, mph, french=french)
        miles = []
        for obj in milemarkers.unique_objects(objects):
            pavements = milemarkers.source_pavements(frame, obj, context, left_hand)
            miles.extend(milemarkers.place(frame, [obj], pavements, box, elev, chunks))
        shields = []
        for obj in objects:
            if obj.get('roadside', {}).get('type') != 'shield':
                continue
            pavements = routemarkers.source_pavements(frame, obj, context, left_hand)
            placed = routemarkers.place(frame, obj, pavements, box, elev, chunks, left_hand)
            if placed is not None:
                shields.append(placed)
        boards=None
        try:
            boards=travelboards.build_tile(md,frame,objects,context,box,elev,chunks,out_dir,vfs_dir,
                                          faces if faces is not None else {},exits+overheads+shields)
        except (CancelledError, MemoryError):
            raise
        except Exception as error:
            import revisit
            revisit.fault(here=True)
            log.warning('Welcome/recreation boards unavailable; other signs continue: %s',error)
        return (plazas.merge(plazas.merge(throughsigns.build(exits, overheads, origin), routemarkers.build(shields, origin)),boards),
                milemarkers.build(miles, origin))
    except (CancelledError, MemoryError):
        raise
    except Exception as error:
        import revisit
        revisit.fault(here=True)
        # Keep provider outages, incomplete optional data or missing glyphs from blanking roads.
        now = time.monotonic()
        if now - source.warned >= 60.:
            source.warned = now
            log.warning('Highway signs unavailable; roads continue: %s: %s', type(error).__name__, error)
        return None, None
