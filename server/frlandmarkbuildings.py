"""Footprint-fitted churches, castles and country houses for French scenery."""
from dataclasses import dataclass, replace
import math

import numpy as np

import dmath
import dnp
from frchurchfacades import Detail, wall


@dataclass(frozen=True)
class Design:
    family: str
    roof: str
    towers: tuple[str, ...]
    eave: float
    ridge: float
    masonry: str
    tint: tuple[float, ...]
    clay: bool = False
    pointed: bool = True


DESIGNS = {
    'gothic': Design('cathedral', 'gable', ('square', 'square'), .39, .57, 'stone', (.88, .84, .75)),
    'asymmetric': Design('cathedral', 'gable', ('spire', 'short'), .35, .51, 'stone', (.92, .86, .75)),
    'gothic_needle': Design('cathedral', 'gable', ('gothic_needle', 'short'), .34, .50, 'stone', (.89, .85, .77)),
    'gothic_flanked': Design('cathedral', 'gable', ('gothic_flanked',), .35, .51, 'stone', (.94, .89, .79)),
    'gothic_twin_spire': Design('cathedral', 'gable', ('gothic_twin_spire', 'gothic_twin_spire'),
                               .33, .49, 'stone', (.91, .85, .76)),
    'bayonne_sainte_marie': Design('cathedral', 'gable', ('gothic_twin_spire', 'gothic_twin_spire'),
                                 .35, .45, 'stone', (.92, .88, .80), True),
    'gothic_crossing': Design('cathedral', 'gable', ('gothic_crossing', 'belfry_cap', 'belfry_cap'),
                              .34, .51, 'stone', (.90, .85, .76)),
    'dijon_saint_benigne': Design('cathedral', 'gable', ('gothic_crossing', 'belfry_cap', 'belfry_cap'),
                                 .26, .40, 'stone', (.90, .85, .76), True),
    'dijon_notre_dame': Design('cathedral', 'gable', ('gothic_crossing', 'belfry_cap'),
                              .35, .51, 'stone', (.94, .89, .79)),
    'romanesque': Design('cathedral', 'gable', ('bell', 'bell'), .61, .78, 'rubble', (.81, .77, .69), pointed=False),
    'classical_cathedral': Design('cathedral', 'gable', ('bell',), .64, .81, 'stone', (.92, .86, .76), pointed=False),
    'southern': Design('cathedral', 'gable', ('bell',), .55, .70, 'brick', (.90, .76, .65), True),
    'parish_spire': Design('church', 'gable', ('spire',), .43, .64, 'stone', (.90, .85, .77)),
    'parish_belfry': Design('church', 'gable', ('bell',), .54, .72, 'rubble', (.83, .79, .71)),
    'parish_southern': Design('church', 'gable', ('bell',), .55, .70, 'brick', (.90, .76, .65), True),
    'parish_romanesque': Design('church', 'gable', ('bell',), .61, .78, 'rubble', (.81, .77, .69), pointed=False),
    'parish_classical': Design('church', 'gable', ('bell',), .64, .81, 'stone', (.92, .86, .76), pointed=False),
    'round_keep': Design('fort', 'terrace', ('round', 'round'), .67, .72, 'rubble', (.76, .73, .64)),
    'square_keep': Design('fort', 'terrace', ('square_keep', 'short_keep'), .63, .71, 'rubble', (.68, .66, .57)),
    'loire': Design('estate', 'hip', ('pavilion', 'pavilion'), .49, .83, 'stone', (.99, .93, .81)),
    'classical': Design('estate', 'hip', (), .68, 1., 'stone', (.91, .87, .76)),
    'southern_manor': Design('estate', 'hip', (), .78, 1., 'plaster', (.94, .84, .68), True),
}

SPIRED_CATHEDRALS = {'asymmetric', 'gothic_needle', 'gothic_flanked', 'gothic_twin_spire', 'gothic_crossing',
                    'bayonne_sainte_marie', 'parish_spire'}
# Site-specific materials and detailing. Dimensions come from the survey bundle.
SITE_DESIGNS = {'w72680580': 'bayonne_sainte_marie', 'w41495874': 'dijon_saint_benigne'}
DIJON_NOTRE_DAME = 'w41514630'
CATHEDRAL_NAMES = ('cathédrale ', 'cathedrale ', 'cathedral ', 'co-cathédrale ', 'co-cathedral ',
                   'basilique cathédrale ', 'basilique-cathédrale ', 'basilique cathedrale ', 'basilique-cathedrale ')
CHURCH_NAMES = ('église ', 'eglise ', 'collégiale ', 'collegiale ', 'abbatiale ', 'basilique ', 'basilica ')
CASTLE_NAMES = ('château ', 'chateau ', 'castle ', 'forteresse ', 'fortress ')
MANOR_NAMES = ('manoir ', 'manor ')
NAME_CLASSES = {'', 'yes', 'religious', 'public', 'civic', 'church', 'house', 'residential', 'detached',
                'place_of_worship', 'historic'}
SOUTH = {'toulouse', 'southwest', 'basque', 'mediterranean', 'southern_alps', 'corsica'}
CHURCHES = {'church', 'chapel', 'cathedral', 'basilica', 'collegiate_church'}
FORTIFICATIONS = {'castle', 'fort', 'fortress', 'chateau', 'keep', 'citadel'}
RUIN_LABELS = {'ruin', 'ruins'}
NAMED_RUIN_CLASSES = NAME_CLASSES | RUIN_LABELS | FORTIFICATIONS
CASTLE_TYPES = FORTIFICATIONS | {'defensive'}
RUIN_NAMES = ('ruines du château', 'ruines du chateau', 'ruines de la forteresse',
              'vestiges du château', 'vestiges du chateau', 'vestiges de la forteresse', 'castle ruins')
RETIRED_BUILDINGS = {'demolished', 'razed', 'proposed', 'construction', 'destroyed'}
INTACT_VALUES = {'no', 'false', '0'}


def _text(value):
    return str(value or '').strip().lower().replace('’', "'")


def cathedral_candidate(attrs):
    cls = _text(attrs.get('class'))
    if (cls == 'cathedral' or _text(attrs.get('building')) == 'cathedral'
            or attrs.get('_fr_cathedral') is not None
            or ((cls in NAME_CLASSES or cls == 'basilica') and _text(attrs.get('name')).startswith(CATHEDRAL_NAMES))):
        return True
    if attrs.get('_src_way') or attrs.get('wikidata'):
        from frcathedraldata import match

        return match(attrs) is not None
    return False


def castle_catalogue_candidate(attrs):
    return ((_text(attrs.get('name')).startswith(CASTLE_NAMES) or attrs.get('ref:mhs'))
            and _text(attrs.get('class')) in NAMED_RUIN_CLASSES
            and _text(attrs.get('roof_shape')) in ('', 'flat')
            and _text(attrs.get('ruins')) not in INTACT_VALUES
            and all(_text(attrs.get(key)) not in RETIRED_BUILDINGS for key in ('historic', 'building'))
            and not attrs.get('has_parts'))


def is_castle_ruin(attrs):
    """Require evidence of both surviving ruins and fortifications on this footprint."""
    if not (attrs.get('name') or attrs.get('historic') or attrs.get('building') or attrs.get('ruins')
            or attrs.get('ruins:building') or attrs.get('_fr_castle_ruin') or attrs.get('class') in RUIN_LABELS):
        return False
    cls, tagged, historic = (_text(attrs.get(key)) for key in ('class', 'building', 'historic'))
    ruins = _text(attrs.get('ruins'))
    name = _text(attrs.get('name'))
    if (cls in RETIRED_BUILDINGS or tagged in RETIRED_BUILDINGS or historic in RETIRED_BUILDINGS
            or any(word in name for word in ("château d'eau", "chateau d'eau", 'water tower'))):
        return False
    if ruins in INTACT_VALUES:
        return False
    if (attrs.get('_fr_castle_ruin') or ruins in FORTIFICATIONS
            or _text(attrs.get('ruins:building')) in FORTIFICATIONS):
        return True
    ruined = cls in RUIN_LABELS or tagged in RUIN_LABELS or historic in RUIN_LABELS or ruins in ('yes', 'true', '1')
    fortification = (cls in FORTIFICATIONS or tagged in FORTIFICATIONS or historic in FORTIFICATIONS
                     or _text(attrs.get('castle_type')) in CASTLE_TYPES)
    named_castle = name.startswith(CASTLE_NAMES) and (cls in RUIN_LABELS or tagged in RUIN_LABELS)
    named_ruins = cls in NAMED_RUIN_CLASSES and (name.startswith(RUIN_NAMES) or (
        name.startswith(CASTLE_NAMES) and name.endswith((' (ruines)', ' (vestiges)', ' (ruins)'))))
    return (ruined and (fortification or named_castle)) or named_ruins


def kind(attrs):
    """Classify mapped places without mistaking a business or a water tower for one."""
    cls = _text(attrs.get('class'))
    tagged = _text(attrs.get('building'))
    historic = _text(attrs.get('historic'))
    name = _text(attrs.get('name'))
    castle_type = _text(attrs.get('castle_type'))
    if (attrs.get('_fr_castle_ruin') or historic or tagged or cls in RUIN_LABELS or attrs.get('ruins')
            or attrs.get('ruins:building') or name.startswith((*CASTLE_NAMES, *RUIN_NAMES))) and is_castle_ruin(attrs):
        return 'castle_ruin'
    if (historic in ('ruins', 'archaeological_site') or cls in RUIN_LABELS or tagged in RUIN_LABELS
            or _text(attrs.get('ruins')) in ('yes', 'true', '1')
            or any(w in name for w in ('ruines', 'ruins', "château d'eau", "chateau d'eau", 'water tower'))):
        return None
    if cathedral_candidate(attrs):
        return 'cathedral'
    if cls in CHURCHES or tagged in CHURCHES or (cls in NAME_CLASSES and name.startswith(CHURCH_NAMES)):
        return 'church'
    if cls in ('manor', 'manor_house', 'chateau') or tagged in ('manor', 'manor_house', 'chateau'):
        return 'estate'
    if cls in ('castle', 'fort', 'fortress') or tagged in ('castle', 'fort', 'fortress') or historic in ('castle', 'fort'):
        if (castle_type in ('fortress', 'defensive', 'keep', 'citadel') or cls in ('fort', 'fortress')
                or tagged in ('fort', 'fortress') or historic == 'fort'):
            return 'fort'
        return 'fort' if not castle_type and not name.startswith(CASTLE_NAMES) else 'estate'
    if cls in NAME_CLASSES and name.startswith((*CASTLE_NAMES, *MANOR_NAMES)):
        return 'estate'
    return None


def large_church(half, length, area):
    return area >= 600. and length >= 11. and half >= 4.6


def apply_documented_spire(parts, survey, frame):
    """Correct a uniquely identified mapped crossing spire while retaining its base and footprint."""
    if (survey.height_source != 'documented' or survey.height_m is None
            or survey.layout != 'crossing_spire' or not survey.towers):
        return parts
    ranked = sorted(((sum(part[1]), i) for i, part in enumerate(parts) if part[1] is not None), reverse=True)
    if not ranked:
        return parts
    mapped_top, index = ranked[0]
    lift = survey.height_m - mapped_top
    if not 1. <= lift <= min(28., survey.height_m * .22) or len(ranked) > 1 and mapped_top - ranked[1][0] < 8.:
        return parts
    ring, (height, base), attrs = parts[index]
    rise = attrs.get('roof_height')
    if (attrs.get('roof_shape') != 'pyramidal' or not base >= 12.
            or rise is None or not np.isfinite(rise) or rise < 8.):
        return parts
    from polygon import contains_points

    for tower in survey.towers:
        if tower.peak_m is None or not mapped_top - 8. <= tower.peak_m <= survey.height_m + 4.:
            continue
        point = frame.geodetic_to_enu(tower.lat, tower.lon, 0.)[:2]
        if contains_points(ring, np.array([point]))[0]:
            corrected = list(parts)
            height += lift
            # The building renderer leaves at least 2.5 m of wall below a pitched roof.
            corrected[index] = ring, (height, base), dict(attrs, roof_height=min(rise + lift, height - 2.5))
            return corrected
    return parts


def _survey_variant(spec, survey, sites, era):
    site = SITE_DESIGNS.get(survey.id)
    if site == 'bayonne_sainte_marie' or site is not None and _crossing_fits(spec):
        return site
    if survey.layout == 'crossing_spire' and _crossing_fits(spec):
        return 'gothic_crossing'
    if survey.layout == 'single_spire' and era == 'gothic':
        return 'gothic_needle'
    if survey.layout == 'square_towers':
        return 'romanesque' if era == 'romanesque' else 'gothic'
    if survey.layout == 'twin_spire' and _twin_sites_fit(spec, sites):
        return 'gothic_twin_spire'
    if era == 'gothic' and _paired_survey(spec, sites, survey) and _twin_sites_fit(spec, sites):
        return 'gothic'
    return None


def profile(spec, attrs, region, category, half, length, area):
    """Choose a stable silhouette and a height envelope for a validated exterior."""
    import buildings as b
    from frchurchprofiles import era_from

    measured = attrs.get('height')
    measured = float(measured) if measured is not None and np.isfinite(measured) and measured > 0 else None
    parish = category == 'church'
    survey = attrs.get('_fr_cathedral') if category == 'cathedral' else None
    source = attrs.get('height_src')
    if (survey and survey.body_only and measured is not None
            and measured + 5. < max(survey.roof_m or 0., survey.measured_peak)):
        measured = None
    if parish and (spec.cls == 'chapel' or _text(attrs.get('building')) == 'chapel'
                   or not large_church(half, length, area)):
        return None
    if category in ('church', 'cathedral'):
        if category == 'cathedral' and (area < 240. or length < 8. or half < 3.5):
            return None
        era = getattr(spec, 'fr_church_era', None) or era_from(attrs)
        if parish and attrs.get('_src_way') == DIJON_NOTRE_DAME and _crossing_fits(spec):
            # BD TOPO's eave of Dijon Notre-Dame's nave and its documented crossing lantern.
            eave = measured if source == 'ign_bdtopo_eave' and measured is not None else 18.5
            tip = measured if source not in ('ign_bdtopo', 'ign_bdtopo_eave') and source not in b.ML_HEIGHT_SOURCES else None
            return 'dijon_notre_dame', eave, tip if tip is not None and tip > eave else eave/.41
        sites = attrs.get('_fr_cathedral_towers')
        variant = _survey_variant(spec, survey, sites, era) if survey else None
        if sites and variant in ('bayonne_sainte_marie', 'gothic_twin_spire', 'romanesque', 'gothic'):
            spec.fr_landmark_towers = sites[:2]
        if variant is None:
            if parish:
                if era == 'romanesque':
                    variant = 'parish_romanesque'
                elif era in ('renaissance', 'baroque', 'neoclassical'):
                    variant = 'parish_classical'
                elif region in SOUTH and era != 'gothic':
                    variant = 'parish_southern'
                else:
                    variant = 'parish_spire' if era == 'gothic' or b._hash01(spec.seed, 'parish tower') < .62 else 'parish_belfry'
            elif era == 'gothic' and (measured is None or measured >= 18. or source in ('ign_bdtopo', 'ign_bdtopo_eave')
                                     or source in b.ML_HEIGHT_SOURCES):
                variation = b._hash01(spec.seed, 'Gothic cathedral spires')
                variant = 'gothic_needle'
                if variation < .60 and half >= 5.5:
                    variant = 'gothic_flanked'
                if variation < .36 and half >= 6.3 and _twin_sites_fit(spec):
                    variant = 'gothic_twin_spire'
                if half >= 5.5 and b._hash01(spec.seed, 'Gothic crossing spire') < .24 and _crossing_fits(spec):
                    variant = 'gothic_crossing'
            elif era == 'romanesque':
                variant = 'romanesque'
            elif era in ('renaissance', 'baroque', 'neoclassical'):
                variant = 'classical_cathedral'
            elif region in SOUTH and b._hash01(spec.seed, 'cathedral-region') < .68:
                variant = 'southern'
            else:
                variant = 'asymmetric' if b._hash01(spec.seed, 'cathedral-towers') < .48 else 'gothic'
    else:
        if not (140. if category == 'estate' else 105.) <= area <= 40_000. or length < 5.0 or half < 3.7:
            return None
        if category == 'fort':
            variant = 'round_keep' if b._hash01(spec.seed, 'castle-towers') < .54 else 'square_keep'
        elif region in SOUTH:
            variant = 'southern_manor'
        else:
            variant = 'loire' if b._hash01(spec.seed, 'estate-roof') < .61 else 'classical'
    design = DESIGNS[variant]
    expected = {
        'church': np.clip(half*1.4 + length*.43 + 6., 15., 49.),
        'cathedral': np.clip(half*1.9 + length*.61 + 7., 19., 88.),
        'fort': np.clip(half*1.1 + 4., 8., 29.),
        'estate': np.clip(half*.96 + 5., 8., 28.),
    }[category]
    if category == 'cathedral' and era == 'gothic':
        expected = max(expected, min(88., half*2.1 + length*.9 + 9.))
    if survey:
        # A narrow spire can rise well above even a supported LiDAR maximum.
        # Use the raster only as a lower bound when an exact height is absent.
        expected = max(expected, survey.measured_peak)
        body_height = source in ('ign_bdtopo_eave', 'ign_bdtopo')
        projected = measured is None or source in b.ML_HEIGHT_SOURCES or body_height
        if survey.height_m is not None and (survey.height_source == 'documented' or projected):
            if body_height and survey.eave_m is None and measured is not None:
                rise = attrs.get('roof_rise') if source == 'ign_bdtopo' else None
                rise = float(rise) if rise is not None and np.isfinite(rise) and rise > 0. else 0.
                eave = max(2.5, measured - rise)
            else:
                eave = survey.eave_m
            total = survey.height_m
            eave = eave if eave is not None and eave <= total - 2.5 else total * design.eave
            return variant, eave, total
    if parish:
        # A LiDAR/BD TOPO roof report describes the nave. A mapped total height
        # or tower tip is a separate datum above the church's ground.
        measured_nave = source in ('ign_bdtopo', 'ign_bdtopo_eave')
        reliable_total = measured is not None and not measured_nave and source not in b.ML_HEIGHT_SOURCES
        explicit_tip = None
        for key in ('steeple:height', 'tower:height'):
            try:
                value = float(str(attrs.get(key)).strip().removesuffix('m').strip())
            except ValueError:
                continue
            if math.isfinite(value) and value > 0.:
                explicit_tip = (value, attrs.get(key + ':reference'))
                break
        if not reliable_total or explicit_tip is not None or spec.fr_no_tower:
            rise = spec.roof_h or attrs.get('roof_rise')
            if rise is None or not np.isfinite(rise) or rise <= 0.:
                rise = min(6., float(expected) * (design.ridge - design.eave))
            if measured_nave and measured is not None:
                eave = max(2.5, measured - rise) if source == 'ign_bdtopo' else measured
            else:
                eave = max(spec.height, float(expected) / 2. - rise) if not reliable_total else spec.height
            ridge = eave + rise
            total = measured if reliable_total and measured >= ridge else 2. * ridge
            if explicit_tip is not None:
                tip, reference = explicit_tip
                if reference in ('roof', 'ridge'):
                    tip += ridge
                if tip > ridge:
                    total = tip
            spec.fr_nave_rise = rise
            return variant, eave, ridge if spec.fr_no_tower else total
    if measured is None:
        levels = attrs.get('num_floors')
        leveled = levels is not None and np.isfinite(levels) and levels >= 1.
        total = max(float(expected), spec.height / design.eave if leveled else 0.)
        eave = total * design.eave
    elif source in b.ML_HEIGHT_SOURCES:
        total = max(float(expected), measured)
        eave = total * design.eave
    elif source == 'ign_bdtopo_eave' or (source == 'ign_bdtopo' and category == 'cathedral'):
        rise = attrs.get('roof_rise')
        rise = float(rise) if source == 'ign_bdtopo' and rise is not None and np.isfinite(rise) and rise > 0. else 0.
        eave = max(2.5, measured - rise)
        # A surveyed eave stays in place. With no surveyed tip, avoid extrapolating
        # from the smaller eave fraction used for an estimated nave. For cathedrals,
        # the survey may describe a lower aisle or the roof, below the towers.
        fraction = .41 if variant in SPIRED_CATHEDRALS else design.eave
        total = max(measured + 2.5, eave/fraction, expected if category == 'cathedral' else 0.)
    else:
        if measured < (10. if category in ('church', 'cathedral') else 4.):
            return None
        total = measured
        eave = total * design.eave
    if survey and survey.eave_m is not None and survey.eave_m <= total - 2.5:
        eave = survey.eave_m
    return variant, eave, total


def _hipped(mesh, ring, faces, centre, axis, across, length, half, eave, rise, roof):
    """Clip the mapped polygon against four roof planes so its original corners remain covered."""
    import buildings as b
    from frchurches import _clip, _surface

    run = min(half, length)
    planes = ((across/half, 1.), (-across/half, 1.), (axis/run, length/run), (-axis/run, length/run))

    def height(p):
        return eave + rise*max(0., min(offset-float(dnp.matmul(p-centre, normal)) for normal, offset in planes))

    def uv(p):
        delta = np.asarray(p[:2])-centre
        return (float(dnp.matmul(delta, axis))/b.ROOF_UV_M,
                float(dnp.matmul(delta, across))/b.ROOF_UV_M)

    for indexes in faces:
        for k, (slope, level) in enumerate(planes):
            piece = ring[indexes]
            for j, (other, offset) in enumerate(planes):
                if k != j:
                    piece = _clip(np.asarray(piece), offset-level+dnp.matmul(np.asarray(piece)-centre, slope-other))
                    if len(piece) < 3:
                        break
            _surface(mesh, piece, height, roof, uv)
    return height, planes


def _hip_joints(planes, start, step, size):
    """Wall break points where two active hip planes meet on a mapped edge."""
    starts = [c-float(dnp.matmul(start, d)) for d, c in planes]
    slopes = [-float(dnp.matmul(step, d)) for d, _ in planes]
    joints = set()
    for i in range(len(planes)):
        for j in range(i):
            delta = slopes[i]-slopes[j]
            if abs(delta) > 1.e-9:
                t = (starts[j]-starts[i])/delta
                if 1.e-5 < t < 1.-1.e-5 and starts[i]+t*slopes[i] <= min(
                        a+t*v for a, v in zip(starts, slopes)) + 1.e-7:
                    joints.add(round(t*size, 7))
    return tuple(sorted(joints))


def _tower_sites(ring, centre, axis, across, length, half, forms, family, end):
    """Find full tower footprints within the original exterior, even on a stepped plan."""
    from frchurches import _inside_rectangle

    scale = min(5., max(1., half * (.31 if family == 'cathedral' else .26)))
    for k, form in enumerate(forms):
        front = end if family in ('church', 'cathedral') else (-1. if k else 1.)
        for size in (scale, scale*.72, scale*.47):
            side = -1. if k else 1.
            goal = 0. if len(forms) == 1 else side * max(0., half-size-.24)
            for along, cross in ((.91, .91), (.76, .91), (.87, .61), (.63, .72), (.47, .65), (.24, .0)):
                centre_t = centre + axis*front*(length-size-.24)*along + across*goal*cross
                if _inside_rectangle(ring, centre_t, axis, across, size+.19, size+.19):
                    yield k, form, centre_t, size
                    break
            else:
                continue
            break


def _west(axis, seed):
    return -1. if axis[0] > .12 else 1. if axis[0] < -.12 else (-1. if seed < .5 else 1.)


def _crossing_site(ring, centre, axis, across, length, half):
    from frchurches import _inside_rectangle

    scale = min(3.8, half*.28)
    for size in (scale, scale*.76):
        for offset in (0., .18, -.18, .31, -.31):
            point = centre+axis*(length-size)*offset
            if _inside_rectangle(ring, point, axis, across, size+.20, size+.20):
                return point, size
    return None


def _crossing_fits(spec):
    import buildings as b

    centre, axis, length, half = b.oriented_box(spec.ring)
    across = np.array((-axis[1], axis[0]))
    return _crossing_site(spec.ring, centre, axis, across, length, half) is not None


def _crossing_towers(ring, centre, axis, across, length, half, forms, end):
    from frchurches import _inside_rectangle

    tower = _crossing_site(ring, centre, axis, across, length, half)
    if tower is None:
        return []
    point, spire_size = tower
    towers = [(-1, forms[0], point, spire_size)]
    crossing_along = dnp.dot(point-centre, axis)
    scale = min(4.6, half*.34)
    south = -1. if across[1] >= 0. else 1.
    sides = (south,) if len(forms) == 2 else (-1., 1.)
    for size in (scale, scale*.78, scale*.59):
        for forward, setback in ((.91, .86), (.84, .68), (.80, .52), (.80, .45), (.73, .51), (.73, .41)):
            along = end*(length-size-.24)*forward
            lateral = (half-size-.24)*setback
            if lateral < size+.18 or abs(along-crossing_along) < spire_size+size+.18:
                continue
            points = [centre+axis*along+across*lateral*side for side in sides]
            if all(_inside_rectangle(ring, p, axis, across, size+.18, size+.18) for p in points):
                return towers+[(i, form, p, size) for i, (form, p) in enumerate(zip(forms[1:], points))]
    return towers


def _separate_towers(towers):
    return len(towers) == 2 and math.hypot(*(towers[0][2]-towers[1][2])) > math.sqrt(2.)*(towers[0][3]+towers[1][3])


def _mapped_towers(ring, sites, axis, across, forms):
    """Fit the documented tower bases to the outline supplied by the tile."""
    from frchurches import _inside_rectangle

    towers = []
    for k, (form, (point, half)) in enumerate(zip(forms, sites or ())):
        for scale in (1., .80, .62):
            size = half*scale
            if _inside_rectangle(ring, point, axis, across, size+.12, size+.12):
                towers.append((k, form, point, size))
                break
    return towers if _separate_towers(towers) else []


def _paired_survey(spec, sites, survey):
    """Check whether two supported elevations align across the same end of the nave."""
    if not sites or len(sites) < 2 or survey.roof_m is None:
        return False
    import buildings as b

    peaks = [tower.peak_m for tower in survey.towers[:2]]
    if (len(peaks) < 2 or any(peak is None for peak in peaks)
            or min(peaks) < survey.roof_m + 7. or abs(peaks[0] - peaks[1]) > 10.):
        return False
    centre, axis, length, half = b.oriented_box(spec.ring)
    across = np.array((-axis[1], axis[0]))
    a, b_ = (point - centre for point, _ in sites[:2])
    along = np.array([a @ axis, b_ @ axis])
    return (min(abs(along)) >= length * .35 and along[0] * along[1] > 0.
            and abs(along[0] - along[1]) < length * .30 and abs((a - b_) @ across) > half * .40)


def _twin_sites_fit(spec, sites=None):
    import buildings as b

    ring = np.asarray(spec.ring, np.float64)
    centre, axis, length, half = b.oriented_box(ring)
    across = np.array((-axis[1], axis[0]))
    forms = DESIGNS['gothic_twin_spire'].towers
    if sites and _mapped_towers(ring, sites, axis, across, forms):
        return True
    towers = list(_tower_sites(ring, centre, axis, across, length, half, forms, 'cathedral', _west(axis, spec.seed)))
    return _separate_towers(towers)


def _ornamental_cap(mesh, centre, axis, across, size, top, mat, circular=False):
    """Capped crenellations used on fortified keeps and the towers of Gothic fronts."""
    import buildings as b

    spacing = min(.42, size*.22)
    cap_height = min(.75, size*.39)
    if circular:
        for i in range(8):
            angle = i*math.tau/8
            spoke = np.array((dmath.cos(angle), dmath.sin(angle)))
            b._box_tiled(mesh, centre+spoke*(size-spacing*.9), spoke, spacing*.42, spacing*.56,
                         top-cap_height, top, mat)
    else:
        radius = size-spacing*.55
        for a, bdir in ((axis, across), (-axis, across), (across, axis), (-across, axis)):
            for offset in (-.59, 0., .59):
                b._box_tiled(mesh, centre+a*radius+bdir*(radius*offset), a, spacing*.50, spacing*.60,
                             top-cap_height, top, mat)


def _towers(mesh, towers, axis, across, base, eave, roof_cap, total_top, looks, detail, windows, spire_cover=None):
    import buildings as b
    from frchurches import GOTHIC_CROWNS, _crown_roof, _cross, _gothic_crown, _hip_roof, _rect, _ring_section, _surface

    stone, trim, shade, cover, metal = looks
    for _, form, p, size in towers:
        top = total_top if form not in ('short', 'short_keep') else roof_cap+.47*(total_top-roof_cap)
        spired = form == 'spire' or form in GOTHIC_CROWNS
        lower = (base if (spired and form != 'gothic_crossing')
                 or form in ('square', 'short', 'round', 'square_keep', 'short_keep') else eave-.32)
        bell_floor = roof_cap if spired or form == 'belfry_cap' else eave
        square = _rect(p, axis, across, size, size)
        if form == 'round':
            cap = min(.75, size*.39)
            circle = np.array([p+size*np.array((dmath.cos(i*math.tau/12), dmath.sin(i*math.tau/12))) for i in range(12)])
            head = top-cap
            if detail and head-lower > 1.5:
                course = min(.22, size*.11)
                _ring_section(mesh, circle, lower, circle, head-course, stone, b.SIDING_UV_M)
                _ring_section(mesh, circle, head-course, circle, head, trim, b.SIDING_UV_M)
            else:
                _ring_section(mesh, circle, lower, circle, head, stone, b.SIDING_UV_M)
            _surface(mesh, circle, lambda _: top-cap, trim, lambda q: (q[0]/6., q[1]/6.))
            _ornamental_cap(mesh, p, axis, across, size, top, trim, circular=True)
            continue
        if form in ('square', 'short', 'square_keep', 'short_keep'):
            cap = min(.75, size*.39)
            head = top-cap
            _ornamental_cap(mesh, p, axis, across, size, top, trim)
            _surface(mesh, square, lambda _: head, trim, lambda q: (q[0]/6., q[1]/6.))
        elif form == 'belfry_cap':
            top = roof_cap+.24*(top-roof_cap)
            head = top-min(size*1.35, (top-eave)*.34)
            _ring_section(mesh, square, head, np.repeat(p[None, :], 4, axis=0), top, cover, b.ROOF_UV_M)
        elif spired:
            above_roof = top-roof_cap
            cross = min(.75, size*.27, above_roof*.10)
            head = roof_cap+above_roof*.29
            rise = top-cross-head
            if form == 'spire':
                _crown_roof(mesh, square, p, head, rise, cover, 'needle')
            else:
                spire_mat = cover if spire_cover is None else spire_cover
                _gothic_crown(mesh, square, p, axis, across, size, head, rise, spire_mat, trim, form, detail=detail)
            _cross(mesh, p, across, top-cross, cross, metal)
        else:
            cross = min(.61, size*.21) if form == 'bell' else 0.
            rise = max(.52, (top-eave)*(.46 if form == 'pavilion' else .16))
            head = top-cross-rise
            if form == 'pavilion':
                _crown_roof(mesh, square, p, head, rise, cover, 'octagon')
            else:
                _hip_roof(mesh, square, p, axis, size, size, head, rise, cover)
            _cross(mesh, p, across, top-cross, cross, metal)
        for k, q in enumerate(square):
            end = square[(k+1) % 4]
            span = head-bell_floor
            cuts = ()
            if detail and span > 1.6 and form not in ('square_keep', 'short_keep'):
                centres = (.60, 1.40) if size > 2.05 else (1.,)
                sill = bell_floor+span*(.18 if spired else .46)
                spring = bell_floor+span*(.71 if spired else .73)
                cuts = [(size*c, min(size*.56, 1.32), sill, spring, span*.14) for c in centres]
            wall(mesh, q, end, lower, lambda _: head, stone, trim, shade, square, cuts,
                 detail=windows if detail else None)
        if detail and head-lower > .8:
            b._box_tiled(mesh, p, axis, size+.055, size+.055, head-.51, head-.35, trim)


def draw(mesh, spec, gmin, gmax, looks, ring, faces, *, lite=False, collision=False):
    """Build the same outline and major silhouette in near, far and collision meshes."""
    import buildings as b
    from frchurches import _nave_roof, _surface

    variant, top = spec.fr_landmark
    design = DESIGNS[variant]
    centre, axis, length, half = b.oriented_box(ring)
    across = np.array((-axis[1], axis[0]))
    ground = b.base_z(spec, gmin, gmax)
    base = gmin-(b.FOUNDATION_M if collision else b.SKIRT_LITE_M if lite else b.SKIRT_M)
    eave = ground + spec.height
    total_top = ground + top
    cathedral = design.family == 'cathedral'
    worship = cathedral or design.family == 'church'
    pointed = worship and design.pointed
    end = _west(axis, spec.seed)
    crossing = bool(design.towers and design.towers[0] == 'gothic_crossing')
    roof_rise = spec.fr_nave_rise or top*(design.ridge-design.eave)
    if crossing:
        roof_rise = min(roof_rise, (top-spec.height)*.40)
    crown = ground + min(top, spec.height+roof_rise)
    if crossing:
        towers = _crossing_towers(ring, centre, axis, across, length, half, design.towers, end)
    else:
        towers = _mapped_towers(ring, spec.fr_landmark_towers, axis, across, design.towers)
        if not towers:
            towers = list(_tower_sites(ring, centre, axis, across, length, half, design.towers, design.family, end))
        # A narrow wing can force both towers towards the same centre.
        if len(towers) == 2 and not _separate_towers(towers):
            towers.pop()
    if spec.fr_no_tower:
        towers = []
    if not towers:
        crown = total_top if spec.fr_nave_rise is None else eave + spec.fr_nave_rise
    stone_name = {'stone': b.STONE, 'rubble': b.STONE_RUBBLE, 'brick': b.BRICK_WALL, 'plaster': b.STUCCO}[design.masonry]
    stone_override, roof_override, tint = spec.fr_church_finish or (None, None, None)
    stone = looks[stone_override or b.custom_look(stone_name, tint or design.tint)]
    trim = looks[b.custom_look(b.STONE, (.94, .88, .77))]
    shade = looks[b.custom_look(b.STONE, (.20, .18, .15))]
    meta = b.ROOF_TILES if design.clay else b.ROOF_SLATE_DARK
    cover = looks[roof_override or f'{meta}|0']
    metal = looks[b.custom_look('bne_fr_house_metal', (.38, .32, .25))]
    planes = ()
    if design.roof == 'gable':
        roof = _nave_roof(mesh, ring, faces, centre, axis, across, half, eave, crown-eave, cover, b.ROOF_UV_M)
    elif design.roof == 'hip':
        roof, planes = _hipped(mesh, ring, faces, centre, axis, across, length, half, eave, crown-eave, cover)
    else:
        roof = lambda _: eave if towers else total_top
        for idx in faces:
            _surface(mesh, ring[idx], roof, looks[f'{b.ROOF_FLAT}|0'], lambda p: (p[0]/6., p[1]/6.))

    detail = not (lite or collision)
    glass = looks[b.custom_look('bne_fr_house_glass', (.33, .41, .50))]
    wood = looks[b.custom_look('bne_fr_house_wood', (.40, .31, .25))]
    relief = 'nave' if design.family == 'church' else design.family
    windows = Detail('window', ground, glass, trim, stone, dressed=True, pointed=pointed,
                     depth=.30, relief=relief)
    central_glass = replace(windows, kind='rose') if cathedral and pointed else windows
    door = Detail('door', ground, wood, metal, stone, dressed=True, pointed=pointed,
                  depth=.30, relief=relief)
    bells = Detail('belfry', None, shade, wood, pointed=pointed, depth=.26, relief='tower')
    edges = np.roll(ring, -1, axis=0)-ring
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    # A west front is typical. North-south church footprints use their stable mapped seed.
    forward = end*axis if worship else across
    align = dnp.matmul(normals, forward)
    front = int(np.argmax(align))
    wall_height = spec.height
    budget = 24
    for i in (front, *(j for j in range(len(ring)) if j != front)):
        a, edge = ring[i], edges[i]
        size = math.hypot(*edge)
        if size <= .02:
            continue
        # Break exact wall edges under changes in roof plane where the gable crosses them.
        lateral = float(dnp.matmul(edge, across))
        ridge = -float(dnp.matmul(a-centre, across))*size/lateral if design.roof == 'gable' and abs(lateral) > 1e-8 else None
        cuts = []
        if detail and budget and size >= 3.8:
            if i == front:
                cuts.append((size*.5, min(size*.27, 3.05 if cathedral else 2.15), ground+.06,
                             ground+min(wall_height*.38, 4.7), min(wall_height*.16, 1.65), door))
            span = 8.0 if cathedral else 4.5
            count = min(5, budget-len(cuts), max(1, round(size/span)))
            for k in range(count):
                x = size*(k+1)/(count+1)
                if worship and i == front and abs(x-size*.5) < size*.14:
                    continue
                sill = ground + wall_height*(.33 if cathedral else .53)
                cuts.append((x, min(2.3 if cathedral else 1.42, size*.20), sill,
                             sill+wall_height*(.29 if cathedral else .22), wall_height*.10, windows))
            budget -= len(cuts)
        joints = _hip_joints(planes, a-centre, edge, size) if planes else ()
        wall(mesh, a, a+edge, base, roof, stone, trim, shade, ring, cuts, ridge,
             detail=windows if detail else None, breaks=joints,
             central_glass=central_glass if detail and worship and i == front else None)
    b._underside(mesh, ring, (), base, stone, repeat=b.SIDING_UV_M)
    spire_cover = None
    if variant == 'bayonne_sainte_marie':
        spire_cover = trim
    elif crossing and design.clay:
        spire_cover = looks[f'{b.ROOF_SLATE_DARK}|0']
    _towers(mesh, towers, axis, across, base, eave, crown, total_top, (stone, trim, shade, cover, metal), detail, bells,
            spire_cover)
    return True


def measured_walls(mesh, spec, ring, z0, eave, looks):
    """Add dressed reveals to selected mapped parts while keeping their existing walls and roofs in place."""
    import buildings as b

    ground = eave - spec.height
    trim = looks[b.custom_look(b.STONE, (.94, .88, .77))]
    shade = looks[b.custom_look(b.STONE, (.20, .18, .15))]
    glass = looks[b.custom_look('bne_fr_house_glass', (.34, .43, .54))]
    wood = looks[b.custom_look('bne_fr_house_wood', (.42, .31, .25))]
    masonry = looks[spec.wall]
    windows = Detail('window', ground, glass, trim, masonry, dressed=True, pointed=True, depth=.27,
                     relief='cathedral')
    rose = replace(windows, kind='rose')
    door = Detail('door', ground, wood, trim, masonry, dressed=True, pointed=True, depth=.27,
                  relief='cathedral')
    edges = np.roll(ring, -1, axis=0)-ring
    front = int(np.argmax(-edges[:, 1])) if spec.fr_landmark_part == 'front' else -1
    budget = 16
    for i in (range(len(ring)) if front < 0 else (front, *(j for j in range(len(ring)) if j != front))):
        a, edge = ring[i], edges[i]
        q = a+edge
        size = math.hypot(*edge)
        cuts = []
        if size >= 3.6 and budget:
            if i == front:
                cuts.append((size*.5, min(size*.30, 2.5), ground+.06, ground+min(3.2, spec.height*.37),
                             min(1.3, spec.height*.16), door))
            count = min(4, budget-len(cuts), max(1, round(size/6.2)))
            for k in range(count):
                x = size*(k+1)/(count+1)
                if i == front and abs(x-size*.5) <= size*.13:
                    continue
                sill = ground + spec.height*.30
                cuts.append((x, min(size*.22, 2.0), sill, sill+spec.height*.33,
                             spec.height*.12, windows))
            budget -= len(cuts)
        wall(mesh, a, q, z0, lambda _: eave, masonry, trim, shade, ring, cuts, detail=windows,
             central_glass=rose if i == front else None)
