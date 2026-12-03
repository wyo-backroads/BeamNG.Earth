"""French gates and triumphal arches on identified, intact building polygons.

Identification uses exact OSM objects or explicit mapped feature types. The model
keeps the original outline, including rotated and skewed walls, and shares a cut
vault between the visible shape and collision. No additional map fetches are made.
"""
from dataclasses import dataclass
import math

import numpy as np

import dmath
import dnp
from frchurches import _clip


@dataclass(frozen=True)
class Site:
    way: str
    name: str
    centre: tuple[float, float]
    merimee: str
    wikidata: str
    height: float | None = None
    bearing: float | None = None   # the passage direction, in degrees clockwise from north


# Grenoble municipal heritage and POP PA00117199 / PA00117200. The 21 m survey
# and the building footprints are from OSM w43899570 and w68283896. Dijon
# municipal heritage and POP PA00112433 identify the monument on OSM w41497744.
SITES = {
    'grenoble_france': Site('w43899570', 'Porte de France', (45.1935954, 5.7194348),
                            'PA00117199', 'Q3399041', 21., 318.),
    'grenoble_laurent': Site('w68283896', 'Porte Saint-Laurent', (45.1979579, 5.7317531),
                             'PA00117200', 'Q22966994', 17.4),
    'dijon_guillaume': Site('w41497744', 'Porte Guillaume', (47.3232888, 5.0347316),
                            'PA00112433', 'Q3398917', 14.),
}
_WAYS = {value.way: key for key, value in SITES.items()}
_HERITAGE = {value.merimee: key for key, value in SITES.items()}
_WIKIDATA = {value.wikidata: key for key, value in SITES.items()}
_GATES = frozenset(('city_gate', 'town_gate'))
_ARCHES = frozenset(('triumphal_arch', 'triumph_arch', 'triumphal_gate'))
_REJECT = frozenset(('ruins', 'demolished', 'razed', 'proposed', 'construction', 'wall', 'bridge', 'station'))
_ROOF_FRACTION = {'grenoble_france': .67, 'grenoble_laurent': .86, 'dijon_guillaume': .84,
                  'city_gate': .86, 'triumphal_arch': .83}


@dataclass(frozen=True)
class Gate:
    profile: str
    height: float
    centre: tuple[float, float]
    across: tuple[float, float]
    through: tuple[float, float]
    ring: tuple[tuple[float, float], ...]   # fitted original plan in the gate's own axes
    half_opening: float
    spring: float
    rise: float


def select(src_record, attrs):
    """Select an evidenced landmark. Names alone are shared by nearby streets and bridges."""
    profile = _WAYS.get(src_record.partition('@')[0]) if isinstance(src_record, str) else None
    if profile is None:
        heritage, wikidata = attrs.get('ref:mhs'), attrs.get('wikidata')
        if heritage:
            profile = _HERITAGE.get(str(heritage).strip().upper())
        if profile is None and wikidata:
            profile = _WIKIDATA.get(str(wikidata).strip().upper())
    cls = str(attrs.get('class') or '').strip().lower()
    historic, tagged = attrs.get('historic'), attrs.get('building')
    if profile is None and not (historic or tagged or cls in _GATES or cls in _ARCHES):
        return None
    historic = str(historic).strip().lower() if historic else ''
    tagged = str(tagged).strip().lower() if tagged else ''
    if (cls in _REJECT or historic in _REJECT or tagged in _REJECT
            or str(attrs.get('ruins') or '').strip().lower() in ('yes', 'true', '1')):
        return None
    if profile is not None:
        return profile
    if cls in _GATES or historic in _GATES or tagged in _GATES:
        return 'city_gate'
    if cls in _ARCHES or historic in _ARCHES or tagged in _ARCHES:
        return 'triumphal_arch'
    return None


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def plan(profile, ring, attrs, *, passage=None):
    """Size a single vaulted opening and retain the polygon. Ambiguous shapes keep their ordinary draw path.

    passage, when known, is an oriented XY vector through the opening. A source
    direction or a clear width/depth distinction is needed to orient a gate.
    """
    import buildings as b

    if profile not in _ROOF_FRACTION or attrs.get('_holes') or attrs.get('_fr_part'):
        return None
    minimum = _number(attrs.get('min_height'))
    if minimum is not None and minimum > .5:
        return None
    outline = np.asarray(ring, np.float64)
    if outline.ndim != 2 or outline.shape[1] != 2 or not 4 <= len(outline) <= 64 or not np.isfinite(outline).all():
        return None
    if np.array_equal(outline[0], outline[-1]):
        outline = outline[:-1]
    if len(outline) < 4:
        return None
    if b._area2(outline) < 0.:
        outline = outline[::-1]
    # Each roof tier and trim panel must fit between points on the mapped outline.
    # A concave plan may be an attached wall or a larger gate complex.
    edge = np.roll(outline, -1, axis=0)-outline
    following = np.roll(edge, -1, axis=0)
    if np.any(edge[:, 0]*following[:, 1]-edge[:, 1]*following[:, 0] < -1.e-7):
        return None
    area = abs(b._area2(outline))*.5
    centre, axis, half_long, half_short = b.oriented_box(outline)
    if not (3.5 <= half_long*2 <= 48. and 1.4 <= half_short*2 <= 26.) or area < 13.:
        return None
    if len(b.triangulate(outline)) != len(outline)-2:
        return None
    site = SITES.get(profile)
    reviewed_height = site.height if site is not None else None
    if passage is not None:
        through = np.asarray(passage, dtype=np.float64)
        if through.shape != (2,) or not np.isfinite(through).all():
            return None
        magnitude = dnp.hypot(*through)
        if magnitude < .01:
            return None
        through = through / magnitude
        across = np.array((through[1], -through[0]))
    elif site is not None and site.bearing is not None:
        bearing = math.radians(site.bearing)
        through = np.array((dmath.sin(bearing), dmath.cos(bearing)))
        across = np.array((through[1], -through[0]))
    else:
        if half_long < (1.18 if site is not None else 1.30)*half_short:
            return None
        across = axis
        through = np.array((-across[1], across[0]))
    local = dnp.matmul(outline-centre, np.column_stack((across, through)))
    extent = np.ptp(local, axis=0)
    if min(extent) <= 1.2 or area < (.69 if site else .77)*float(np.prod(extent)):
        return None
    # A half opening must keep load-bearing masonry on both sides, even for a skewed outline.
    span = 2.*min(float(local[:, 0].max()), -float(local[:, 0].min()))
    measured = _number(attrs.get('height'))
    height = reviewed_height or measured or min(17., max(4.5, span*.96))
    if not 3.4 <= height <= 42. or not 3.4 <= span <= 46.:
        return None
    half = span*(.211 if profile=='grenoble_france' else .237)
    spring = height*(.205 if profile=='grenoble_france' else .39)
    rise = min(half*.90, height*(.165 if profile=='grenoble_france' else .19))
    # At either edge the vault must join one clean jamb rather than produce a second opening.
    if any(len(_sections(local, x)) != 2 for x in (-half, 0., half)):
        return None
    return Gate(profile, height, tuple(centre), tuple(across), tuple(through),
                tuple(map(tuple, local)), half, spring, rise)


def _sections(ring, x):
    ys = []
    for p, q in zip(ring, np.roll(ring, -1, axis=0)):
        if min(p[0], q[0]) <= x < max(p[0], q[0]):
            ys.append(float(p[1] + (x-p[0])*(q[1]-p[1])/(q[0]-p[0])))
    return sorted(ys)


def _world(gate):
    cx, cy = gate.centre
    sx, sy = gate.across
    tx, ty = gate.through

    def at(x, y, z):
        return cx+x*sx+y*tx, cy+x*sy+y*ty, z

    return at


def _face(mesh, at, vertices, material):
    if len(vertices) < 3:
        return
    points = [at(*v) for v in vertices]
    use_z = any(v[2] != vertices[0][2] for v in vertices[1:])
    if use_z:
        uv = [(math.hypot(v[0]-vertices[0][0], v[1]-vertices[0][1])/2.4, v[2]/2.4) for v in vertices]
    else:
        uv = [(v[0]/2.4, v[1]/2.4) for v in vertices]
    x, y, z = vertices[0]
    for i in range(1, len(points)-1):
        dx, dy, dz = (vertices[i][0]-x, vertices[i][1]-y, vertices[i][2]-z)
        ex, ey, ez = (vertices[i+1][0]-x, vertices[i+1][1]-y, vertices[i+1][2]-z)
        cross = (dy*ez-dz*ey, dz*ex-dx*ez, dx*ey-dy*ex)
        if any(abs(value) > 1e-8 for value in cross):
            mesh.tri(points[0], points[i], points[i+1], uv[0], uv[i], uv[i+1], material)


def _cap(mesh, at, ring, triangles, z, material):
    for face in triangles:
        _face(mesh, at, [(*ring[i], z) for i in face], material)


def _join(mesh, at, outer, inner, z0, z1, material):
    for i, p in enumerate(outer):
        j = (i+1) % len(outer)
        _face(mesh, at, [(*p, z0), (*outer[j], z0), (*inner[j], z1), (*inner[i], z1)], material)


def _stations(gate, ring, z, footing):
    half = gate.half_opening
    x = np.linspace(-half, half, 9)
    normalized = x/half
    top = [z+gate.spring+gate.rise*dmath.sqrt(max(0., 1.-v*v)) for v in normalized]
    lo, hi = float(ring[:,0].min()), float(ring[:,0].max())
    intervals = [(lo, x[0], footing, footing), *zip(x[:-1], x[1:], top[:-1], top[1:]),
                 (x[-1], hi, footing, footing)]
    return x, top, intervals


def _shell(mesh, at, ring, triangles, gate, z, footing, eave, stone, trim, striped):
    x, arch, intervals = _stations(gate, ring, z, footing)
    courses = (footing, *np.linspace(z, z+.49*gate.height, 12), eave) if striped else ()
    edges = list(zip(ring, np.roll(ring, -1, axis=0)))
    for a, b, za, zb in intervals:
        if b-a <= .01:
            continue

        def at_height(v):
            return za + (float(v)-a)*(zb-za)/(b-a)

        for ids in triangles:
            polygon = ring[ids]
            left = _clip(polygon, polygon[:,0]-a)
            if len(left) < 3:
                continue
            left = np.asarray(left)
            piece = _clip(left, b-left[:,0])
            _face(mesh, at, [(*p, at_height(p[0])) for p in reversed(piece)], stone)
        for p, q in edges:
            if abs(q[0]-p[0]) < 1e-8:
                if not a <= p[0] < b and not (p[0] == b and b == intervals[-1][1]):
                    continue
                pa, pb = p, q
            else:
                lo, hi = sorted(((a-p[0])/(q[0]-p[0]), (b-p[0])/(q[0]-p[0])))
                lo, hi = max(0., lo), min(1., hi)
                if hi-lo < 1e-8:
                    continue
                pa, pb = p+(q-p)*lo, p+(q-p)*hi
            low_a, low_b = at_height(pa[0]), at_height(pb[0])
            wall = [(*pa,low_a), (*pb,low_b), (*pb,eave), (*pa,eave)]
            if courses and abs(pb[0]-pa[0]) > .65*abs(pb[1]-pa[1]):
                polygon = np.asarray(wall)
                for k, (lo, high) in enumerate(zip(courses, courses[1:])):
                    if high > min(low_a, low_b):
                        clipped = _clip(polygon, polygon[:,2]-lo)
                        if len(clipped) >= 3:
                            clipped = np.asarray(clipped)
                            _face(mesh, at, _clip(clipped, high-clipped[:,2]), trim if k and k%2 else stone)
            else:
                _face(mesh, at, wall, stone)
    for station, ceiling, reverse in ((x[0], arch[0], False), (x[-1], arch[-1], True)):
        ys = _sections(ring, station)
        if len(ys) == 2:
            y0, y1 = ys if not reverse else ys[::-1]
            _face(mesh, at, [(station,y0,footing), (station,y1,footing),
                             (station,y1,ceiling), (station,y0,ceiling)], stone)


def _roof(mesh, at, ring, triangles, gate, z, eave, stone, trim, slate):
    top = z+gate.height
    if gate.profile == 'grenoble_france':
        levels = ((ring, eave), (ring, eave+.18),
                  (ring*np.array((.87,.81)), eave+(top-eave)*.20),
                  (ring*np.array((.49,.41)), eave+(top-eave)*.72),
                  (ring*np.array((.28,.15)), top))
        for k, ((first,h0), (second,h1)) in enumerate(zip(levels,levels[1:])):
            _join(mesh, at, first, second, h0, h1, trim if k==0 else slate)
    else:
        d = top-eave
        levels = ((ring,eave), (ring*.97,eave+d*.13), (ring*.85,eave+d*.25),
                  (ring*.85,eave+d*.79), (ring*.93,eave+d*.86), (ring*.93,top))
        for k, ((first,h0),(second,h1)) in enumerate(zip(levels,levels[1:])):
            _join(mesh, at, first, second, h0, h1, stone if k==2 else trim)
    _cap(mesh, at, levels[-1][0], triangles, top, slate if gate.profile=='grenoble_france' else trim)


def _facial_trim(mesh, at, ring, gate, z, eave, trim, dark):
    """Mouldings sit between the recessed stone skin and the original exterior."""
    span = gate.half_opening

    def panel(sign, start, end, lo, hi, material):
        ys = [_sections(ring, x) for x in (start,end)]
        if any(len(y)!=2 for y in ys) or hi-lo <= .03:
            return
        y0, y1 = (y[-1]-.014 if sign>0 else y[0]+.014 for y in ys)
        points = [(start,y0,lo),(end,y1,lo),(end,y1,hi),(start,y0,hi)]
        _face(mesh, at, points if sign<0 else points[::-1], material)

    def blind_arch(sign, half, lo, spring, rise, material):
        # A blind round-headed relief field above the true through vault.
        stations = np.linspace(-half,half,9)
        for a,b in zip(stations[:-1],stations[1:]):
            ceiling = [spring+rise*dmath.sqrt(max(0., 1.-u*u)) for u in (a/half,b/half)]
            if min(ceiling) > lo+.03:
                panel(sign, a, b, lo, min(ceiling), material)

    for sign in (-1, 1):
        for lr in (-1, 1):
            near, far = sorted((lr*(span+.21),lr*(span+.48)))
            panel(sign,near,far,z+.15,z+gate.spring-.03,trim)
            if gate.profile == 'dijon_guillaume':
                near, far = sorted((lr*(span+.31),lr*(span+.92)))
                panel(sign,near,far,z+.54*gate.height,z+.68*gate.height,dark)
        panel(sign,-span*.21,span*.21,z+gate.spring+gate.rise+.025,z+gate.spring+gate.rise+.27,trim)
    if gate.profile == 'grenoble_france':
        blind_arch(1,span*.88,z+.413*gate.height,z+.55*gate.height,.074*gate.height,dark)
        panel(1,-span*.58,span*.58,z+.436*gate.height,z+.518*gate.height,trim)
        panel(1,-span*.46,span*.46,z+.448*gate.height,z+.506*gate.height,dark)
    elif gate.profile == 'dijon_guillaume':
        for sign in (-1,1):
            panel(sign,-span*.80,span*.80,eave-.59,eave-.23,dark)


def draw(mesh, gate, gmin, gmax, looks, *, lite=False, collision=False):
    """Build one fitted landmark. Coarse and collision meshes keep the same vault and roof height."""
    import buildings as b

    ring = np.asarray(gate.ring, np.float64)
    triangles = b.triangulate(ring)
    at = _world(gate)
    z = min(gmax, gmin+1.45)
    footing = gmin - (b.FOUNDATION_M if collision else b.SKIRT_M)
    eave = z + gate.height*_ROOF_FRACTION[gate.profile]
    colour = {'grenoble_france': (.83,.82,.77), 'dijon_guillaume': (.92,.82,.68)}.get(gate.profile,(.80,.76,.66))
    stone = looks[b.custom_look(b.STONE, colour)]
    trim = looks[b.custom_look(b.STONE, (.95,.91,.82))]
    dark = looks[b.custom_look(b.STONE, (.56,.52,.46))]
    slate = looks[f'{b.ROOF_SLATE_DARK}|0']
    details = not (lite or collision)
    # Recess the surface slightly so the visible bands never extend beyond the mapped base.
    body = ring*.984 if details else ring
    _shell(mesh, at, body, triangles, gate, z, footing, eave, stone, trim,
           details and gate.profile=='grenoble_france')
    if details:
        _join(mesh, at, body, ring, eave, eave, trim)
    _roof(mesh, at, ring, triangles, gate, z, eave, stone, trim, slate)
    if details:
        _facial_trim(mesh, at, ring, gate, z, eave, trim, dark)
    if gate.profile == 'grenoble_france':
        # The old passage is now the memorial. Its narrow stone backing is anchored under the vault.
        p = np.asarray(at(0., -.14, 0.)[:2])
        b._box_tiled(mesh, p, np.asarray(gate.across), gate.half_opening*.78, .17, z-.06, z+gate.spring*.79, dark)
