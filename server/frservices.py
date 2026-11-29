"""French rest-area advance boards and blue service destinations on exit guides."""
import re

import numpy as np

import dmath
import exitsigns
import frroadmesh
import signlayout
import signmesh as sm

SERVICE_NAME = re.compile(r"^aire\s+(?:d(?:e|u|es)\s+|d[’']|pays\b)", re.I)
DISTANCES = (800., 650., 350.)
ICONS = {'parking': 'P', 'toilets': 'WC', 'fuel': 'fuel', 'food': 'food', 'information': 'i',
         'charging': 'charging', 'accessible': 'accessible', 'picnic': 'picnic', 'wash': 'wash',
         'lodging': 'lodging'}


def names(content):
    """Keep posted service names, distinct from French towns such as Aire-sur-la-Lys."""
    explicit = content.get('fr_services', ())
    posted = content.get('fr_full_names') or content.get('names', ())
    values = [*explicit, *(name for name in posted if SERVICE_NAME.match(name))]
    result = {}
    for value in values:
        name = sm.clean(value, False)
        if name:
            result.setdefault(name.casefold(), name)
    return list(result.values())


def size(legend, icons):
    count = sum(key != 'accessible' for key in icons)
    rows = (count + 2) // 3
    width = max(2.55, min(5.6, sm.measure(legend, 'din')[0] * .38 + .5))
    return width, 1.25 + rows * .77 + (.67 if 'accessible' in icons else 0.)


def _plate_icon(mesh, key, x, z, width):
    """Original pictograms on a framed white tile."""
    y = frroadmesh.BOARD_FACE_Y - .002
    half = width / 2.
    points = [(x-half, y, z-.316), (x+half, y, z-.316), (x+half, y, z+.316), (x-half, y, z+.316)]
    mesh.face(sm.BLUE, points)
    mesh.face(sm.WHITE, [(x+a, y-.002, z+b) for a, b in ((-half+.043, -.273), (half-.043, -.273),
                                                           (half-.043, .273), (-half+.043, .273))])

    def shape(points):
        mesh.face(sm.BLACK, [(x+a, y-.004, z+b) for a, b in points])

    def bar(a, b, c, d):
        shape(((a, c), (b, c), (b, d), (a, d)))

    if key == 'fuel':
        bar(-.155, .025, -.204, .195)
        bar(.025, .13, -.153, -.11)
        bar(.11, .156, -.155, .106)
        bar(.065, .155, .083, .127)
        mesh.face(sm.WHITE, [(x+a, y-.006, z+b) for a, b in ((-.117, .040), (-.012, .040),
                                                              (-.012, .145), (-.117, .145))])
    elif key == 'charging':
        shape(((-.04, .22), (.12, .22), (.04, .035), (-.102, .035)))
        shape(((-.065, .074), (.137, .074), (.038, -.082), (-.142, -.082)))
        shape(((-.047, -.04), (.07, -.04), (-.087, -.217)))
    elif key == 'food':
        bar(-.115, -.062, -.19, .08)
        bar(-.167, -.010, .045, .089)
        for q in (-.158, -.103, -.050):
            bar(q, q+.025, .07, .192)
        bar(.074, .126, -.19, .15)
        shape(((.037, .0), (.126, .0), (.126, .198), (.078, .161)))
    elif key == 'picnic':
        bar(-.175, .175, .093, .154)
        bar(-.207, .207, -.048, -.003)
        shape(((-.113, .1), (-.065, .1), (-.119, -.152), (-.172, -.152)))
        shape(((.065, .1), (.113, .1), (.172, -.152), (.119, -.152)))
    elif key == 'lodging':
        bar(-.188, -.141, -.15, .16)
        bar(-.14, .189, -.058, .050)
        bar(.144, .189, -.15, -.057)
        bar(-.122, -.035, .057, .103)
        bar(-.016, .157, .048, .086)
    elif key == 'accessible':
        angles = np.linspace(0., 2.*dmath.pi, 15)
        for a, b in zip(angles[:-1], angles[1:]):
            shape([(-.047+r*dmath.cos(t), -.078+r*dmath.sin(t)) for t, r in
                   ((a, .13), (b, .13), (b, .093), (a, .093))])
        bar(-.050, .013, .117, .185)
        bar(-.071, -.023, .004, .127)
        bar(-.041, .117, -.005, .039)
        shape(((.082, .031), (.132, .041), (.179, -.102), (.126, -.101)))
    elif key == 'wash':
        for a in (-.123, -.041, .041, .123):
            shape(((a-.025, .11), (a+.025, .11), (a, .025)))
        bar(-.13, .13, -.143, -.033)
        shape(((-.10, -.043), (.10, -.043), (.060, .00), (-.060, .00)))
    else:
        mesh.text(ICONS[key], z, y-.005, .31, width-.15, x_offset=x, uppercase=False, centre_ink=True)


def draw(mesh, sign):
    """Two blue text bands, compact white amenity tiles and ground-based uprights."""
    label, icons = sign['service'], sign['icons']
    width, height = sign['width'], sign['height']
    base = sign['bottom'] - sign['centre'][2]
    mesh.transform(sign['centre'], sign['travel'])
    top = base + height
    if 'accessible' in icons:
        _plate_icon(mesh, 'accessible', 0., top-.30, .68)
        mesh.box(sm.METAL, (0., .055, top-.63), (.032, .036, .105))
        top -= .67
    for text in (label, sign['distance']):
        frroadmesh.board(mesh, width, .56, top-.28, sm.BLUE)
        mesh.text(text, top-.28, frroadmesh.BOARD_FACE_Y-.003, .31, width-.18, white=True, uppercase=False,
                  font_key='din', centre_ink=True)
        top -= .625
    regular = [key for key in icons if key != 'accessible']
    for i in range(0, len(regular), 3):
        row = regular[i:i+3]
        panel_width = min(.94, (width-.13)/len(row))
        for j, key in enumerate(row):
            x = (j-(len(row)-1)/2.) * (panel_width + .035)
            _plate_icon(mesh, key, x, top-.34, panel_width)
        top -= .77
    for offset, ground in zip(sign['post_offsets'], sign['bases']):
        low = ground - sign['centre'][2] - .24
        high = base + height - (.72 if 'accessible' in icons else .07)
        mesh.box(sm.METAL, (offset * width, .11, (low+high)/2.), (.065, .071, (high-low)/2.))


def build(frame, objects, context, box, elev, chunks, left_hand, occupied, origin):
    """Select one clear advance position on a mapped service-area approach."""
    import euguardrails

    mesh = sm.Mesh(origin)
    placed = list(occupied)
    for obj in objects:
        extra = obj.get('exit')
        if not extra or extra.get('fr_advance_only_m') is not None:
            continue
        label = extra['label']
        legends = names(label)
        if not legends:
            continue
        legend = legends[0]
        icons = tuple(dict.fromkeys(key for key in label.get('fr_service_icons', ()) if key in ICONS))[:7]
        dimensions = size(legend, icons)
        approach = exitsigns._station(exitsigns._xy(frame, extra['approach']), 1e12)
        if approach is None:
            continue
        distance = next((d for d in DISTANCES if approach[2] >= d+20.), None)
        if distance is None:
            continue
        pavements, mains = exitsigns.source_pavements(frame, obj, context, left_hand)
        choices = exitsigns.place(frame, [obj], (), box, elev, chunks, left_hand, False,
                                  pavements=pavements, ramp_mains=mains, advance_only=True,
                                  advance_stations=((distance, f'{distance:g} m'),), roadside_side=1,
                                  ground_clearance=1.05, profile=lambda *_: dimensions)
        if not choices:
            continue
        sign = choices[0]
        if euguardrails.country_at(frame, sign['centre']) != 'FR' or any(signlayout.overlap(sign, other) for other in placed):
            continue
        draw(mesh, dict(sign, service=legend, icons=icons))
        placed.append(sign)
    return (np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), sm.MATERIALS, np.asarray(mesh.tm)) if mesh.t else None
