"""French registers on the existing signmesh palette, dimensions in metres.

The approach looks along +Y. Shape outlines, paint depth, anti-overlap
spacing, metal, film, glyphs and B/A artwork come from the regional kit.
"""
import frregulatorymesh as limits
import frroadmesh as fr
import frwarningsmesh as warn
import signmesh as sm
import signpanels

GAP = .065
BOARDS = ('H32', 'C50')


def _panel(code, value, fast):
    if code in BOARDS:
        import frboardevents
        return frboardevents.dimensions(code, value)
    if code == 'C29B':
        side = 1.15 if fast else .90
        return side, side
    if code == 'C28':
        n, left, side = value
        if not (2 <= n <= 6 and n-1 == left and side in ('left', 'right')):
            raise ValueError("unverified lane reduction")
        h = 1.65 if fast else 1.15
        return h*max(1., n/3.5), h
    if code in ('C18', 'A16'):
        if code == 'C18':
            return .75, .75
        w = 1.50 if fast else 1.0
        return w, w*warn.TRIANGLE_RATIO
    if code in warn.CODES:
        return warn.dimensions(code, size=1.50 if fast else .90)
    if code in limits.CODES:
        return limits.dimensions(code, size=1.05 if fast else .75)
    raise ValueError(f"unknown French panel {code!r}")


def _supplement(kind, value, width, fast):
    if kind in ('M1', 'M2'):
        return width * (.98 if kind == 'M2' else .90), (.42 if fast else .28)
    if kind in limits.PARKING_EXTENTS or kind == 'M6A':
        side = kind == 'M6A' or limits.PARKING_EXTENTS[kind][0]
        return (max(.48, width*.76) if side else .29,
                (.29 if kind == 'M6A' else .22 if side else .28) + (.085 if value else 0.))
    raise ValueError(f"unknown French supplement {kind!r}")


def layout(event):
    regs = [(event.code, event.value, *_panel(event.code, event.value, event.fast))]
    if event.plate:
        regs.append((*event.plate, *_supplement(*event.plate, regs[0][2], event.fast)))
    if event.lower:
        regs.append((event.lower, None, *_panel(event.lower, None, event.fast)))
    width, height, centres = signpanels.stack([(w, h) for _, _, w, h in regs], GAP)
    return width, height, tuple((*row, z) for row, z in zip(regs, centres))


def _lanes(mesh, width, height, z, value):
    before, after, side = value
    fr.board(mesh, width, height, z, sm.BLUE)
    ink = warn._Ink(mesh, height, z)
    dx = .72 * width / height / max(before-1, 2)
    sign = 1. if side == 'left' else -1.
    start = -.5 * (before-1) * dx
    stem = min(.063, dx*.25)
    for i in range(after):
        ink.arrow(sign*(start+(i+1)*dx), -.39, .39, stem, min(.094, dx*.39), sm.WHITE)
    # The disappearing lane bends into the closest continuing arrow. It
    # never gains another arrowhead that would imply an extra running lane.
    ink.stroke(((sign*start,-.39), (sign*start,-.14), (sign*(start+dx),.24)), stem, sm.WHITE)
    ink.disc(sign*start, -.14, stem/2, sm.WHITE)


def _passing_lane(mesh, side, z):
    # C29b has a shortened opposing arrow and two independent forward
    # arrows. Unlike C28 there is no joining stem or lane drop.
    fr.board(mesh, side, side, z, sm.BLUE)
    ink = warn._Ink(mesh, side, z)
    for x, start, tip in ((-.21, .17, -.40), (.005, -.395, .40), (.22, -.395, .40)):
        base = tip - (.135 if tip > start else -.135)
        ink.rect(x-.032, min(start, base), x+.032, max(start, base), sm.WHITE)
        ink.polygon(((x-.082, base), (x+.082, base), (x, tip)), sm.WHITE)


def _descent(mesh, w, z, grade):
    if not 1 <= grade <= 99:
        raise ValueError("invalid signed gradient")
    warn._triangle(mesh, w, z)
    ink = warn._Ink(mesh, w, z)
    # Inclined ground, a small car with two window cutouts, and a dynamic
    # percent legend. Use one board-relative frame for every road class.
    ink.polygon(((-.332,-.303), (-.180,-.039), (.332,-.303)))
    def car(x, y):
        return -.007+.894*x+.447*y, -.128-.447*x+.894*y
    ink.polygon(tuple(car(x, y) for x, y in ((-.150,.022), (.155,.022), (.151,.074),
                                              (.069,.116), (-.092,.116), (-.145,.068))))
    for a, b in ((-.086,-.026), (-.01,.055)):
        ink.polygon((car(a-.015,.068), car(b+.014,.068), car(b,.103), car(a,.103)), sm.WHITE, layer=1)
    for x in (-.094,.097):
        ink.disc(*car(x,.027),.027)
        ink.disc(*car(x,.027),.011,sm.WHITE,layer=1)
    mesh.text(f'{int(grade)}%', z-.225*w, fr.LETTERING_Y-sm.PRINT_GAP_M, w*.102, w*.224,
              white=True, x_offset=-.107*w, font_key='l1', centre_ink=True, printed=True)


def _metric(mesh, kind, value, w, h, z):
    fr.board(mesh, w, h, z, sm.WHITE, sm.BLACK, r=.032)
    label = signpanels.metric_text(value)
    margin = .37 if kind == 'M2' else .12
    fr.lettering(mesh, label, z, .52*h, (1.-margin)*w, mixed=True)
    if kind == 'M2':
        ink = warn._Ink(mesh, h, z)
        for side in (-1., 1.):
            ink.arrow(side*.39*w/h, -.27, .27, .060, .114)
    return label


def draw(mesh, event, registers, bottom, bases, adjusted_m):
    """Draw in a caller-oriented frame. Each base is a lateral and a local z."""
    label = None
    for code, value, w, h, centre in registers:
        z = bottom+centre
        if code in BOARDS:
            import frboardevents
            frboardevents.draw(mesh, code, value, z)
        elif code == 'C29B':
            _passing_lane(mesh, w, z)
        elif code == 'C28':
            _lanes(mesh, w, h, z, value)
        elif code == 'A16':
            _descent(mesh, w, z, value)
        elif code == 'C18':
            fr.board(mesh, w, h, z, sm.BLUE)
            ink = warn._Ink(mesh, w, z)
            ink.arrow(-.158,.335,-.335,.083,.126,sm.RED)
            ink.arrow(.151,-.335,.335,.124,.149,sm.WHITE)
        elif code in ('M1', 'M2'):
            # A parking approach uses a nominal distance to the first
            # usable aisle. Round only after the support has been fitted.
            if event.code == 'C1A' and code == 'M1':
                adjusted_m = max(10, int(adjusted_m/10.+.5)*10)
            label = _metric(mesh, code, adjusted_m, w, h, z)
        elif code in limits.PARKING_EXTENTS or code == 'M6A':
            limits.parking_plate(mesh, registers[0][2], z-h/2, code, value)
        elif code in warn.CODES:
            warn.draw(mesh, code, size=w, centre_z=z)
        elif not limits.draw(mesh, code, size=w, centre_z=z, speed=value):
            raise ValueError(f"invalid sign {code!r}")
    top = bottom+registers[0][-1]
    if event.code == "A16" and len(bases) > 1:
        # Twin supports stop inside the taper of the triangular panel.
        top -= registers[0][2] * .21
    for lateral, base in bases:
        mesh.box(sm.METAL, (lateral,.064,(top+base-.13)/2), (.038,.039,(top-base+.13)/2))
    return label
