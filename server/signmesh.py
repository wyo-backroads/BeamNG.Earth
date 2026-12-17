"""Batched dynamic signs. One shared alphabet/material set, no per-name assets.

Metres, local front towards -Y. Town panels grow with the measured glyph advance;
long names are reduced to fit a bounded board. Accents and ligatures are kept.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
import numpy as np
import dmath
import dnp

FONT_PATH=Path(__file__).with_name('data')/'sign_font.json'
MATERIALS=['bne_sign_'+s for s in ('white','red','black','metal','yellow','glyph','blue','green','glyph_white')]
WHITE,RED,BLACK,METAL,YELLOW,GLYPH,BLUE,GREEN,GLYPH_WHITE=range(9)
COLOUR={key:i for i,key in enumerate(('white','red','black','metal','yellow','glyph','blue','green','glyph_white'))}
PRINT_GAP_M = .005
MAX_VERTICES = 60000
ROUNDABOUT_ARROW_DIAMETER = .65
ISLAND_MARKER_WIDTH = .50
PRINT_PREFIX = 'bne_fr_sign_ink_'
_PRINT_COLOURS = (WHITE, RED, BLACK, YELLOW, GLYPH, BLUE, GREEN, GLYPH_WHITE)
_PRINT_MATERIALS = dict(zip(_PRINT_COLOURS, range(len(MATERIALS), len(MATERIALS)+len(_PRINT_COLOURS))))
MATERIALS.extend(PRINT_PREFIX+MATERIALS[i].removeprefix('bne_sign_') for i in _PRINT_COLOURS)
CYAN_ROUTE = len(MATERIALS)
MATERIALS.append('bne_fr_sign_cyan_route')
WINTER_GREY_INK = len(MATERIALS)
MATERIALS.append(PRINT_PREFIX + 'winter_grey')
_PRINT_MATERIALS[CYAN_ROUTE] = len(MATERIALS)
MATERIALS.append(PRINT_PREFIX + 'cyan_route')


def print_ink(material):
    return _PRINT_MATERIALS[material]


def printed_material(name):
    """Printed decals stay single-sided even when the solid mesh is closed."""
    return name.startswith(PRINT_PREFIX) or name == 'bne_fr_highway_glyph_yellow'

@lru_cache(maxsize=1)
def font():return json.loads(FONT_PATH.read_text(encoding='utf-8'))

@lru_cache(maxsize=1)
def font_signature():
    """Repacking the atlas changes UVs even when the layout code is unchanged."""
    return hashlib.sha256(FONT_PATH.read_bytes()).hexdigest()


def clean(text,uppercase=True):
    text=unicodedata.normalize('NFC',str(text or ''))
    if uppercase:text=text.upper()
    text=' '.join(''.join(c if c.isprintable() else ' ' for c in text).split())
    return text[:160]


def face_font(key=None):
    data=font()
    return data.get('fonts',{}).get(key,data)


def _font_character(ch, glyphs, aliases):
    ch = aliases.get(ch, ch)
    if ch in ('’', '‘', 'ʼ', '＇') and ch not in glyphs:
        return aliases.get("'", "'")
    return ch


def glyph_for(ch,key=None):
    face=face_font(key)
    ch=_font_character(ch, face['glyphs'], face.get('aliases', {}))
    g=face['glyphs'].get(ch)
    if g is None:g=face_font('fallback')['glyphs'].get(ch)
    return g if g is not None else face['glyphs'].get('?',face_font('fallback')['glyphs']['?'])


def font_text(text,key=None):
    f=face_font(key)
    aliases=f.get('aliases', {})
    glyphs=f['glyphs']
    text=''.join(_font_character(c, glyphs, aliases) for c in text)
    context=f.get('hyphen_context')
    if context:
        text=''.join(context['glyph']if c=='-' and 0<i<len(text)-1 and text[i-1]in context['left']and text[i+1]in context['right']else c for i,c in enumerate(text))
    return text


def measure(text,key=None,scale=1.,tracking=None):
    f=face_font(key);stretch=f['horizontal_scale']*scale
    spacing=f['letter_spacing']if tracking is None else tracking
    x=0.;left=bottom=right=top=0.;has_ink=False
    pairs=f.get('kerning',{});previous=''
    for ch in font_text(text,key):
        x+=pairs.get(previous+ch,0.)*stretch if previous else 0.
        g=glyph_for(ch,key);l,b,r,t=g['bounds']
        if r>l and t>b:
            if not has_ink:left,right,bottom,top=x+l*stretch,x+r*stretch,b,t;has_ink=True
            else:left=min(left,x+l*stretch);right=max(right,x+r*stretch);bottom=min(bottom,b);top=max(top,t)
        x+=(g['advance']+spacing)*stretch
        previous=ch
    return right-left,top-bottom,(left,bottom,right,top),x


def advance(text,key=None):
    f=face_font(key)
    text=font_text(text,key);pairs=f.get('kerning',{})
    return (sum(glyph_for(c,key)['advance']+f['letter_spacing']for c in text)+sum(pairs.get(a+b,0.)for a,b in zip(text,text[1:])))*f['horizontal_scale']


def town_layout(name,style=None,details=()):
    import townlayout
    if style is None:
        import europeinfra
        style=europeinfra.town_style('FR')
    name=clean(name,style.uppercase)
    return townlayout.compose(name,style,measure,details)


def layout(name,uppercase=True,style=None,details=()):
    plan=town_layout(clean(name,uppercase),style,details)
    return clean(name,uppercase),plan.width,plan.height,plan.lines[0].cap


def _direction_width(label):
    return max(1.1, min(3.6, advance(label) * .23 + .45))


def direction_width(labels):
    """Width of a mapped direction stack with the active panel renderer's metrics."""
    import euguardrails

    if euguardrails.enabled():
        from frroadmesh import direction_width as french_width

        return french_width(labels)
    return max((_direction_width(clean(label)) for label in labels), default=1.1)


class Mesh:
    def __init__(self,origin=(0,0,0), bands=None):
        self.bands = bands
        self.origin=np.asarray(origin,float);self.p=[];self.uv=[];self.t=[];self.tm=[]
        self.offset=np.zeros(3);self.axes=np.eye(3)
    def excluded(self, position, width):
        """Keep a board, its posts and its placement record together."""
        return self.bands is not None and self.bands.intersects(position[:2], width / 2 + .01)

    def transform(self,position,into):
        d=np.asarray(into,float);d=d/max(dnp.norm(d),1e-9)
        self.offset=np.asarray(position,float)-self.origin
        self.axes=np.array([[d[1],-d[0],0],[d[0],d[1],0],[0,0,1]])
    def face(self,mat,pts,uv=None):
        p=dnp.matmul(np.asarray(pts,float), self.axes)+self.offset;k=len(self.p)
        self.p.extend(p);self.uv.extend(uv if uv is not None else [(0,0)]*len(p))
        for i in range(1,len(p)-1):self.t.append((k,k+i,k+i+1));self.tm.append(mat)

    def append_mesh(self, other):
        """Add a tile's optional scenery, preserving both material palettes and the vertex budget."""
        if not other.t:
            return True
        base = len(self.p)
        if base + len(other.p) > MAX_VERTICES:
            return False
        materials = list(getattr(self, 'materials', MATERIALS))
        slots = {name: i for i, name in enumerate(materials)}
        remap = []
        for name in getattr(other, 'materials', MATERIALS):
            if name not in slots:
                slots[name] = len(materials)
                materials.append(name)
            remap.append(slots[name])
        offset = other.origin - self.origin
        self.p.extend(np.asarray(other.p) + offset)
        self.uv.extend(other.uv)
        self.t.extend((a + base, b + base, c + base) for a, b, c in other.t)
        self.tm.extend(remap[mat] for mat in other.tm)
        self.materials = materials
        return True
    def box(self,mat,c,half):
        c=np.asarray(c);h=np.asarray(half)
        v=lambda a,b,d:c+h*np.array([a,b,d])
        for face in (((-1,-1,-1),(-1,-1,1),(-1,1,1),(-1,1,-1)),
                     ((1,-1,-1),(1,1,-1),(1,1,1),(1,-1,1)),
                     ((-1,-1,-1),(1,-1,-1),(1,-1,1),(-1,-1,1)),
                     ((-1,1,-1),(-1,1,1),(1,1,1),(1,1,-1)),
                     ((-1,-1,-1),(-1,1,-1),(1,1,-1),(1,-1,-1)),
                     ((-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))):
            self.face(mat,[v(*q) for q in face])
    def rect(self,mat,w,h,z,y,r=.045):
        # Convex rounded rectangle seen from -Y, CCW.
        pts=[];r=min(r,w/2,h/2)
        for cx,cz,start in ((w/2-r,z-h/2+r,-90),(w/2-r,z+h/2-r,0),(-w/2+r,z+h/2-r,90),(-w/2+r,z-h/2+r,180)):
            for a in np.linspace(start,start+90,5):
                rad=math.radians(a);pts.append((cx+r*dmath.cos(rad),y,cz+r*dmath.sin(rad)))
        self.face(mat,pts)
    def panel_body(self,w,h,z,r,*,face_y=-.025,back_y=.025,close_front=True,close_back=True):
        points=[];r=min(r,w/2,h/2)
        for cx,cz,start in ((w/2-r,z-h/2+r,-90),(w/2-r,z+h/2-r,0),(-w/2+r,z+h/2-r,90),(-w/2+r,z-h/2+r,180)):
            for a in np.linspace(start,start+90,5):
                a=math.radians(a);points.append((cx+r*dmath.cos(a),cz+r*dmath.sin(a)))
        front=[(x,face_y,zz)for x,zz in points];back=[(x,back_y,zz)for x,zz in points]
        if close_front:self.face(METAL,front)
        if close_back:self.face(METAL,list(reversed(back)))
        for i,a in enumerate(front):
            j=(i+1)%len(front);self.face(METAL,[a,back[i],back[j],front[j]])
    def german_frame(self,w,h,z):
        """Separate rounded steel tube, open gap and four face clamps.

        26 mm tube and 25 mm clear gap are visual estimates from the reference,
        not claimed national mounting dimensions. The yellow plate stays 900x600.
        """
        radius=.013;gap=.025;r=.070
        hw=w/2+.0125+gap+radius;hh=h/2+.0125+gap+radius
        rings=[]
        for cx,cz,start in ((hw-r,z-hh+r,-90),(hw-r,z+hh-r,0),(-hw+r,z+hh-r,90),(-hw+r,z-hh+r,180)):
            for angle in np.linspace(start,start+90,7):
                a=math.radians(angle);out=np.array([dmath.cos(a),0.,dmath.sin(a)])
                c=np.array([cx+r*dmath.cos(a),0.,cz+r*dmath.sin(a)])
                rings.append([c+radius*(dmath.cos(b)*out+np.array([0.,dmath.sin(b),0.]))
                              for b in np.linspace(0,2*math.pi,8,endpoint=False)])
        for i,ring in enumerate(rings):
            following=rings[(i+1)%len(rings)]
            for j in range(8):
                k=(j+1)%8
                self.face(METAL,[ring[j],ring[k],following[k],following[j]])
        for x in (-w*.36,w*.36):
            for side in (-1,1):
                cz=z+side*(h/2+.012)
                self.box(METAL,(x,-.043,cz),(.012,.009,.040))
                self.box(BLACK,(x,-.053,cz-side*.020),(.004,.002,.004))

    def text(self,text,z,y,height,max_width,white=False,uppercase=True,x_offset=0,
             font_key=None,scale=1.,tracking=None,centre_ink=False,printed=False):
        text=clean(text,uppercase);f=face_font(font_key);stretch=f['horizontal_scale']*scale
        spacing=f['letter_spacing']if tracking is None else tracking
        ink = GLYPH_WHITE if white else GLYPH
        if printed:
            ink = print_ink(ink)
        if centre_ink:
            width,_,(l,b,r,t),_=measure(text,font_key,scale,tracking)
            h=min(height,max_width/max(width,.01));x=-(l+r)*h/2+x_offset
            z-=((b+t)/2)*h
        else:
            h=min(height,max_width/max(advance(text,font_key)*scale,.01));x=-advance(text,font_key)*scale*h/2+x_offset
        pairs=f.get('kerning',{});previous=''
        for ch in font_text(text,font_key):
            x+=pairs.get(previous+ch,0.)*stretch*h if previous else 0.
            g=glyph_for(ch,font_key);l,b,r,t=g['bounds'];u0,v0,u1,v1=g['uv']
            if r>l and t>b:
                self.face(ink,[(x+l*h*stretch,y,z+b*h),(x+r*h*stretch,y,z+b*h),
                                 (x+r*h*stretch,y,z+t*h),(x+l*h*stretch,y,z+t*h)],
                          [(u0,v0),(u1,v0),(u1,v1),(u0,v1)])
            x+=(g['advance']+spacing)*stretch*h
            previous=ch

    def _skyline(self,code,w,h,z,y):
        # Flat national sign pictograms, not invented landmarks of this town.
        shapes={
          'BE':[(0,0),(0,.26),(.12,.21),(.12,.40),(.24,.45),(.24,.88),(.29,1),(.34,.88),(.34,.49),(.53,.39),(.53,.15),(.66,.28),(.76,.22),(.76,.53),(.95,.64),(1,.58),(1,0)],
          'DK':[(0,0),(0,.42),(.11,.61),(.23,.42),(.23,.28),(.35,.28),(.35,.70),(.39,1),(.43,.70),(.43,.38),(.63,.38),(.63,.63),(.76,.78),(.90,.63),(.90,.24),(1,.24),(1,0)],
          'EE':[(0,0),(0,.25),(.14,.45),(.28,.25),(.28,.50),(.40,.50),(.40,.85),(.44,1),(.48,.85),(.48,.50),(.59,.50),(.59,.32),(.70,.46),(.83,.32),(.83,.64),(1,.64),(1,0)],
          'IS':[(0,0),(0,.44),(.16,.70),(.32,.44),(.32,.22),(.42,.22),(.42,.75),(.49,1),(.56,.75),(.56,.30),(.70,.30),(.70,.52),(.85,.74),(1,.52),(1,0)],
          'PL':[(0,0),(0,.30),(.10,.45),(.20,.30),(.20,.78),(.28,1),(.35,.78),(.35,.29),(.45,.48),(.58,.48),(.68,.27),(.75,.27),(.75,.55),(.86,.65),(.94,.55),(.94,.36),(1,.36),(1,0)],
        }
        points=shapes.get(code,shapes['PL']);sw=min(w-.25,1.6);sh=min(.46,h-.44)
        bottom=z-h/2+.095
        # The skyline is concave. Split its x-monotone upper contour into
        # trapezoids; a triangle fan would fill gaps between towers incorrectly.
        for (a,az),(b,bz) in zip(points[1:-1],points[2:]):
            if b<=a:continue
            verts=[((a-.5)*sw,y,bottom),((b-.5)*sw,y,bottom),
                   ((b-.5)*sw,y,bottom+bz*sh),((a-.5)*sw,y,bottom+az*sh)]
            self.face(BLACK,verts)

    def _town_face(self,plan,style,exit=False):
        w,h,z=plan.width,plan.height,plan.centre;p=plan.profile
        french = getattr(style, 'country', '') == 'FR'
        bg,edge=COLOUR[style.background],COLOUR[style.border]
        if exit and plan.country in {'FR','MC'}:edge=BLACK
        self.rect(METAL,w+.025,h+.025,z,-.026,p.radius+.01)
        self.rect(bg,w,h,z,-.027,p.radius)
        self.rect(edge,w-2*p.outer,h-2*p.outer,z,-.029,max(.008,p.radius-p.outer))
        inset=p.outer+p.border
        self.rect(bg,w-2*inset,h-2*inset,z,-.031,max(.004,p.radius-inset))
        for line in plan.lines:
            self.text(line.text,line.centre,-.031-PRINT_GAP_M if french else -.035,line.cap,w-2*p.pad_x,
                      white=style.ink=='white',uppercase=False,font_key=line.font,scale=line.scale,
                      tracking=line.tracking,centre_ink=True,printed=french)
        if style.footer:
            self.face(COLOUR[style.footer],[(-w/2+inset,-.034,plan.bottom+inset),(w/2-inset,-.034,plan.bottom+inset),
                (w/2-inset,-.034,plan.bottom+inset+.045),(-w/2+inset,-.034,plan.bottom+inset+.045)])
        if plan.skyline:self._skyline(style.symbol,w,h,z,-.034)
        if plan.header:
            top=plan.top-inset;bottom=top-plan.header
            self.face(YELLOW,[(-w/2+inset,-.033,bottom),(w/2-inset,-.033,bottom),
                              (w/2-inset,-.033,top),(-w/2+inset,-.033,top)])
            cx=-w/2+inset+.18;cz=(top+bottom)/2
            for material,r,y in ((RED,.145,-.035),(WHITE,.115,-.036)):
                self.face(material,[(cx+r*dmath.cos(a),y,cz+r*dmath.sin(a))for a in np.linspace(0,2*math.pi,24,endpoint=False)])
            self.text(str(style.header_speed),cz,-.038,.12,.21,x_offset=cx,font_key='din',centre_ink=True)
        if exit:
            # A slash has a real, bounded stroke width, not a trapezoid whose
            # apparent thickness changes with the name's length.
            a=np.array([-w/2+inset+.018,plan.bottom+inset+.018])
            b=np.array([w/2-inset-.018,plan.top-inset-.018])
            delta=b-a;normal=np.array([-delta[1],delta[0]])/max(dnp.norm(delta),1e-9)
            half=min(.045,h*.075)
            # Keep all four corners inside the inner board rectangle.
            v=[a-normal*half,b-normal*half,b+normal*half,a+normal*half]
            lo=np.array([-w/2+inset,plan.bottom+inset]);hi=np.array([w/2-inset,plan.top-inset])
            v=[np.maximum(lo,np.minimum(hi,q))for q in v]
            self.face(print_ink(RED) if french else RED,[(q[0],-.040,q[1])for q in v])

    def _town_routes(self, routes, top, max_width, begin, end, position, into):
        from frroadmesh import board, route_colour, route_ink, route_lettering

        height, depth, radius, gap = .235, .030, .025, .045
        rows, widths = [[]], [0.]
        for ref in routes:
            width = min(max_width, max(.40, measure(ref, 'l1')[0]*.145+.12))
            if rows[-1] and widths[-1]+gap+width > max_width:
                rows.append([])
                widths.append(0.)
            widths[-1] += width + (gap if rows[-1] else 0.)
            rows[-1].append((ref, width))
        # The stay remains between the front and back faces as the tabs stack.
        rise = (len(rows)-1)*(height+gap)
        self.box(METAL, (0., 0., top+.065+rise/2), (.020, .018, .145+rise/2))
        for i, (row, span) in enumerate(zip(rows, widths)):
            z = top+.055+height/2+i*(height+gap)
            self.transform(position, into)
            # Multiple tabs share a recessed backing plate across the small gaps.
            front = -depth if len(row) == 1 else -depth+.006
            self.panel_body(span, height, z, radius, face_y=front, back_y=-front,
                            close_front=not begin or len(row)>1, close_back=not end or len(row)>1)
            for travel, show in ((into, begin), (-np.asarray(into), end)):
                if not show:
                    continue
                self.transform(position, travel)
                anchor, left = self.offset.copy(), -span/2
                for ref, width in row:
                    self.offset = anchor+(left+width/2)*self.axes[0]
                    ink = route_ink(ref)
                    board(self, width, height, z, route_colour(ref), edge=ink, r=radius, body=False, face_y=-depth)
                    route_lettering(self, ref, z, .145, width-.10, ink, face_y=-depth)
                    left += width+gap

    def town(self,position,into,name,route='',kind='both',style=None,details=()):
        import europeinfra
        import frrouterefs
        style=style or europeinfra.town_style('FR');plan=town_layout(name,style,details)
        begin = kind in ('both', 'begin')
        end = kind in ('both', 'end') and style.exit != 'none'
        self.transform(position,into)
        self.panel_body(plan.width+.025,plan.height+.025,plan.centre,plan.profile.radius+.01)
        if plan.country=='DE':self.german_frame(plan.width,plan.height,plan.centre)
        if plan.country in ('FR', 'MC') and (begin or end) and (routes := frrouterefs.labels(route)):
            self._town_routes(routes, plan.top, plan.width, begin, end, position, into)
        if begin:
            self.transform(position, into)
            self._town_face(plan, style)
        if end:
            self.transform(position,-np.asarray(into))
            self._town_face(plan, style, exit=True)
        return plan.width
    def direction(self,position,travel,labels,arrow='right',route='',body=True,start_row=0,colour='white',*,width=None):
        import euguardrails
        if euguardrails.enabled():
            from frroadmesh import direction
            return direction(self,position,travel,labels,arrow,route,body,start_row,colour,width=width)
        self.transform(position,travel)
        for row,label in enumerate(labels[:4]):
            label=clean(label)
            w=_direction_width(label) if width is None else width;z=2.5-(start_row+row)*.38
            sign=1 if arrow=='right' else -1
            p=[(-w/2,-.025,z-.16),(w/2-.20,-.025,z-.16),(w/2,-.025,z),(w/2-.20,-.025,z+.16),(-w/2,-.025,z+.16)]
            if sign<0:p=[(-x,y,zz) for x,y,zz in reversed(p)]
            self.face(BLACK,p)
            if body:
                for i,a in enumerate(p):
                    b=p[(i+1)%len(p)]
                    self.face(METAL,[a,(a[0],.025,a[2]),(b[0],.025,b[2]),b])
            p2=[(x*.975,-.028,z+(zz-z)*.88) for x,y,zz in p];self.face(WHITE,p2)
            self.text(label,z-.10,-.032,.21,w-.50)
        route=valid_route(route)
        if route:
            self.rect(YELLOW,max(.55,advance(route)*.17+.15),.28,2.85,-.025,.015)
            self.text(route,2.77,-.03,.16,1.4)

    def island_marker(self, position, into):
        """French J5, with a blank metal back and its face toward oncoming traffic."""
        import buildings

        self.transform(position, into)
        size, centre = ISLAND_MARKER_WIDTH, 1.25
        self.box(METAL, (0., .03, .62), (.024, .024, .65))
        self.panel_body(size, size, centre, .018)
        self.rect(WHITE, size, size, centre, -.026, .018)
        self.rect(BLUE, size - .025, size - .025, centre, -.028, .012)
        outline = size * np.array([(-.37, .37), (-.37, .15), (.01, -.18), (-.13, -.30),
                                   (.38, -.38), (.34, .15), (.20, .01), (-.16, .37)])
        for triangle in buildings.triangulate(outline):
            self.face(print_ink(WHITE), [(x, -.028-PRINT_GAP_M, centre + z) for x, z in outline[triangle]])

    def roundabout_arrow(self, position, into):
        """French B21-1: a white horizontal right arrow on an opaque blue disc."""
        import buildings

        self.transform(position, into)
        radius, centre = ROUNDABOUT_ARROW_DIAMETER / 2, 1.30
        front_y, back_y = -.023, .023
        angles = np.linspace(0., math.pi, 19)[1:-1]
        upper = [(radius, 0.)] + [(radius*dmath.cos(a), radius*dmath.sin(a)) for a in angles] + [(-radius, 0.)]
        lower = [(x, -z) for x, z in reversed(upper)]
        arrow = [(-.225, 0.), (-.225, .048), (.015, .048), (.015, .120), (.240, 0.)]
        mirrored = [(x, -z) for x, z in reversed(arrow[1:-1])]

        # The white arrow shares the blue face's boundaries at the same depth.
        top = upper + arrow
        bottom = [(x, -z) for x, z in reversed(top)]
        for material, outline in ((BLUE, top), (BLUE, bottom), (WHITE, list(reversed(arrow + mirrored)))):
            points = np.asarray(outline)
            for triangle in buildings.triangulate(points):
                self.face(material, [(x, front_y, centre+z) for x, z in points[triangle]])
        rim = upper + lower[1:-1]
        rear = [(x, back_y, centre+z) for x, z in rim]
        self.face(METAL, rear[::-1])
        for a, b in zip(rear, rear[1:] + rear[:1]):
            self.face(METAL, [(a[0], front_y, a[2]), a, b, (b[0], front_y, b[2])])
        self.box(METAL, (0., .047, .59), (.027, .031, .71))

    def write(self,path):
        if not self.t:return False
        if len(self.p)>MAX_VERTICES:raise ValueError('Regional sign tile exceeds vertex budget')
        import cdae
        materials = getattr(self,'materials',MATERIALS)
        triangles = np.asarray(self.tm)
        decals = np.array([printed_material(name) for name in materials], bool)
        cdae.write(str(path),np.asarray(self.p),np.asarray(self.t),uvs=np.asarray(self.uv),
                   material=materials,tri_materials=triangles,object_name='regionalSigns',
                   open_tris=decals[triangles] if decals.any() else None)
        return True


def valid_route(value):
    # Only department roads in this first yellow-cartouche kit. A/N colour systems
    # are intentionally not misrepresented by painting every road number yellow.
    m=re.fullmatch(r'D\s*([0-9]{1,4}[A-Z]?)',clean(value))
    return 'D '+m.group(1) if m else ''
