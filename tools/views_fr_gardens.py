"""Render matched survey projections from audit_fr_gardens.py exports. No game assets."""
from pathlib import Path
import math
import sys
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Point

from report_fr_gardens import VIEWS, load, roster, put, kind, panel_line, frame_keys

INK = '#182c40'
SUB = '#435b6a'
GRID = '#cedad7'
TEAL = '#006a75'
GEN = '#b04f24'
PINE = '#2c7834'
TREE = '#5e9844'
PAPER = '#faf9f5'


@lru_cache()
def font(size, bold=False):
    return ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf', size)


def label(d, x, y, txt, size=20, bold=False, color=INK):
    d.text((x, y), txt, fill=color, font=font(size,bold))


def colour(p):
    return GEN if p['group'] != 'mapped' else PINE if kind(p) == 'hedge' else TEAL


def atlas(data, mapped, pin, heading, width=530):
    z = width*2 / 256
    im = Image.new('RGB', (width*2,)*2, '#e6ebde')
    d = ImageDraw.Draw(im)

    def pts(xy):
        return [(int(x*z), int((256-y)*z)) for x, y in xy]

    for xy, half, _ in data['roads']:
        d.line(pts(xy), fill='#a9b5bb', width=max(1,round(2*half*z)), joint='curve')
    for a, b in data['walks']:
        d.polygon(pts(a+b[::-1]), fill='#d5d4c8')
    if not mapped:
        for xy in data['gardens']:
            d.polygon(pts(xy), fill='#a8cf87')
    for xy in data['buildings']:
        if len(xy)>2:
            d.polygon(pts(xy), fill='#fcfaf6',outline='#8a9696',width=2)
    for xy, half in data['drives']:
        d.line(pts(xy), fill='#c7bbaa', width=max(1,round(2*half*z)))
    for p in data['panels']:
        if mapped and p['group'] != 'mapped':
            continue
        d.line(pts(panel_line(p)), fill=colour(p), width=max(3, round(p['width']*z)))
    for item in data['trees']['points']:
        x,y = pts([item['xy']])[0]
        r = max(4,min(11,int(item['r']*z*.65)))
        d.ellipse((x-r,y-r,x+r,y+r), fill=TREE,outline='#235832')
    d.rectangle((round(25*z),round(25*z),round(231*z),round(231*z)), outline='#4b6265',width=2)
    x,y = pts([pin])[0]
    d.ellipse((x-12,y-12,x+12,y+12), fill=INK,outline='white',width=3)
    theta = math.radians(heading)
    d.line((x,y,x+40*math.sin(theta),y-40*math.cos(theta)),fill=INK,width=6)
    return im.resize((width,width), Image.Resampling.LANCZOS)


def camera(site, data):
    """Closest point on an ordinary traffic lane axis to the preregistered centre."""
    origin = Point(128,128)
    candidates = [LineString(xy) for xy,h,cls in data['roads'] if cls in
                  ('residential','tertiary','secondary','primary','unclassified','living_street') and len(xy)>1]
    axis = min(candidates,key=lambda l:l.distance(origin))
    foot = axis.project(origin)
    a = np.asarray(axis.interpolate(max(0., foot-4.)).coords[0])
    b = np.asarray(axis.interpolate(foot+4.).coords[0])
    bearing = round(math.degrees(math.atan2(*(b-a)))) % 180
    return np.asarray(axis.interpolate(foot).coords[0]), bearing


def eye(data,mapped,pin,heading,w=530,h=219):
    """Level-ground projection. Camera 1.6 m. Draw mapped height and proxy building mass."""
    W,H = w*2,h*2
    horizon = H*.40
    im = Image.new('RGB',(W,H),'#e3eef2')
    d = ImageDraw.Draw(im)
    d.rectangle((0,horizon,W,H),fill='#d9e0cf')
    queue = []
    bearing = math.radians(heading)
    s,c = math.sin(bearing),math.cos(bearing)
    basis = np.array([[c,s],[-s,c]])
    focal = .51*W

    def project(xy,z):
        a,b = xy
        return (W*.5 + focal*a/b,horizon - focal*(z-1.6)/b)

    def clip(xy):
        xy = (np.asarray(xy)[:,:2]-pin) @ basis
        if xy[:,1].max() < .65 or xy[:,1].min()>86:
            return []
        result = []
        for a,b in zip(np.roll(xy,1,axis=0),xy):
            if (a[1] < .65) != (b[1] < .65):
                result.append(a+(b-a)*((.65-a[1])/(b[1]-a[1])))
            if b[1]>=.65:
                result.append(b)
        return result

    def band(xy, colour, rise=0.):
        pts = clip(xy)
        if len(pts)>2:
            d.polygon([project(x,rise) for x in pts],fill=colour)

    def upright(xy, height, colour):
        for a,b in zip(xy,xy[1:]):
            t = clip([a,b])
            if len(t)<2:
                continue
            # Two-point polygon clipping duplicates the near-plane intersection.
            a,b = t[0],max(t,key=lambda x:float(abs(x[1]-t[0][1])+abs(x[0]-t[0][0])))
            if min(a[1],b[1])>75:
                continue
            q = [project(a,0),project(b,0),project(b,height),project(a,height)]
            if max(x for x,y in q)>=0 and min(x for x,y in q)<=W:
                queue.append(((a[1]+b[1])/2,q,colour))

    def ribbon(xy,half,colour):
        a,b = np.asarray(xy[:-1]),np.asarray(xy[1:])
        if not len(a):
            return
        v=b-a
        n=np.column_stack((-v[:,1],v[:,0]))*half/np.maximum(.001,np.linalg.norm(v,axis=1))[:,None]
        for p,q,r in zip(a,b,n):
            band([p+r,q+r,q-r,p-r],colour)

    if not mapped:
        for xy in data['gardens']:
            band(xy,'#afcc8c')
    for xy, half, cls in data['roads']:
        ribbon(xy,half,'#93a2ac')
    for a,b in data['walks']:
        for p,q,r,t in zip(a,a[1:],b,b[1:]):
            band([p,q,t,r],'#e5dac4')
    for xy,half in data['drives']:
        ribbon(xy,half,'#baae9a')
    for xy in data['buildings']:
        if len(xy)>2:
            for p,q in zip(xy,xy[1:]+[xy[0]]):
                diff = np.asarray(q)-p
                tone = int(226+18*abs(diff[1])/max(.1,np.linalg.norm(diff)))
                upright([p,q],5.8,(tone,tone-2,tone-8))
    for p in data['panels']:
        if mapped and p['group']!='mapped':
            continue
        upright(panel_line(p),min(8,max(.1,p['height'])),colour(p))
    for tree in data['trees']['points']:
        a,b = (np.asarray(tree['xy'])-pin) @ basis
        if b < 1 or b>80:
            continue
        r = min(3,max(.6,tree['r']))
        z = tree['h']
        xy = [(a-.13,0),(a+.13,0),(a+.13,z*.32),(a+r,z*.5),(a+.7*r,z*.9),
              (a,z),(a-.7*r,z*.9),(a-r,z*.5),(a-.13,z*.32)]
        queue.append((b,[project((x,b),y) for x,y in xy],TREE))
    for dist,q,colour_ in sorted(queue, key=lambda r:-r[0]):
        d.polygon(q,fill=colour_,outline='#a4adb6' if isinstance(colour_,tuple) else colour_)
    return im.resize((w,h),Image.Resampling.LANCZOS)


def render(root,site):
    name = site['id']
    a,b = [load(root,label,name)['data'] for label in ('before','after')]
    pin,heading = camera(site,b)
    if math.cos(math.radians(heading-int(site['heading']))) < 0:
        heading += 180
    frame,_ = frame_keys(site)
    lat,lon,_ = frame.enu_to_geodetic(*pin,0.)
    page = Image.new('RGB',(1720,1496),PAPER)
    d = ImageDraw.Draw(page)
    label(d,38,28,'MARGNY-LÈS-COMPIÈGNE     /     '+name+'     •     '+('HELD OUT' if name=='G4' else 'REFERENCE'),
          20,True,TEAL)
    label(d,38,66,site['study'],35,True)
    label(d,38,119,'OFFLINE PROJECTIONS     •     256 m square, north up     •     Inner frame marks the measured 206 m square',21,False,SUB)
    for j,(title,data) in enumerate(zip(VIEWS,(a,b,b))):
        x = 38+j*555
        mapped = j==1
        d.line((x,167,x+530,167),fill=TEAL,width=3)
        label(d,x,180,title,23,True)
        page.paste(atlas(data,mapped,pin,heading),(x,222))
        for i,bearing in enumerate((heading,(heading+180)%360)):
            page.paste(eye(data,mapped,pin,bearing),(x,810+i*265))
    for i,bearing in enumerate((heading,(heading+180)%360)):
        label(d,38,770+i*265,f'Bearing {bearing}°    /    Driver height 1.6 m    /    {float(lat):.6f}, {float(lon):.6f}',19,True,SUB)
    for j,(colour_,txt) in enumerate(((TEAL,'Mapped walls and fences'),(PINE,'Mapped hedges'),(GEN,'Inferred boundaries'),
                                     (TREE,'Mapped trees'),('#a8cf87','Garden ground'))):
        x = [38,421,700,1032,1280][j]
        d.rectangle((x,1320,x+20,1340),fill=colour_)
        label(d,x+30,1316,txt,21,True)
    label(d,38,1364,'The middle column isolates V4.2 mapped output. All views omit background canopy, signs, textures and final client culling.',20,False,SUB)
    label(d,38,1399,'Perspective views flatten terrain and use 5.8 m building proxies. Check actual clearances, ground contact and tree crowns in-game.',20,False,SUB)
    label(d,38,1442,'© OpenStreetMap contributors   •   ODbL   •   Overture Maps Foundation 2026-11-18.0   •   Mapterhorn and ESA WorldCover',18,False,SUB)
    page.save(root/'evidence'/(name+'-views.png'),optimize=True)
    return dict(site=name,lat=f'{float(lat):.7f}',lon=f'{float(lon):.7f}',bearing=heading,opposite=(heading+180)%360,
                shift_m=round(float(np.linalg.norm(pin-128)),2))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    cases = roster(root/'evidence'/'blocks.csv',sys.argv[2:] or ['G1','G2','G3','G4'])
    put(root/'evidence','cameras.csv',[render(root,row) for row in cases])
