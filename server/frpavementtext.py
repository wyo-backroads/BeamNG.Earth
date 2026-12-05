"""Small white pavement legends as convex, ground-draped paint pieces."""

from functools import lru_cache

import numpy as np


def _rect(left, bottom, right, top):
    return ((left, bottom), (right, bottom), (right, top), (left, top))


def _bevel(outer, inner, sides=range(8)):
    return tuple((outer[i], outer[(i+1) % 8], inner[(i+1) % 8], inner[i]) for i in sides)


def _bend(outline):
    return tuple((outline[i], outline[i+1], outline[6-i], outline[7-i]) for i in range(3))


_OUTLINE = ((.19, 0.), (.81, 0.), (1., .16), (1., .84), (.81, 1.), (.19, 1.), (0., .84), (0., .16))
_HOLE = ((.28, .13), (.72, .13), (.80, .20), (.80, .80), (.72, .87), (.28, .87), (.20, .80), (.20, .20))
_C = _bevel(_OUTLINE, _HOLE, (0, 1, 3, 4, 5, 6, 7))
_S = (((.19, 0.), (.79, 0.), (.72, .14), (.27, .14)),
      *_bend(((.79, 0.), (1., .16), (1., .39), (.79, .57), (.72, .44), (.80, .34), (.80, .20), (.72, .14))),
      ((.21, .44), (.72, .44), (.79, .57), (.28, .57)),
      *_bend(((.21, .44), (0., .60), (0., .84), (.19, 1.), (.28, .86), (.20, .80), (.20, .65), (.28, .57))),
      ((.19, 1.), (.81, 1.), (.72, .86), (.28, .86)),
      ((.81, 1.), (1., .84), (.86, .75), (.72, .86)),
      ((.19, 0.), (0., .16), (.14, .25), (.27, .14)))


def _bowl(bottom, top):
    height = top-bottom
    outer = ((.20, bottom), (.79, bottom), (1., bottom+.28*height), (1., top-.28*height),
             (.79, top), (.20, top), (.20, top-.28*height), (.20, bottom+.28*height))
    inner = ((.20, bottom+.24*height), (.72, bottom+.24*height), (.79, bottom+.39*height),
             (.79, top-.39*height), (.72, top-.24*height), (.20, top-.24*height),
             (.20, top-.39*height), (.20, bottom+.39*height))
    return _bevel(outer, inner, (0, 1, 2, 3, 4))


_E = (_rect(0., 0., .20, 1.), _rect(.20, 0., 1., .14), _rect(.20, .43, .83, .57), _rect(.20, .86, 1., 1.))
_GLYPHS = {'E': _E, 'É': (*_E, ((.37, 1.04), (.59, 1.04), (.83, 1.20), (.61, 1.20))),
           'C': _C, 'O': _bevel(_OUTLINE, _HOLE), 'L': (_rect(0., 0., .20, 1.), _rect(.20, 0., 1., .14)),
           'B': (_rect(0., 0., .20, 1.), *_bowl(0., .50), *_bowl(.50, 1.)),
           'U': (*_bevel(_OUTLINE, _HOLE, (0, 1, 7)), ((.80, .20), (1., .16), (1., 1.), (.8, 1.)),
                 ((0., .16), (.20, .20), (.20, 1.), (0., 1.))),
           'S': _S}


@lru_cache(maxsize=24)
def word(text, width, length):
    """Paint pieces centred on the word, with X right and Y in the driving direction."""
    cells = len(text) + .16*(len(text)-1)
    letter_width = width/cells
    return tuple(np.array([(letter_width*(i*1.16+x)-width/2, length*(y-.5)) for x, y in part])
                 for i, letter in enumerate(text) for part in _GLYPHS[letter])


def chunks(polys, line, station, sense, offset):
    """Warp a legend along a road before its existing marking mesh drapes it to the surface."""
    import franceroads
    import furniture
    import roads

    if not polys:
        return []
    local = np.concatenate(polys)
    p, axes = furniture._at(line, station+sense*local[:, 1])
    right = sense*np.column_stack((axes[:, 1], -axes[:, 0]))
    xy = p[:, :2]+right*(offset+local[:, :1])
    return [roads.mark_poly(part, franceroads.PAINT_MATERIAL)
            for part in np.split(xy, np.cumsum([len(poly) for poly in polys[:-1]]))]
