"""Representative village church materials and bell-tower forms for France."""
from dataclasses import dataclass, replace
from functools import lru_cache

from frchurchera import construction_period, era_from


@dataclass(frozen=True)
class Style:
    masonry: str
    wall_tint: tuple
    trim_tint: tuple
    roof: str
    crown: str
    crown_roof: str
    pitch: float
    pointed: bool = False
    dressed: bool = False


STYLES = {
    'north': Style('brick', (.76, .62, .55), (.94, .87, .75), 'slate', 'needle', 'slate', .85, True, True),
    'brittany': Style('rubble', (.66, .67, .67), (.80, .80, .76), 'slate', 'belfry', 'slate', .91, True, True),
    'normandy': Style('rubble', (.77, .74, .69), (.92, .89, .79), 'scale', 'hip', 'slate', .92, True, True),
    'alsace': Style('stone', (.88, .71, .63), (.81, .57, .48), 'clay', 'saddleback', 'clay', .97, True, True),
    'east': Style('stone', (.84, .80, .72), (.93, .85, .73), 'clay', 'onion', 'scale', .76, False, True),
    'paris_basin': Style('stone', (.87, .83, .73), (.97, .93, .82), 'slate', 'needle', 'slate', .82, True, True),
    'loire': Style('stone', (.96, .89, .76), (.98, .94, .84), 'slate', 'lantern', 'slate', .74, True, True),
    'toulouse': Style('brick', (1.00, .87, .73), (.91, .72, .59), 'clay', 'stepped_wall', 'clay', .50, True, True),
    'southwest': Style('stone', (.90, .83, .72), (.96, .88, .76), 'clay', 'bell_wall', 'clay', .55),
    'basque': Style('plaster', (.95, .90, .82), (.92, .78, .65), 'clay', 'hip', 'clay', .64, False, True),
    'pyrenees': Style('rubble', (.68, .66, .60), (.91, .84, .72), 'slate', 'saddleback', 'slate', .82),
    'alpine': Style('plaster', (.88, .85, .78), (.79, .75, .67), 'slate', 'onion', 'metal', 1.06, False, True),
    'southern_alps': Style('rubble', (.84, .78, .68), (.92, .85, .74), 'slate', 'bell_wall', 'slate', .82),
    'mediterranean': Style('stone', (.96, .87, .72), (.98, .90, .76), 'clay', 'bell_wall', 'clay', .54),
    'corsica': Style('plaster', (.98, .87, .74), (.92, .79, .66), 'clay', 'lantern', 'clay', .50, False, True),
    'auvergne': Style('rubble', (.56, .53, .49), (.75, .70, .61), 'slate', 'octagon', 'slate', .69, False, True),
    'central': Style('stone', (.80, .76, .67), (.94, .88, .77), 'slate', 'needle', 'slate', .78),
}


@lru_cache(maxsize=128)
def for_region(region, era=None):
    """Keep regional masonry and roofing while selecting the forms of a mapped architectural era."""
    style = STYLES.get(region, STYLES['central'])
    local_gable = style.crown in ('bell_wall', 'stepped_wall', 'saddleback')
    if era == 'romanesque':
        return replace(style, crown=style.crown if local_gable else 'hip', pitch=min(style.pitch, .76),
                       pointed=False, dressed=False)
    if era == 'gothic':
        return replace(style, crown='gothic_needle', pointed=True, dressed=True)
    if era == 'renaissance':
        return replace(style, crown=style.crown if local_gable else 'lantern', pointed=False, dressed=True)
    if era == 'baroque':
        crown = style.crown if local_gable or style.crown == 'onion' else 'lantern'
        return replace(style, crown=crown, pointed=False, dressed=True)
    if era == 'neoclassical':
        return replace(style, crown=style.crown if local_gable else 'hip', pitch=min(style.pitch, .68),
                       pointed=False, dressed=True)
    if era == 'revival':
        return replace(style, dressed=True)
    return style
