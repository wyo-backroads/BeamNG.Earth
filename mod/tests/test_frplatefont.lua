local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
dofile(dir .. '/stubs.lua')
local font = require('beamngEarth/frplatefont')

local function near(value, expected)
  return math.abs(value - expected) < .001
end

local eu = font.resolve('ab-123-cd', '52-11', {}).nodes
T.check(eu.glyph1.src:match('/65%.png$') and eu.glyph3.src:match('/45%.png$') and
          eu.glyph9.src:match('/68%.png$'), 'single-line number and manual lower-case lettering select the original glyphs')
T.check(near(eu.glyph1.style.left, 119.3) and near(eu.glyph1.style.top, 17.12) and
          near(eu.glyph1.style.width, 98.6) and near(eu.glyph1.style.height, 151.3), 'EU glyphs retain legacy dimensions and centering')
T.check(near(eu.glyph4.style.left - eu.glyph3.style.left, 47.6), 'the hyphen has the original narrow advance')

local us = font.resolve('AB-123-CD', '30-15', { name = 'BeamNG.Earth France CO' }).nodes
T.check(us.glyph1.src:match('/65%-light%.png$'), 'collector values select the light glyphs')
T.check(near(us.glyph1.style.top, 24.9) and near(us.glyph4.style.top, 195.1), 'the two-line plate splits after three characters')
T.check(near(us.glyph1.style.left, 247.6) and near(us.glyph4.style.left, 99.7), 'each line is centered separately')

local short = font.resolve('A B', '52-11', {}).nodes
T.check(not short.glyph2 and near(short.glyph3.style.left - short.glyph1.style.left, 146.2), 'manual spaces reserve width without drawing a glyph')
local long = font.resolve('ABCDEFGHIJKL', '52-11', {}).nodes
T.check(near(long.glyph1.style.left, 97) and not long.glyph10, 'long text shrinks to the plate art width')
local reported = font.resolve('GE-217080', '52-11', { name = 'BeamNG.Earth France 01' }).nodes
T.check(reported.glyph1.src:match('/71%.png$') and reported.glyph9.src:match('/48%.png$') and
          near(reported.glyph1.style.left, 97) and
          near(reported.glyph9.style.left + reported.glyph9.style.width, 927),
        'the reported manual Ain registration renders all nine characters between the badges')
T.check(not next(font.resolve('', '52-11', {}).nodes) and not next(font.resolve('ABC', 'unknown', {})),
        'blank text and unsupported ratios do not create glyphs')

T.done('test_frplatefont')
