-- Direction signs (dirsigns.lua; server dirsigns.py): a sign tile's board faces make their Materials before the shape,
-- one per name.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
local S = dofile(dir .. '/stubs.lua')
local dirsigns = require('beamngEarth/dirsigns')
local settings = require('beamngEarth/settings')

T.check(settings.defaults().directionSigns == true, 'direction signs are on by default (the user, 2026-11-05)')
T.check(dirsigns.valid({ bne_dir_a = '/t/a.dds' }), 'a name -> path table is valid')
T.check(not dirsigns.valid({ 'x' }) and not dirsigns.valid('x') and not dirsigns.valid({ a = 1 }), 'anything else is not')

T.check(dirsigns.register({ bne_dir_a = '/t/a.dds', bne_dir_b = '/t/b.dds' }) == 2, 'two names taken')
local a = scenetree.findObject('bne_dir_a')
T.check(a ~= nil and a.fields.mapTo == 'bne_dir_a', 'a Material with mapTo = the mesh\'s material name')
T.check(a.fields.baseColorMap == '/t/a.dds', 'its picture is the base colour map')
T.check(a.fields.version == '1.5' and tonumber(a.fields.retroreflectivity) > 0,
  'direction boards have an opaque PBR face that returns headlights')
T.check(a.canSave == false, 'never saved with the level')
local metal = scenetree.findObject('bne_dir_metal')
T.check(metal ~= nil and metal.fields.mapTo == 'bne_dir_metal', 'the metal Material of the backs and posts exists')
T.check(metal.fields.retroreflectivity == nil, 'the back and fixture have no sheeting')

local made = dirsigns.count
T.check(dirsigns.register({ bne_dir_a = '/t/a.dds' }) == 0, 'a name seen again is not made again')
T.check(dirsigns.count == made, 'and no Material is created for it')

T.check(dirsigns.register({ bne_dir_a = '/t/new/a.dds' }) == 0, 'a restarted server\'s new file is not a new name')
T.check(scenetree.findObject('bne_dir_a').fields.baseColorMap == '/t/new/a.dds', 'but the Material takes the new picture')

local legacy = createObject('Material')
legacy:setField('colorMap', 0, '/t/old.dds')
legacy:registerObject('bne_dir_legacy')
T.check(dirsigns.register({ bne_dir_legacy = '/t/new.dds' }) == 1 and dirsigns.count == made,
  'a legacy Material is upgraded in place')
T.check(legacy.fields.version == '1.5' and legacy.fields.baseColorMap == '/t/new.dds'
  and tonumber(legacy.fields.retroreflectivity) > 0, 'adopted Material has a reflective face and current texture')

T.check(dirsigns.register(nil) == 0 and dirsigns.register({ 1, 2 }) == 0, 'garbage is skipped')
T.check(dirsigns.size() == 3, 'three names are kept')
dirsigns.reset()
T.check(dirsigns.size() == 0, 'a new level forgets them (the Materials stay, adopted when seen again)')
T.check(dirsigns.register({ bne_dir_a = '/t/a.dds' }) == 1 and dirsigns.count == made, 'adopted, not made again')
T.done('test_dirsigns')
