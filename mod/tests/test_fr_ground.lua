local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
dofile(dir .. '/stubs.lua')
require('beamngEarth/lattice').configure(512, 2.0)
require('beamngEarth/follow').configure()
local terrain = require('beamngEarth/terrain')
terrain.configure(512)

local asphaltName, snowName = 'bngEarthGroundAsphalt', 'bngEarthGroundSnow'
local asphalt, snow = createObject('TerrainMaterial'), createObject('TerrainMaterial')
asphalt:registerObject(asphaltName)
snow:registerObject(snowName)
createObject('TerrainMaterial'):registerObject(terrain.MATERIAL)
asphalt:setField('baseColorDetailTex', 0, '/stock/asphalt.png')
asphalt:setField('baseColorMacroTex', 0, '/stock/macro.png')
snow:setField('normalDetailTex', 0, '/stock/snow.png')

function jsonReadFile()
  return {
    [asphaltName] = { baseColorDetailTex = '/fr/asphalt.png', baseColorMacroTex = '/fr/macro.png' },
    [snowName] = { normalDetailTex = '/fr/snow.png' },
  }
end

local layers = { materials = { { asphaltName, 'ASPHALT_OLD' }, { snowName, 'SNOW' } },
  masks = { '/road.mask', '/snow.mask' } }
T.check(terrain.load('/fr.png', 2, 512, 0, 0, 0, layers, '/fr_photo.png', 1024, true), 'import French block')
T.check(asphalt.fields.baseColorDetailTex == '/fr/asphalt.png' and asphalt.fields.baseColorBaseTex == '/fr_photo.png',
  'French detail overlays the block photo')
T.check(terrain.slots[1] == asphaltName and terrain.slots[2] == snowName, 'physics layer names stay stable')

terrain.setWet(2)
T.check(terrain.swap('/fr_wet.ter', 2, 512, 0, 0, 0, layers, nil, nil, nil, true), 'wet French block')
T.check(asphalt.fields.baseColorMacroTex:find(terrain.WET_BLACK, 1, true) ~= nil, 'rain retains its macro darkening')
terrain.setWet(0)
T.check(terrain.reswap('/fr_dry.ter') and asphalt.fields.baseColorMacroTex == '/fr/macro.png', 'dry French grain returns')

T.check(terrain.setLookOverride(snowName, { normalDetailTex = '/stock/winter.png' }) and
  snow.fields.normalDetailTex == '/fr/snow.png', 'French snow survives the seasonal update')
local tb, setField = terrain.get(), terrain.get().setField
function tb:setField(k, i, v)
  if k == 'terrainFile' and v == '/outside_failed.ter' then error('injected swap failure') end
  return setField(self, k, i, v)
end
T.check(not terrain.swap('/outside_failed.ter', 2, 512, 0, 0, 0, layers), 'failed outside swap')
T.check(asphalt.fields.baseColorDetailTex == '/fr/asphalt.png', 'failed swap keeps the French block texture')

T.check(terrain.swap('/outside.ter', 2, 512, 0, 0, 0, layers), 'legacy/unmarked outside block')
T.check(asphalt.fields.baseColorDetailTex == '/stock/asphalt.png' and asphalt.fields.baseColorMacroTex == '/stock/macro.png',
  'outside block restores default pavement')
T.check(snow.fields.normalDetailTex == '/stock/winter.png', 'outside block keeps its live winter look')
T.check(terrain.setLookOverride(snowName, nil) and snow.fields.normalDetailTex == '/stock/snow.png',
  'winter can restore the default snow after exiting France')

T.done('test_fr_ground')
