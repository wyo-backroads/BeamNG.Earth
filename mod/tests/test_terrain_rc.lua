-- luajit mod/tests/test_terrain_rc.lua  (terrain.lua: a ground layer whose zero-mean colour copy the server did not
-- write, server/terraintex.py, takes the stock texture it is made from before the block's first material build)
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
local S = dofile(dir .. '/stubs.lua')
local terrain = require('beamngEarth/terrain')

local RC = '/temp/beamngEarth/terraintex/bne_rc_grass__t_grass_01__t_grass_01_b.png'
local RCM = '/temp/beamngEarth/terraintex/bne_rc_soil__macro_clumply__t_macro_clumpy_b.png'
local grass = S.newObject('TerrainMaterial'); grass:registerObject('bngEarthGroundGrass')
grass:setField('baseColorDetailTex', 0, RC)
grass:setField('baseColorMacroTex', 0, RCM)
local mud = S.newObject('TerrainMaterial'); mud:registerObject('bngEarthGroundMud')
mud:setField('baseColorDetailTex', 0, '/temp/beamngEarth/terraintex/bne_rc_mud__mud__t_mud_b.png')
local cobble = S.newObject('TerrainMaterial'); cobble:registerObject('bngEarthGroundCobble')
local pavers = S.newObject('TerrainMaterial'); pavers:registerObject('bngEarthGroundPavers')
local brick = S.newObject('TerrainMaterial'); brick:registerObject('bngEarthGroundBrick')
local crop = S.newObject('TerrainMaterial'); crop:registerObject('bngEarthGroundFrenchCrop')
local cobbleLook = terrain.LOOKS.bngEarthGroundCobble
local paversLook = terrain.LOOKS.bngEarthGroundPavers
local brickLook = terrain.LOOKS.bngEarthGroundBrick
local cropLook = terrain.LOOKS.bngEarthGroundFrenchCrop
cobble:setField('baseColorDetailTex', 0, cobbleLook.baseColorDetailTex)
cobble:setField('roughnessDetailTex', 0, cobbleLook.roughnessDetailTex)
cobble:setField('groundmodelName', 0, 'COBBLESTONE')
pavers:setField('baseColorDetailTex', 0, paversLook.baseColorDetailTex)
brick:setField('baseColorDetailTex', 0, brickLook.baseColorDetailTex)
crop:setField('baseColorDetailTex', 0, cropLook.baseColorDetailTex)
crop:setField('normalDetailTex', 0, cropLook.normalDetailTex)
crop:setField('groundmodelName', 0, 'DIRT')
FS = { fileExists = function(_, p)
  return p ~= RC and p ~= RCM and p ~= cobbleLook.normalDetailTex and p ~= brickLook.baseColorDetailTex
    and p ~= cropLook.normalDetailTex
end }
local fell = terrain.checkTileTextures()
T.check(#fell == 1 and fell[1] == 'bngEarthGroundBrick'
  and brick:getField('baseColorDetailTex', 0) ~= brickLook.baseColorDetailTex,
  'missing paving colour uses the full fallback')
T.check(cobble:getField('baseColorDetailTex', 0) == cobbleLook.baseColorDetailTex
  and cobble:getField('roughnessDetailTex', 0) == cobbleLook.roughnessDetailTex
  and cobble:getField('normalDetailTex', 0) == terrain.TILE_FALLBACK.bngEarthGroundCobble.normalDetailTex
  and cobble:getField('groundmodelName', 0) == 'COBBLESTONE', 'a missing map keeps the cobble colour and sound')
T.check(pavers:getField('baseColorDetailTex', 0) == paversLook.baseColorDetailTex, 'pre-extracted tile detail stays')
T.check(crop:getField('baseColorDetailTex', 0) == terrain.LOOKS.bngEarthGroundCrop.baseColorDetailTex
  and crop:getField('normalDetailTex', 0) == terrain.LOOKS.bngEarthGroundCrop.normalDetailTex
  and crop:getField('groundmodelName', 0) == 'DIRT', 'incomplete French soil art uses the stock crop textures')
T.check(#terrain.checkTileTextures() == 0, 'checks once before the first block')
T.check(grass:getField('baseColorDetailTex', 0) == '/assets/materials/terrain/grass/t_grass_01/t_grass_01_b.png'
  and grass:getField('baseColorMacroTex', 0) == '/assets/materials/terrain/soil/macro_clumply/t_macro_clumpy_b.png',
  'missing copies: the stock textures')
T.check(mud:getField('baseColorDetailTex', 0) == '/temp/beamngEarth/terraintex/bne_rc_mud__mud__t_mud_b.png',
  'a copy that is there stays')
T.check(terrain.LOOKS.bngEarthGroundGrass.baseColorMacroTex:find('^/temp/beamngEarth/terraintex/bne_rc_') ~= nil,
  'LOOKS name the copies')
T.done('test_terrain_rc')
