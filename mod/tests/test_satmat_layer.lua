-- luajit mod/tests/test_satmat_layer.lua  (the near tiles' asphalt layer: satmat setTexture, 2026-10-22)
-- A tile whose road mask exists beside its texture gets the second layer (the mask as its opacity); a pooled material
-- moved on to a tile without one goes back to one layer, its base map following the texture.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
dofile(dir .. '/stubs.lua')
local satmat = require('beamngEarth/satmat')

local exists = {}
FS = { fileExists = function(_, p) return exists[p] == true end }
local function mat()
  local f = {}
  return { f = f,
    setField = function(self, k, l, v) f[k .. '/' .. l] = v end,
    getField = function(self, k, l) return f[k .. '/' .. l] end }
end

T.check(satmat.maskOf('/temp/s/far_3_-1_0_-1.dds') == '/temp/s/far_3_-1_0_-1_road.dds', 'mask beside the texture')
T.check(satmat.maskOf('/temp/s/far_3_-1_0_-1_r2.dds') == '/temp/s/far_3_-1_0_-1_r2_road.dds', 'a revision: its own mask')

local m = mat()
satmat._setTexture(m, '/temp/s/far_3_0_0_0.dds')
T.check(m.f['colorMap/0'] == '/temp/s/far_3_0_0_0.dds' and m.f['activeLayers/0'] == nil, 'no mask: one plain layer')

exists['/temp/s/far_3_-1_0_-1_road.dds'] = true
satmat._setTexture(m, '/temp/s/far_3_-1_0_-1.dds')
T.check(m.f['activeLayers/0'] == '2' and m.f['version/0'] == '1.5', 'a mask: two layers')
T.check(m.f['opacityMap/1'] == '/temp/s/far_3_-1_0_-1_road.dds', 'the mask is the second layer\'s opacity')
T.check(m.f['baseColorMap/0'] == '/temp/s/far_3_-1_0_-1.dds', 'the photo underneath')
T.check(m.f['detailMap/1'] ~= nil and m.f['detailMapUseUV/1'] == '1', 'the asphalt layer tiled on UV1')
T.check(m.f['detailMap/1'] ~= nil, 'the asphalt grain on the second layer')

satmat._setTexture(m, '/temp/s/far_3_1_0_0.dds')       -- the pooled material moves on to a tile without a mask
T.check(m.f['activeLayers/0'] == '1', 'back to one layer')
T.check(m.f['colorMap/0'] == '/temp/s/far_3_1_0_0.dds' and m.f['version/0'] == '1',
  'a plain DXT1 texture: back to the 1.0 Material (a v1.5 one reads it as linear), its map following the texture')

-- sRGB-tagged textures (server imagery.FAR_SRGB, 2026-11-16): a v1.5 Material, one layer
local head = { ['/temp/s/far_3_2_0_0.dds'] = 'DDS ' .. string.rep('\0', 80) .. 'DX10' .. string.rep('\0', 60),
  ['/temp/s/far_3_3_0_0.dds'] = 'DDS ' .. string.rep('\0', 80) .. 'DXT1' .. string.rep('\0', 40) }
readFile = function(p) return head[p] end
local s = mat()
satmat._setTexture(s, '/temp/s/far_3_2_0_0.dds')
T.check(s.f['version/0'] == '1.5' and s.f['baseColorMap/0'] == '/temp/s/far_3_2_0_0.dds' and s.f['activeLayers/0'] == '1',
  'an sRGB texture: a v1.5 Material, the photo its base map')
T.check(satmat.isSrgb('/temp/s/far_3_2_0_0.dds') and not satmat.isSrgb('/temp/s/far_3_3_0_0.dds')
  and not satmat.isSrgb('/temp/s/none.dds'), 'isSrgb from the DDS header (DX10), a missing file: no')
satmat._setTexture(s, '/temp/s/far_3_3_0_0.dds')
T.check(s.f['version/0'] == '1' and s.f['colorMap/0'] == '/temp/s/far_3_3_0_0.dds', 'then a plain one: 1.0 again')

local regional = '/temp/s/far_3_6_0_0.dds'
local regionalMask = satmat.maskOf(regional)
exists[regionalMask] = true
head[regionalMask] = 'DDS ' .. string.rep('\0', 80) .. 'DX10' .. string.rep('\0', 40) .. 'G\0\0\0'
satmat._setTexture(s, regional)
T.check(s.f['baseColorMap/0'] == regional and s.f['opacityMap/1'] == regionalMask,
  'a French road keeps the tile photo and the original opacity mask')
T.check(s.f['detailMap/1']:find('/fr_ground/asphalt_b.dds', 1, true) ~= nil and
  s.f['detailNormalMap/1']:find('/fr_ground/asphalt_nm.dds', 1, true) ~= nil, 'French road texture and normals')
T.check(s.f['detailScale/1'] == '0.5 0.5', 'French asphalt repeats every four metres')
satmat._setTexture(s, '/temp/s/far_3_-1_0_-1.dds')
T.check(s.f['detailMap/1']:find('/assets/materials/', 1, true) == 1 and s.f['detailScale/1'] == '0.4 0.4',
  'a reused slot restores the ordinary asphalt and its scale')

local direct = '/temp/beamngEarth/session/far_3_4_0_0.dds'
local fallback = '/temp/beamngEarth/session/far_3_5_0_0.dds'
local reads, opens, closed, fullReads = {}, 0, 0, {}
local oldOpen = io.open
io.open = function(path, mode)
  T.check(mode == 'rb', 'opens generated DDS files in binary mode')
  opens = opens + 1
  if path == fallback then error('binary VFS access unavailable') end
  T.check(path == direct, 'opens the requested generated DDS')
  return {
    read = function(_, count)
      reads[#reads + 1] = count
      return head['/temp/s/far_3_2_0_0.dds']:sub(1, count)
    end,
    close = function() closed = closed + 1 end,
  }
end
readFile = function(path)
  fullReads[#fullReads + 1] = path
  return head['/temp/s/far_3_3_0_0.dds']
end
T.check(satmat.isSrgb(direct) and satmat.isSrgb(direct), 'binary path detects DX10 and caches the result')
T.check(#reads == 1 and reads[1] == 88 and closed == 1, 'reads exactly one DDS header and closes the file')
T.check(not satmat.isSrgb(fallback) and not satmat.isSrgb(fallback), 'keeps VFS fallback for unavailable binary access')
T.check(opens == 2 and #fullReads == 1 and fullReads[1] == fallback, 'only the unavailable path reads the full file')
io.open = oldOpen
readFile = nil

satmat.clearAll()
local readsUserPath = 0
FS.getUserPath = function() return 'D:/BeamNG user/current/' end
io.open = function(path, mode)
  T.check(path == 'D:/BeamNG user/current' .. direct and mode == 'rb', 'opens the real streamed texture path')
  return {
    read = function(_, count)
      readsUserPath = readsUserPath + count
      return head['/temp/s/far_3_2_0_0.dds']:sub(1, count)
    end,
    close = function() end,
  }
end
readFile = function() error('a readable DDS should never use the full-file VFS path') end
T.check(satmat.isSrgb(direct) and satmat.isSrgb(direct) and readsUserPath == 88,
  'the user-folder path reads an 88-byte header once without a Lua copy of the DDS')
io.open, readFile, FS.getUserPath = oldOpen, nil, nil
satmat.clearAll()

local savedLimit = satmat.IDLE_TEXTURES
local oldCreate = createObject
createObject = function(class)
  local object = oldCreate(class)
  object.setField = function(self, key, layer, value) self.fields[key .. '/' .. layer] = value end
  object.getField = function(self, key, layer) return self.fields[key .. '/' .. (layer or 0)] end
  return object
end
satmat.IDLE_TEXTURES = 1
local cold, recent, live = 'bngEarthFar_test_1', 'bngEarthFar_test_2', 'bngEarthFar_test_3'
local tex = '/temp/s/far_3_7_0_0.dds'
exists[tex], exists[satmat.maskOf(tex)] = true, true
for _, name in ipairs({cold, recent, live}) do
  T.check(satmat.create(name, tex, true) and satmat.ref(name, tex), 'creates and binds pooled material ' .. name)
end
local object = scenetree.findObject(cold)
satmat.unref(cold)
satmat.unref(recent)
T.check(satmat.hasDeletes() and satmat.deleteNext() and not satmat.hasDeletes(), 'parks the oldest idle pooled material')
T.check(satmat.count() == 3 and scenetree.findObject(cold) == object, 'keeps the engine material object and pooled name')
T.check(object:getField('colorMap') == '' and object:getField('baseColorMap') == '' and object:getField('opacityMap', 1) == '',
  'releases the cooled material’s imagery and road-mask bindings')
T.check(satmat.texture(cold) == nil and satmat.texture(recent) == tex and satmat.texture(live) == tex,
  'keeps the latest idle entry and never parks a referenced material')
T.check(satmat.ref(cold, tex) and satmat.texture(cold) == tex and object:getField('baseColorMap') == tex
  and object:getField('opacityMap', 1) == satmat.maskOf(tex), 'same-name and same-texture reuse restores every binding')

satmat.unref(cold)
T.check(satmat.hasDeletes(), 'releasing another material makes the earlier idle entry eligible')
satmat.ref(recent, tex)
T.check(not satmat.hasDeletes() and not satmat.deleteNext() and scenetree.findObject(recent):getField('baseColorMap') == tex,
  'reacquiring a queued material cancels cleanup before the governor runs it')
satmat.IDLE_TEXTURES = savedLimit
satmat.clearAll()
createObject = oldCreate

T.done('test_satmat_layer')
