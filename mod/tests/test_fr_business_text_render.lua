-- Extended names and locality lettering reuse unaffected render-only batches.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')

local glyph = {10, {0, -10, 8, 0}}
local cafe = {width = 20, height = 10, rects = {{0, 0, 20, 10}}}
local glyphs = {['É'] = glyph, ['é'] = glyph, t = glyph, a = glyph, p = glyph, e = glyph, S = glyph, u = glyph, z = glyph}
jsonReadFile = function(path)
  if path:match('fr%-expanded%.json$') then
    return {format = 1, labels = {cafe = {'Étape'}}, glyphs = glyphs}
  end
  return {labels = {cafe = {'Original'}}, shapes = {Original = cafe}}
end

local text = require('beamngEarth/frBusinessSigns/text')
local names = require('beamngEarth/frBusinessSigns/names')
local labels = text.labels('fr')
T.check(labels.cafe[1] == 'Original' and labels.cafe[2] == 'Étape', 'letters extend original stable indices')
T.check(text.plan('cafe', 'fr', 1) == cafe, 'the original shaped lettering remains unchanged')
local first = text.plan('cafe', 'fr', 2)
T.check(first == text.plan('cafe', 'fr', 2) and first.width > 0 and #first.rects == 5,
  'new accented name is shaped and cached')
T.check(text.subtitle('Suzé') and not text.subtitle('☃'), 'supported French spelling works and unknown glyphs omit subtitles')
local memory = names.new()
local options = {{id = 'a', category = 'cafe', lat = 46, lon = 3}, {id = 'b', category = 'cafe', lat = 46.0001, lon = 3}}
names.assign(options, memory, labels)
local choice = options[1].variant
T.check(choice ~= options[2].variant, 'nearby shops of the same kind choose distinct labels')
names.assign({options[2], options[1]}, memory, labels)
T.check(options[1].variant == choice, 'reverse response order keeps established names')

local files, objects, writes = {}, {}, {}
function vec3(x, y, z) return {x = x, y = y, z = z} end
FS = {
  directoryExists = function() return true end,
  fileExists = function(_, path) return files[path] ~= nil end,
  removeFile = function(_, path) files[path] = nil end,
}
function writeFile(path, value)
  writes[#writes + 1] = {path, value}
  files[path] = value
  return true
end
function createObject(kind)
  local object = {kind = kind, fields = {}, children = {}}
  function object:registerObject(name) self.name = name; objects[name] = self; return true end
  function object:addObject(child) self.children[#self.children + 1] = child end
  function object:delete()
    objects[self.name] = nil
    for _, child in ipairs(self.children) do child:delete() end
  end
  function object:setPosition(position) self.position = position end
  function object:setField(name, _, value) self.fields[name] = value end
  return object
end
scenetree = {MissionGroup = createObject('MissionGroup'), findObject = function(name) return objects[name] end}
function loadJsonMaterialsFile(path)
  T.check(path == '/art/frBusinessSigns/main.materials.json', 'storefront materials stay in their own namespace')
  objects.bneFrBusinessSigns_ink = true
end

local renderer = require('beamngEarth/frBusinessSigns/renderer')
local boards, reversed = {}, {}
for i = 1, 12 do
  boards[i] = {id = tostring(i), category = 'cafe', language = 'fr', variant = 2,
    x = i * 5, y = 0, z = 3, dx = 1, dy = 0, width = 5, height = .75}
  reversed[13 - i] = boards[i]
end
T.check(renderer.replace(boards) and #writes > 1, 'renderer loads several bounded batches')
local initial = #writes
T.check(renderer.replace(reversed) and #writes == initial, 'nearest order changes alone do not reimport the scene')
boards[1].town = 'Suzé'
T.check(renderer.replace(boards) and #writes == initial + 1, 'adding a locality reimports only the containing batch')
local value, path = writes[#writes][2], writes[#writes][1]
local board = nil
for _, object in pairs(objects) do
  if type(object) == 'table' and object.fields.shapeName == path then board = object end
end
T.check(value:find('bneFrBusinessSigns_ink', 1, true) and board and board.fields.collisionType == 'None',
  'accented subtitle uses the render-only sign mesh')
renderer.clear()
T.check(not next(files) and not objects.BeamNGFrBusinessSigns, 'mission cleanup removes all batch files and the scene group')

T.done('French storefront lettering and rendering')
