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
  return {labels = {cafe = {'Original'}, pharmacy = {'Pharmacie'}}, shapes = {Original = cafe, Pharmacie = cafe}}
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
local oldCount = #writes
boards[1].awning = 1.40
T.check(renderer.replace(boards) and #writes == oldCount + 1
  and writes[#writes][2]:find('bneFrBusinessSigns_cloth_cream', 1, true), 'sloped striped canvas stays in its sign batch')
local frontage = {id = 'awning', category = 'cafe', language = 'fr', variant = 2,
  x = 10, y = 20, z = 3, dx = 1, dy = 0, width = 5, height = .75, awning = 1.40, town = 'Suzé'}
T.check(renderer.replace({frontage}), 'a fitted cafe has one shaped storefront mesh')
local canvas = writes[#writes][2]
T.check(canvas:find('triangles material="bneFrBusinessSigns_fascia_brass" count="16"', 1, true)
  and canvas:find('triangles material="bneFrBusinessSigns_cloth_cream" count="32"', 1, true)
  and canvas:find('triangles material="bneFrBusinessSigns_cloth_frame" count="22"', 1, true),
  'eight beveled edging sections, curved striped cloth and mounted struts share the same render shape')
local coordinates = canvas:match('id="position%-data" count="%d+">([^<]+)')
local low, deepest, rear, left, right = math.huge, 0, 0, 0, 0
local heights = {}
for x, y, z in coordinates:gmatch('(%S+) (%S+) (%S+)') do
  x, y, z = tonumber(x), tonumber(y), tonumber(z)
  low, deepest, rear, left, right = math.min(low, z), math.min(deepest, y), math.max(rear, y), math.min(left, x), math.max(right, x)
  heights[#heights + 1] = z
end
T.check(low == -.54 and deepest == -1.40 and rear >= .035 and left == -2.5 and right == 2.5,
  'the whole storefront remains within the measured span and overhang while the back reaches the wall')
local inkIndices = canvas:match('triangles material="bneFrBusinessSigns_ink"[^>]*>.-<p>([^<]+)')
local inkBottom = math.huge
for index in inkIndices:gmatch('(%d+) %d+') do
  inkBottom = math.min(inkBottom, heights[tonumber(index) + 1])
end
T.check(inkBottom > -.205 and inkBottom < -.1, 'locality lettering fits above the rear canvas mount')
local chemist = {id = 'pharmacy', category = 'pharmacy', language = 'fr', variant = 1,
  x = 0, y = 0, z = 3, dx = 1, dy = 0, width = 3.5, height = .75}
T.check(renderer.replace({chemist}), 'a mapped pharmacy without curb clearance renders')
local flush = writes[#writes][2]
T.check(flush:find('bneFrBusinessSigns_led_case', 1, true)
  and flush:find('triangles material="bneFrBusinessSigns_led_green" count="10"', 1, true),
  'the flush sign has five outward-wave LED panels on one face')
chemist.pharmacyBlade = true
T.check(renderer.replace({chemist}), 'clearance change refreshes its shape')
T.check(writes[#writes][2]:find('triangles material="bneFrBusinessSigns_led_green" count="20"', 1, true),
  'the projected blade has bright LED panels on both sides')
renderer.clear()
T.check(not next(files) and not objects.BeamNGFrBusinessSigns, 'mission cleanup removes all batch files and the scene group')

T.done('French storefront lettering and rendering')
