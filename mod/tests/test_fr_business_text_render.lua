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
local failWrite = false
function vec3(x, y, z) return {x = x, y = y, z = z} end
FS = {
  directoryExists = function() return true end,
  fileExists = function(_, path) return files[path] ~= nil end,
  removeFile = function(_, path) files[path] = nil end,
}
function writeFile(path, value)
  if failWrite then return false end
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
local function live()
  local rows = {}
  for _, object in pairs(objects) do
    if type(object) == 'table' and object.kind == 'TSStatic' then rows[#rows + 1] = object end
  end
  return rows
end
local function drain()
  local steps = 0
  while renderer.hasWork() and steps < 16 do
    local before = renderer.stats()
    local ok = renderer.drainOne()
    local after = renderer.stats()
    T.check(ok and after.imports - before.imports + after.removals - before.removals == 1
      and #live() <= 8, 'each drain does one page operation and keeps the live-page cap')
    steps = steps + 1
  end
  T.check(not renderer.hasWork(), 'the bounded queue reaches its target')
end
local function show(signs)
  local before = #writes
  local ok = renderer.replace(signs)
  T.check(#writes == before, 'a replacement queues work without importing')
  drain()
  return ok
end
local boards, reversed = {}, {}
for i = 1, 12 do
  boards[i] = {id = tostring(i), category = 'cafe', language = 'fr', variant = 2,
    x = i * 5, y = 0, z = 3, dx = 1, dy = 0, width = 5, height = .75}
  reversed[13 - i] = boards[i]
end
T.check(show(boards) and #writes > 1, 'renderer loads several bounded batches')
local initial = #writes
T.check(show(reversed) and #writes == initial, 'nearest order changes alone do not reimport the scene')
boards[1].town = 'Suzé'
T.check(show(boards) and #writes == initial + 1, 'adding a locality reimports only the containing batch')
local value, path = writes[#writes][2], writes[#writes][1]
local board = nil
for _, object in pairs(objects) do
  if type(object) == 'table' and object.fields.shapeName == path then board = object end
end
T.check(value:find('bneFrBusinessSigns_ink', 1, true) and board and board.fields.collisionType == 'None',
  'accented subtitle uses the render-only sign mesh')
local oldCount = #writes
boards[1].awning = 1.40
T.check(show(boards) and #writes == oldCount + 1
  and writes[#writes][2]:find('bneFrBusinessSigns_cloth_cream', 1, true), 'sloped striped canvas stays in its sign batch')
local frontage = {id = 'awning', category = 'cafe', language = 'fr', variant = 2,
  x = 10, y = 20, z = 3, dx = 1, dy = 0, width = 5, height = .75, awning = 1.40, town = 'Suzé'}
T.check(show({frontage}), 'a fitted cafe has one shaped storefront mesh')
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
T.check(show({chemist}), 'a mapped pharmacy without curb clearance renders')
local flush = writes[#writes][2]
T.check(flush:find('bneFrBusinessSigns_led_case', 1, true)
  and flush:find('triangles material="bneFrBusinessSigns_led_green" count="10"', 1, true),
  'the flush sign has five outward-wave LED panels on one face')
chemist.pharmacyBlade = true
T.check(show({chemist}), 'clearance change refreshes its shape')
T.check(writes[#writes][2]:find('triangles material="bneFrBusinessSigns_led_green" count="20"', 1, true),
  'the projected blade has bright LED panels on both sides')

local original = live()[1]
local failureCount = renderer.stats().failures
failWrite = true
chemist.pharmacyBlade = nil
T.check(renderer.replace({chemist}) and live()[1] == original, 'queuing keeps the active pharmacy visible')
local ok, why = renderer.drainOne()
T.check(not ok and why:find('could not write sign mesh', 1, true) and live()[1] == original
  and renderer.stats().failures == failureCount + 1 and not renderer.hasWork(), 'a failed import keeps the active page')
failWrite = false
T.check(show({chemist}) and live()[1] ~= original and not objects[original.name], 'the same target can retry and swap')

local before = #writes
T.check(renderer.replace({frontage}) and renderer.replace({chemist}) and not renderer.hasWork(),
  'a newer snapshot can cancel a queued change')
renderer.drainOne()
T.check(#writes == before, 'a cancelled page is never imported')

renderer.clear()
local one, two = boards[1], boards[2]
local start = #writes
T.check(renderer.replace({one, two}) and renderer.drainOne(), 'the first page can drain before the next snapshot')
one.x = one.x + 2
T.check(renderer.replace({one, two}) and renderer.drainOne() and #writes == start + 2,
  'refreshed early pages leave one slot for the next page')
local servedTwo = false
for _, item in ipairs(live()) do servedTwo = servedTwo or item.position.x == two.x end
T.check(servedTwo, 'the other page is served even when the first one changes again')
local expectedX = one.x
one.x = one.x + 2
drain()
local snapshotted = false
for _, item in ipairs(live()) do snapshotted = snapshotted or item.position.x == expectedX end
T.check(snapshotted, 'the queued geometry remains the snapshot matching its key')

local oldPlan = text.plan
local letters = {width = 20, height = 10, rects = {}}
for i = 1, 360 do letters.rects[i] = cafe.rects[1] end
text.plan = function() return letters end
local dense = {}
for i = 1, 36 do
  dense[i] = {id = 'dense ' .. i, category = 'cafe', language = 'fr', variant = 1,
    x = i * 5, y = 0, z = 3, dx = 1, dy = 0, width = 5, height = .75, awning = 1.40}
end
T.check(show(dense) and #live() == 8, 'dense scenery stays within the eight-page cap')
text.plan = oldPlan
T.check(renderer.replace({}) and #live() == 8, 'an empty snapshot queues removals')
T.check(renderer.drainOne() and #live() == 7 and renderer.hasWork(), 'one update removes one obsolete page')
T.check(renderer.replace({frontage}) and renderer.hasWork(), 'queued removals accept the latest target')
before = #writes
renderer.clear()
T.check(renderer.drainOne() and #writes == before and not renderer.hasWork()
  and not next(files) and not objects.BeamNGFrBusinessSigns,
  'mission cleanup cancels pending imports and removes batch files and the scene group')

T.done('French storefront lettering and rendering')
