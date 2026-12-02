-- Static decoration, streamed as small render-only shapes. ProceduralMesh also
-- contributes to the global collision tree, even after disableCollision().
local text = require('beamngEarth/frBusinessSigns/text')
local version = require('beamngEarth/frBusinessSigns/version')

local M = {}
local VERSION_KEY = version:gsub('[^%w]', '_')
local FOLDER = '/temp/beamngFrBusinessSigns_' .. VERSION_KEY .. '/'
local GROUP = 'BeamNGFrBusinessSigns'
local MATERIAL_FILE = '/art/frBusinessSigns/main.materials.json'
local MATERIAL = 'bneFrBusinessSigns_'
local DEPTH = 0.045
local LETTER_LIFT = 0.003
local MAX_QUADS = 2048
local MAX_BATCHES = 8
local BUCKETS = 4
local MAX_LETTER_QUADS = 384
local boardColors = {
  bakery = 'brick', cafe = 'brick', restaurant = 'brick', fast_food = 'brick',
  pharmacy = 'green', convenience = 'green', hospital = 'green',
  bar = 'wine', pub = 'wine',
  supermarket = 'blue', police = 'blue',
}
local ink = MATERIAL .. 'ink'
local active, written = {}, {}
local lastKey, activeOverflow
local nextWarning = 0

local function pathFor(bank, batch)
  return FOLDER .. string.format('boards_%d_%d', bank, batch)
end

local function nameFor(bank, batch)
  return string.format('BeamNGFrBusinessSignsBoard_%s_%d_%d', VERSION_KEY, bank, batch)
end

local function remove(path)
  if FS and FS:fileExists(path) then FS:removeFile(path) end
end

local function removeCache(base)
  remove(base .. '.cdae')
  -- BeamNG also writes its compiled shape in temp/<lowercase VFS path>.
  remove('/temp' .. base:lower() .. '.cdae')
end

local function warn(message)
  local now = os.time()
  if log and now >= nextWarning then
    nextWarning = now + 30
    log('W', 'frBusinessSigns', tostring(message))
  end
end

function M.clear()
  local group = scenetree and scenetree.findObject(GROUP)
  if group then group:delete() end
  active, lastKey, activeOverflow = {}, nil, false
  for i in pairs(written) do
    for bank = 1, 2 do
      local base = pathFor(bank, i)
      remove(base .. '.dae')
      removeCache(base)
    end
  end
  written = {}
end

local function sceneGroup()
  local group = scenetree.findObject(GROUP)
  if group then return group end
  group = createObject('SimGroup')
  group.canSave = false
  group:registerObject(GROUP)
  scenetree.MissionGroup:addObject(group)
  return group
end

local function point(batch, sign, u, z, depth)
  return {
    sign.x - batch.x + sign.dx * u + sign.dy * depth,
    sign.y - batch.y + sign.dy * u - sign.dx * depth,
    sign.z - batch.z + z,
  }
end

local function quad(batch, material, a, b, c, d)
  local i = #batch.positions
  for _, p in ipairs({a, b, c, d}) do
    batch.positions[#batch.positions + 1] = string.format('%.4f %.4f %.4f', p[1], p[2], p[3])
  end
  local stream = batch.triangles[material]
  if not stream then
    stream = {}
    batch.triangles[material] = stream
    batch.materials[#batch.materials + 1] = material
  end
  -- COLLADA uses counter-clockwise faces and indexes a shared, four-vertex UV square.
  stream[#stream + 1] = string.format('%d 0 %d 1 %d 2 %d 0 %d 2 %d 3', i, i+1, i+2, i, i+2, i+3)
end

local function rectangle(batch, sign, material, left, bottom, right, top, depth)
  quad(batch, material, point(batch, sign, left, bottom, depth), point(batch, sign, right, bottom, depth),
       point(batch, sign, right, top, depth), point(batch, sign, left, top, depth))
end

local function printLine(batch, sign, lettering, scale, height)
  local centerX, centerY = lettering.width / 2, lettering.height / 2
  for _, p in ipairs(lettering.rects) do
    rectangle(batch, sign, ink, (p[1] - centerX) * scale, (centerY - p[4]) * scale + height,
              (p[3] - centerX) * scale, (centerY - p[2]) * scale + height, DEPTH + LETTER_LIFT)
  end
end

local function panel(batch, sign, lettering, subtitle, subtitleScale)
  local w, h = sign.width * 0.5, sign.height * 0.5
  local color = MATERIAL .. (boardColors[sign.category] or 'slate')
  local a = point(batch, sign, -w, -h, DEPTH)
  local b = point(batch, sign, w, -h, DEPTH)
  local c = point(batch, sign, w, h, DEPTH)
  local d = point(batch, sign, -w, h, DEPTH)
  local e = point(batch, sign, -w, -h, 0)
  local f = point(batch, sign, w, -h, 0)
  local g = point(batch, sign, w, h, 0)
  local j = point(batch, sign, -w, h, 0)
  quad(batch, color, a, b, c, d)
  quad(batch, color, e, f, b, a)
  quad(batch, color, b, f, g, c)
  quad(batch, color, d, c, g, j)
  quad(batch, color, e, a, d, j)

  local scale = math.min(sign.width * 0.87 / lettering.width, sign.height * (subtitle and 0.47 or 0.69) / lettering.height)
  printLine(batch, sign, lettering, scale, subtitle and sign.height * 0.15 or 0.)
  if subtitle then
    printLine(batch, sign, subtitle, subtitleScale, -sign.height * 0.22)
  end
end

local document = [[<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><created>2000-01-01T00:00:00Z</created><modified>2000-01-01T00:00:00Z</modified><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
<library_effects>%s</library_effects>
<library_materials>%s</library_materials>
<library_geometries><geometry id="sign-geometry" name="FrBusinessSigns"><mesh>
<source id="positions"><float_array id="position-data" count="%d">%s</float_array>
<technique_common><accessor source="#position-data" count="%d" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
<source id="uvs"><float_array id="uv-data" count="8">0 0 1 0 1 1 0 1</float_array>
<technique_common><accessor source="#uv-data" count="4" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
<vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
%s
</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="scene"><node id="FrBusinessSigns" name="FrBusinessSigns"><instance_geometry url="#sign-geometry"><bind_material><technique_common>%s</technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
]]

local function encodeDae(batch)
  local effects, materials, triangles, instances = {}, {}, {}, {}
  for i, name in ipairs(batch.materials) do
    effects[i] = string.format('<effect id="%s-effect"><profile_COMMON><technique sid="common"><lambert><diffuse><color>0.45 0.45 0.45 1</color></diffuse></lambert></technique></profile_COMMON></effect>', name)
    materials[i] = string.format('<material id="%s" name="%s"><instance_effect url="#%s-effect"/></material>', name, name, name)
    local stream = batch.triangles[name]
    triangles[i] = string.format('<triangles material="%s" count="%d"><input semantic="VERTEX" source="#vertices" offset="0"/><input semantic="TEXCOORD" source="#uvs" offset="1" set="0"/><p>%s</p></triangles>',
                                 name, #stream * 2, table.concat(stream, ' '))
    instances[i] = string.format('<instance_material symbol="%s" target="#%s"/>', name, name)
  end
  return string.format(document, table.concat(effects), table.concat(materials), #batch.positions * 3,
                       table.concat(batch.positions, ' '), #batch.positions, table.concat(triangles), table.concat(instances))
end

local function newBatch(sign)
  return {x = sign.x, y = sign.y, z = sign.z, positions = {}, triangles = {}, materials = {}}
end

local function signKey(sign)
  local coords = string.format('%.3f %.3f %.3f %.6f %.6f %.3f %.3f',
                               sign.x, sign.y, sign.z, sign.dx, sign.dy, sign.width, sign.height)
  return table.concat({tostring(sign.id), sign.category or '', sign.language or '', sign.variant or 1,
    sign.town or '', coords}, '\0')
end

local function bucketOf(id)
  local hash = 0
  for i = 1, #id do hash = (hash * 33 + id:byte(i)) % 65521 end
  return hash % BUCKETS + 1
end

local function batchEntries(signs)
  local entries = {}
  for _, sign in ipairs(signs) do
    local lettering = text.plan(sign.category, sign.language, sign.variant)
    if lettering and lettering.width > 0 and lettering.height > 0 and #lettering.rects <= MAX_LETTER_QUADS then
      local subtitle = sign.town and text.subtitle(sign.town)
      local subtitleScale = subtitle and math.min(sign.width * 0.81 / subtitle.width, sign.height * 0.24 / subtitle.height)
      if subtitleScale and subtitleScale * subtitle.height < 0.105 then subtitle = nil end
      entries[#entries + 1] = {key = signKey(sign), sign = sign, lettering = lettering, subtitle = subtitle,
        subtitleScale = subtitleScale, quads = 5 + #lettering.rects + (subtitle and #subtitle.rects or 0),
        bucket = bucketOf(tostring(sign.id))}
    end
  end
  return entries
end

local function byKey(a, b) return a.key < b.key end

local function pagesFor(entries)
  local batches, buckets, counts, overflow = {}, {}, {}, false
  for _, entry in ipairs(entries) do
    local bucket = entry.bucket
    local page = buckets[bucket]
    if not page or page.quads + entry.quads > MAX_QUADS then
      page = nil
      if #batches < MAX_BATCHES then
        local n = (counts[bucket] or 0) + 1
        page = {id = (bucket - 1) * MAX_BATCHES + n, entries = {}, quads = 0}
        buckets[bucket], counts[bucket] = page, n
        batches[#batches + 1] = page
      end
    end
    if page then
      page.entries[#page.entries + 1] = entry
      page.quads = page.quads + entry.quads
    else
      overflow = true
    end
  end
  for _, page in ipairs(batches) do
    table.sort(page.entries, byKey)
    local keys = {}
    for i, entry in ipairs(page.entries) do keys[i] = entry.key end
    page.key = table.concat(keys, '\n')
  end
  return batches, overflow
end

local function batchesFor(signs)
  local nearFirst = batchEntries(signs)
  local ordered = {}
  for i, entry in ipairs(nearFirst) do ordered[i] = entry end
  table.sort(ordered, byKey)
  local batches, overflow = pagesFor(ordered)
  -- Movement changes the order in which a POI is seen, but batches can stay stable unless the cap really binds.
  if overflow then batches = pagesFor(nearFirst) end
  return batches, overflow
end

local function render(batch, bank, index, group, new)
  local base = pathFor(bank, index)
  local path = base .. '.dae'
  local name = nameFor(bank, index)
  written[index] = true
  remove(path)
  removeCache(base)
  if writeFile(path, encodeDae(batch)) == false or not FS:fileExists(path) then
    error('could not write sign mesh ' .. path)
  end
  local obj = createObject('TSStatic')
  new[#new + 1] = obj
  obj:setField('shapeName', 0, path)
  obj:setField('collisionType', 0, 'None')
  obj:setField('decalType', 0, 'None')
  obj:setField('dynamic', 0, 'true')
  obj.canSave = false
  obj:setPosition(vec3(batch.x, batch.y, batch.z))
  if obj:registerObject(name) == false or not scenetree.findObject(name) then
    error('could not register sign mesh ' .. path)
  end
  group:addObject(obj)
  return obj
end

local function keyFor(signs, nearFirst)
  local fields = {}
  for i, sign in ipairs(signs) do fields[i] = signKey(sign) end
  -- Distance ordering changes as the player moves. Only the order of a list
  -- that can overflow the batches affects which signs are shown.
  if not nearFirst then table.sort(fields) end
  return table.concat(fields, '\n')
end

-- Signs arrive nearest-first. A full batch is capped and unchanged placements skip importing.
function M.replace(signs)
  if #signs == 0 then
    if lastKey or scenetree and scenetree.findObject(GROUP) then M.clear() end
    return true
  end
  if not scenetree or not scenetree.MissionGroup then return false end
  if next(active) and not scenetree.findObject(GROUP) then
    active, lastKey, activeOverflow = {}, nil, false
  end
  local ready, why = text.ready(signs[1].language)
  if not ready then
    warn(why)
    return false, why
  end
  local key = keyFor(signs, activeOverflow)
  if key == lastKey then return true end
  local new, current, overflow = {}, {}, false
  -- Only change batches whose contents changed. Keep all old meshes until import succeeds.
  local ok, failure = pcall(function()
    local batches
    batches, overflow = batchesFor(signs)
    if #batches == 0 then error('no sign lettering could be built') end
    if not FS:directoryExists(FOLDER) then FS:directoryCreate(FOLDER, true) end
    if not scenetree.findObject(ink) then
      loadJsonMaterialsFile(MATERIAL_FILE)
      if not scenetree.findObject(ink) then error('could not load sign materials ' .. MATERIAL_FILE) end
    end
    local group = sceneGroup()
    for _, page in ipairs(batches) do
      local old = active[page.id]
      if old and old.key == page.key then
        current[page.id] = old
      else
        local batch = newBatch(page.entries[1].sign)
        for _, entry in ipairs(page.entries) do
          panel(batch, entry.sign, entry.lettering, entry.subtitle, entry.subtitleScale)
        end
        local bank = old and old.bank == 1 and 2 or 1
        current[page.id] = {key = page.key, bank = bank, object = render(batch, bank, page.id, group, new)}
      end
    end
  end)
  if not ok then
    for _, obj in ipairs(new) do pcall(obj.delete, obj) end
    warn(failure)
    return false, failure
  end
  for i, old in pairs(active) do
    if current[i] ~= old then old.object:delete() end
  end
  active, lastKey, activeOverflow = current, overflow ~= activeOverflow and keyFor(signs, overflow) or key, overflow
  return true
end

return M
