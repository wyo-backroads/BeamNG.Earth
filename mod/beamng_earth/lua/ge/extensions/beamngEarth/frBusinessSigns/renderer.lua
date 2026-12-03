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
local FASCIA_QUADS = 19
local AWNING_FITTING_QUADS = 13
local boardColors = {
  bakery = 'brick', cafe = 'brick', restaurant = 'brick', fast_food = 'brick',
  pharmacy = 'green', convenience = 'green', hospital = 'green',
  bar = 'wine', pub = 'wine',
  supermarket = 'blue', police = 'blue',
}
local framedFrontage = {
  bakery = true, bar = true, cafe = true, convenience = true,
  pharmacy = true, pub = true, restaurant = true, shop = true,
}
local ink = MATERIAL .. 'ink'
local active, written = {}, {}
local lastKey, activeOverflow, pending
local lastPage = 0
local imports, removals, failures = 0, 0, 0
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
  if group then
    group:delete()
    for _ in pairs(active) do removals = removals + 1 end
  end
  active, lastKey, activeOverflow, pending, lastPage = {}, nil, false, nil, 0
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

local function quad(batch, material, a, b, c, d, uv)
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
  if uv then
    stream[#stream + 1] = string.format('%d %d %d %d %d %d %d %d %d %d %d %d',
      i, uv[1], i+1, uv[2], i+2, uv[3], i, uv[1], i+2, uv[3], i+3, uv[4])
  else
    stream[#stream + 1] = string.format('%d 0 %d 1 %d 2 %d 0 %d 2 %d 3', i, i+1, i+2, i, i+2, i+3)
  end
end

local function rectangle(batch, sign, material, left, bottom, right, top, depth)
  quad(batch, material, point(batch, sign, left, bottom, depth), point(batch, sign, right, bottom, depth),
       point(batch, sign, right, top, depth), point(batch, sign, left, top, depth))
end

local function printLine(batch, sign, lettering, scale, height, shift)
  local centerX, centerY = lettering.width / 2 - shift / scale, lettering.height / 2
  for _, p in ipairs(lettering.rects) do
    rectangle(batch, sign, ink, (p[1] - centerX) * scale, (centerY - p[4]) * scale + height,
              (p[3] - centerX) * scale, (centerY - p[2]) * scale + height, DEPTH + LETTER_LIFT)
  end
end

local function canvasStyle(sign)
  local scalloped = sign.category == 'cafe' or sign.category == 'bakery'
  local striped = scalloped or (sign.variant or 1) % 3 == 1
  return striped and 9 or 1, scalloped
end

local function awning(batch, sign)
  local half, depth = (sign.width - .04) / 2, sign.awning
  local color = boardColors[sign.category]
  local cloth = MATERIAL .. (color == 'brick' and 'cloth_rust' or color == 'green' and 'cloth_green' or 'cloth_wine')
  local n, scalloped = canvasStyle(sign)
  local trim = MATERIAL .. 'cloth_frame'
  local mount, middle, outer, tip = -.21, -.338, -.435, -.54
  local crease, rail = depth * .52, depth - .024
  local function p(u, z, d) return point(batch, sign, u, z, d) end
  for i = 1, n do
    local a, b = half * (2 * (i - 1) / n - 1), half * (2 * i / n - 1)
    local material = i % 2 == 0 and MATERIAL .. 'cloth_cream' or cloth
    quad(batch, material, p(a, mount, -.02), p(a, middle, crease), p(b, middle, crease), p(b, mount, -.02))
    quad(batch, material, p(a, middle, crease), p(a, outer, depth), p(b, outer, depth), p(b, middle, crease))
    if scalloped then
      local inset = (b - a) * .22
      rectangle(batch, sign, material, a, tip + .026, b, outer, depth)
      quad(batch, material, p(a + inset, tip, depth), p(b - inset, tip, depth),
           p(b, tip + .026, depth), p(a, tip + .026, depth))
    else
      rectangle(batch, sign, material, a, tip + .012, b, outer, depth)
    end
  end
  rectangle(batch, sign, trim, -half, mount - .033, half, mount + .025, .027)
  rectangle(batch, sign, trim, -half, outer - .032, half, outer - .009, rail)
  quad(batch, trim, p(-half, outer - .032, rail - .027), p(half, outer - .032, rail - .027),
       p(half, outer - .032, rail), p(-half, outer - .032, rail))
  for _, side in ipairs({-1, 1}) do
    local u = side * (half - .105)
    local left, right = u - .017, u + .017
    local base = mount - .155
    rectangle(batch, sign, trim, u - .038, base - .051, u + .038, base + .051, .018)
    for _, edge in ipairs({left, right}) do
      quad(batch, trim, p(edge, base - .018, -.037), p(edge, outer - .033, rail),
           p(edge, outer - .006, rail), p(edge, base + .018, -.037))
    end
    quad(batch, trim, p(left, base - .018, -.037), p(right, base - .018, -.037),
         p(right, outer - .033, rail), p(left, outer - .033, rail))
    local edge = side * half
    quad(batch, cloth, p(edge, mount, -.02), p(edge, middle, crease),
         p(edge, outer, depth), p(edge, mount - .128, -.02))
  end
end

local function framedFascia(batch, sign, w, h, color)
  local edge = MATERIAL .. 'fascia_brass'
  local function outline(x, y, c)
    return {{-x+c,-y}, {x-c,-y}, {x,-y+c}, {x,y-c},
      {x-c,y}, {-x+c,y}, {-x,y-c}, {-x,-y+c}}
  end
  local rim, face = outline(w, h, .048), outline(w - .022, h - .022, .033)
  local function at(pair, d) return point(batch, sign, pair[1], pair[2], d) end
  for i, a in ipairs(rim) do
    local j = i % #rim + 1
    local b = rim[j]
    quad(batch, color, at(a, -.036), at(b, -.036), at(b, .026), at(a, .026))
    quad(batch, edge, at(a, .026), at(b, .026), at(face[j], DEPTH), at(face[i], DEPTH))
  end
  local x, y = face[3][1], face[3][2]
  rectangle(batch, sign, color, -x, y, x, -y, DEPTH)
  quad(batch, color, at(face[1], DEPTH), at(face[2], DEPTH), at(face[3], DEPTH), at(face[8], DEPTH))
  quad(batch, color, at(face[7], DEPTH), at(face[4], DEPTH), at(face[5], DEPTH), at(face[6], DEPTH))
end

-- Five panels form the front and back of a cross. Each arm maps the LED wave outward.
local CROSS_PANELS = {
  {-1, -0.34, -0.34, 0.34, {1, 0, 3, 2}},
  {-0.34, -0.34, 0.34, 0.34},
  {0.34, -0.34, 1, 0.34},
  {-0.34, -1, 0.34, -0.34, {1, 2, 3, 0}},
  {-0.34, 0.34, 0.34, 1, {3, 0, 1, 2}},
}
local CROSS_EDGE = {
  {-1, -.34}, {-.34, -.34}, {-.34, -1}, {.34, -1}, {.34, -.34}, {1, -.34},
  {1, .34}, {.34, .34}, {.34, 1}, {-.34, 1}, {-.34, .34}, {-1, .34},
}
local function pharmacyCross(batch, sign)
  local blade = sign.pharmacyBlade
  local edge = blade and sign.width * .5 - .21 or .43 - sign.width * .5
  local radius, lift = blade and .42 or .28, blade and .16 or 0
  local half = blade and .055 or .019
  local box, leds = MATERIAL .. 'led_case', MATERIAL .. 'led_green'
  local function p(u, z, d)
    if blade then return point(batch, sign, edge - d, z * radius + lift, .51 + u * radius) end
    return point(batch, sign, edge + u * radius, z * radius, DEPTH + half + d + .005)
  end
  for i, a in ipairs(CROSS_EDGE) do
    local b = CROSS_EDGE[i % #CROSS_EDGE + 1]
    quad(batch, box, p(a[1], a[2], -half), p(b[1], b[2], -half), p(b[1], b[2], half), p(a[1], a[2], half))
  end
  for _, a in ipairs(CROSS_PANELS) do
    local l, b, r, t, uv = a[1], a[2], a[3], a[4], a[5]
    local pad = .045
    quad(batch, box, p(l, b, half), p(r, b, half), p(r, t, half), p(l, t, half))
    quad(batch, leds, p(l + pad, b + pad, half + .003), p(r - pad, b + pad, half + .003),
         p(r - pad, t - pad, half + .003), p(l + pad, t - pad, half + .003), uv)
    if blade then
      quad(batch, box, p(r, b, -half), p(l, b, -half), p(l, t, -half), p(r, t, -half))
      quad(batch, leds, p(r - pad, b + pad, -half - .003), p(l + pad, b + pad, -half - .003),
           p(l + pad, t - pad, -half - .003), p(r - pad, t - pad, -half - .003), uv)
    end
  end
  if blade then
    -- The short blade bracket meets the building and sits behind the case.
    local u, z = edge - .040, lift
    quad(batch, box, point(batch, sign, u, z - .045, -.025), point(batch, sign, u, z - .045, .19),
         point(batch, sign, u, z + .045, .19), point(batch, sign, u, z + .045, -.025))
  end
end

local function panel(batch, sign, lettering, subtitle, subtitleScale)
  local w, h = sign.width * 0.5, sign.height * 0.5
  local color = MATERIAL .. (boardColors[sign.category] or 'slate')
  if framedFrontage[sign.category] then
    framedFascia(batch, sign, w, h, color)
  else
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
  end

  local badge = sign.category == 'pharmacy' and not sign.pharmacyBlade
  local scale = math.min((sign.width * 0.87 - (badge and .74 or 0)) / lettering.width,
    sign.height * (subtitle and 0.47 or 0.69) / lettering.height)
  local shift = badge and .36 or 0
  printLine(batch, sign, lettering, scale, subtitle and sign.height * (sign.awning and .20 or .15) or 0., shift)
  if subtitle then
    -- Keep the commune name above the canvas when a canopy joins the fascia.
    printLine(batch, sign, subtitle, subtitleScale, -sign.height * (sign.awning and .155 or .22), shift)
  end
  if sign.awning then awning(batch, sign) end
  if sign.category == 'pharmacy' then pharmacyCross(batch, sign) end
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
    sign.awning or 0, sign.pharmacyBlade and 'blade' or '',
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
      local badge = sign.category == 'pharmacy' and not sign.pharmacyBlade
      local subtitleScale = subtitle and math.min((sign.width * 0.81 - (badge and .74 or 0)) / subtitle.width,
        sign.height * (sign.awning and .19 or .24) / subtitle.height)
      if subtitleScale and subtitleScale * subtitle.height < 0.105 then subtitle = nil end
      local decorationQuads = 0
      if sign.awning then
        local strips, scalloped = canvasStyle(sign)
        decorationQuads = AWNING_FITTING_QUADS + strips * (scalloped and 4 or 3)
      elseif sign.category == 'pharmacy' then
        decorationQuads = sign.pharmacyBlade and 33 or 22
      end
      local saved = {}
      for key, value in pairs(sign) do saved[key] = value end
      entries[#entries + 1] = {key = signKey(sign), sign = saved, lettering = lettering, subtitle = subtitle,
        subtitleScale = subtitleScale, quads = (framedFrontage[sign.category] and FASCIA_QUADS or 5)
          + #lettering.rects + (subtitle and #subtitle.rects or 0) + decorationQuads,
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

local function nextPage()
  local first
  for _, page in ipairs(pending.pages) do
    local old = active[page.id]
    if not old or old.key ~= page.key then
      if page.id > lastPage then return page end
      first = first or page
    end
  end
  return first
end

local function obsolete()
  local first
  for id in pairs(active) do
    if not pending.wanted[id] and (not first or id < first) then first = id end
  end
  return first
end

local function finishIfIdle()
  if not nextPage() and not obsolete() then
    lastKey, activeOverflow = pending.key, pending.overflow
    pending = nil
  end
end

local function failed(why)
  pending = nil
  failures = failures + 1
  why = tostring(why or 'storefront sign update failed')
  warn(why)
  return false, why
end

-- Capture the latest placements. The governor drains their changed pages on later frames.
function M.replace(signs)
  if #signs > 0 then
    if not scenetree or not scenetree.MissionGroup then return failed('sign scene is not ready') end
    if next(active) and not scenetree.findObject(GROUP) then active, lastKey = {}, nil end
    local ready, why = text.ready(signs[1].language)
    if not ready then return failed(why) end
  end
  local nearFirst = activeOverflow
  if pending then nearFirst = pending.overflow end
  local key = keyFor(signs, nearFirst)
  if pending and key == pending.key then return true end
  if key == lastKey then
    pending = nil
    return true
  end
  local ok, pages, overflow = pcall(batchesFor, signs)
  if not ok or (#pages == 0 and #signs > 0) then
    return failed(not ok and pages or 'no sign lettering could be built')
  end
  table.sort(pages, function(a, b) return a.id < b.id end)
  local wanted = {}
  for _, page in ipairs(pages) do wanted[page.id] = true end
  pending = {key = overflow ~= nearFirst and keyFor(signs, overflow) or key, overflow = overflow,
    pages = pages, wanted = wanted}
  finishIfIdle()
  return true
end

function M.hasWork() return pending ~= nil end

-- Import or remove one page. A successful import replaces its old object in the same update.
function M.drainOne()
  if not pending then return true end
  if not scenetree or not scenetree.MissionGroup then return failed('sign scene is not ready') end
  if next(active) and not scenetree.findObject(GROUP) then active, lastKey = {}, nil end
  local page = nextPage()
  if not page then
    local id = obsolete()
    if id then
      local obj = active[id].object
      local ok, why = pcall(obj.delete, obj)
      if not ok then return failed(why) end
      active[id], lastKey = nil, nil
      removals = removals + 1
    end
    finishIfIdle()
    return true
  end

  local id, old = page.id, active[page.id]
  local retire = old and id
  if not old then
    local count = 0
    for _ in pairs(active) do count = count + 1 end
    if count >= MAX_BATCHES then retire = obsolete() end
  end
  local new, object = {}, nil
  local bank = old and old.bank == 1 and 2 or 1
  local ok, failure = pcall(function()
    if not FS:directoryExists(FOLDER) then FS:directoryCreate(FOLDER, true) end
    if not scenetree.findObject(ink) then
      loadJsonMaterialsFile(MATERIAL_FILE)
      if not scenetree.findObject(ink) then error('could not load sign materials ' .. MATERIAL_FILE) end
    end
    local batch = newBatch(page.entries[1].sign)
    for _, entry in ipairs(page.entries) do
      panel(batch, entry.sign, entry.lettering, entry.subtitle, entry.subtitleScale)
    end
    object = render(batch, bank, id, sceneGroup(), new)
    if retire then active[retire].object:delete() end
  end)
  if not ok then
    for _, obj in ipairs(new) do pcall(obj.delete, obj) end
    return failed(failure)
  end
  if retire then active[retire] = nil end
  active[id], lastKey, lastPage = {key = page.key, bank = bank, object = object}, nil, id
  imports = imports + 1
  finishIfIdle()
  return true
end

function M.stats()
  return {imports = imports, removals = removals, failures = failures, pending = M.hasWork()}
end

return M
