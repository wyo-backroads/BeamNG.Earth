-- Combined roads + Forest lifetime test. Simulate the client side of commitTeleport and
-- server tile messages. The production tile queues run with a stub engine and simulated clock.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
local S = dofile(dir .. '/stubs.lua')
local live, made, removed, forests, peak = {}, 0, 0, 0, 0
local handles = setmetatable({}, { __mode = 'k' })
local spawn = createObject
createObject = function(class)
  local o = spawn(class)
  if class == 'TSStatic' then handles[o] = true end
  if class == 'SimGroup' then
    -- Generic stubs keep a child history even after delete. Detach the child here
    -- so the weak handle check measures retention by the streaming modules.
    local attach = o.addObject
    function o:addObject(child)
      attach(self, child)
      local destroy = child.delete
      function child:delete()
        local list = o.children
        for i, c in ipairs(list) do
          if c == self then table.remove(list, i); break end
        end
        destroy(self)
      end
    end
  end
  if class == 'Forest' then
    forests = forests + 1
    local data = {}
    function data:createNewItem(d, m)
      local item = { owner = o, fields = d.fields, p = vec3(m.p), basis = m.basis }
      live[item], handles[item] = true, true
      made = made + 1
      peak = math.max(peak, made - removed)
      return item
    end
    function data:removeItem(item)
      T.check(live[item] and item.owner == o, 'each item removed once from its owner')
      live[item], removed = nil, removed + 1
    end
    function o:getData() return data end
  end
  return o
end
worldEditorCppApi = { createObject = createObject }
Sim = { getDataBlockSet = function() return { addObject = function() end } end }
MatrixF = function()
  return { setFromEuler = function(m) m.basis = false end, setColumn = function(m) m.basis = true end,
           setPosition = function(m, p) m.p = vec3(p) end }
end
loadJsonMaterialsFile = function() end
readFile = function() end
local ms, car = 0, vec3(20, 0, 0)
getPlayerVehicle = function()
  return { getPosition = function() return car end, getVelocity = function() return vec3(0, 0, 0) end }
end
hptimer = function()
  local last = ms
  return { stopAndReset = function() local dt = ms - last; last = ms; return dt end }
end

local geodesy = require('beamngEarth/geodesy')
local geotile = require('beamngEarth/geotile')
local trees = require('beamngEarth/trees')
local roads = require('beamngEarth/roads')
roads.setGeo(true)
roads.setSession('fr-stream')
local blocked = false
local gov = { try = function() return not blocked end, isHeavyFrame = function() return blocked end,
  charge = function() end, chargeMotion = function() end }
local aid, anchor = 0, nil
local maxRoadWork, maxLayers, maxResume, constrained = 0, 0, 0, false
local function step(frames)
  for _ = 1, frames do
    ms = ms + 1000 / 60
    maxRoadWork = math.max(maxRoadWork, roads.queued() + roads.status().deleting)
    maxLayers = math.max(maxLayers, trees.status().tiles)
    local edits = made + removed
    roads.update(gov, aid, car, nil, anchor)
    trees.update(aid, car, nil, blocked and 0 or 4)
    if constrained then
      local delta = made + removed - edits
      maxResume = math.max(maxResume, delta)
      if blocked then T.check(delta == 0, 'heavy frame skips Forest edits') end
    end
  end
end

local props = { 'fr_yard_iso20', 'fr_yard_iso40', 'fr_yard_forklift', 'fr_yard_reels', 'fr_yard_totes',
  'fr_yard_freight', 'fr_farm_tractor', 'fr_farm_square_bales', 'fr_produce_crates', 'fr_baguette_display',
  'fr_j11', 'fr_wheelie_dumpster_blue', 'fr_fountain_round', 'cemetery_grave_slab' }
local barriers = { 'guardrail_fr_anchor_start', 'guardrail_eu_a_white_run', 'guardrail_fr_anchor_end' }
local visualOnly = { fr_produce_crates = true, fr_baguette_display = true, fr_j11 = true }
local function packet(groups, guard)
  local items = {}
  for i, group in ipairs(groups) do
    local h = trees.CATALOG[group][1][2]
    local row = { i - 1, i * 4 - 16, guard and 40 or -10, 0, 0, 1, h, 0 }
    if guard then
      for _, b in ipairs({ trees.tiltBasis(0, 2, 0) }) do row[#row + 1] = b end
    end
    items[i] = row
  end
  return { groups = groups, items = items, stride = guard and 17 or 8 }
end
local function message(lat, lon, show)
  local x, y = geotile.tileOf(lat, lon)
  local frame = { geotile.centre(17, x, y) }
  local key = geotile.key(x, y)
  local data = { frame = frame, props = packet(props), guardrails = packet(barriers, true) }
  -- Abandoned-only outputs after server filtering. Off omits the visual AND the lean collider.
  if show then
    data.rail = { shape = '/' .. key .. '_rail.cdae', pos = { 0, 0, 0 } }
    data.railcol = { shape = '/' .. key .. '_railcol.cdae', pos = { 0, 0, 0 } }
    data.colliders = { railcol = { { -1, -1, -1, 1, 1, 3 } } }
  end
  return { anchorId = aid, key = key, h = key .. tostring(show), data = data }
end
local function settled(msg)
  step(120)
  local rs, ts = roads.status(), trees.status()
  T.check(rs.tiles == 1 and rs.guardrailForestTiles == 1 and rs.guardrailForestRows == #barriers,
    'one live geotile with one guardrail layer')
  T.check(rs.deleting == 0 and roads.queued() == 0 and not rs.error, 'road queues drained ' .. tostring(rs.error))
  T.check(ts.tiles == 2 and ts.errors == 0 and ts.pending == 0 and trees.hasGeo('g' .. msg.key)
    and trees.hasGeo('p' .. msg.key), 'only the new Forest layers survive')
  T.check(ts.items == #props + #barriers and ts.items == made - removed and ts.items == trees.countItems(),
    'Forest accounting matches engine ' .. ts.items .. ' vs ' .. (made - removed))
  local seen = {}
  for it in pairs(live) do
    local g = it.fields.shapeFile:match('/bne_(.-)%.dae$')
    T.check(g and not seen[g] and math.abs(it.p.x) < 60 and math.abs(it.p.y) < 60
      and (not it.owner.pos or it.owner.pos:length() < 1), 'unique local item ' .. tostring(g))
    if g then
      seen[g] = true
      T.check(it.basis == trees.isBarrier(g) and it.fields.collidable == (visualOnly[g] and '0' or '1'),
        'basis and collision policy for ' .. g)
    end
  end
  for _, list in ipairs({props, barriers}) do
    for _, g in ipairs(list) do T.check(seen[g], 'received ' .. g) end
  end
  local draw, col = 0, 0
  for _, o in pairs(S.objects) do
    if o.class == 'TSStatic' then
      local shape = o.fields.shapeName
      T.check(shape:find(msg.key, 1, true) and o.pos:length() < 1, 'rail belongs to destination')
      if shape:find('_railcol') and o.fields.collisionType == 'Collision Mesh' then col = col + 1
      elseif shape:find('_rail%.') and o.fields.collisionType == 'None' then draw = draw + 1
      else T.check(false, 'unexpected static ' .. shape) end
    end
  end
  T.check(draw == (msg.data.rail and 1 or 0) and draw == col, 'visibility and collision agree')
end

-- Artificial data only. Anchor positions give a mix of hundreds of kilometres between
-- successive frames and exact returns to a previously used tile key.
local stops = { {48.86, 2.35}, {43.30, 5.37}, {48.39, -4.49}, {48.58, 7.75}, {43.60, 1.44} }
local function arrive(i)
  local stop = stops[(i - 1) % #stops + 1]
  aid = aid + 1
  local msg = message(stop[1], stop[2], i % 2 == 1)
  anchor = geodesy.newAnchor(unpack(msg.data.frame))
  trees.reanchor(anchor)
  roads.replace(anchor, aid)
  T.check(roads.onTile(msg, aid, anchor), 'accepted destination')
  return msg
end
local last, jumps = nil, 60
for i = 1, jumps + 1 do
  local msg = arrive(i)
  if last then
    step(3) -- new rows can arrive before the old key is dropped
    roads.onDrop(last)
  end
  settled(msg)
  local before = made
  T.check(roads.onTile(msg, aid, anchor), 'duplicate delivery')
  step(6)
  T.check(before == made and roads.queued() == 0, 'same hash keeps rows')
  -- Simulate a prefetched neighbour abandoned before the next import pass.
  local queued = message(msg.data.frame[1] + .003, msg.data.frame[2], true)
  T.check(queued.key ~= msg.key and roads.onTile(queued, aid, anchor), 'prefetch')
  roads.onDrop(queued)
  last = msg
end
local steadyMade, steadyPeak, steadyForests = made, peak, forests
T.check(steadyMade == (jumps + 1) * (#props + #barriers), 'each destination populated once')
T.check(steadyPeak <= 2 * (#props + #barriers) and steadyForests <= 4 + trees.POOL_SPARE_DRIVE,
  'two populated layers per overlapping destination and bounded pool')

-- Disconnect and subsequent hello. Replay both unchanged content and changed
-- abandoned-only outputs at one key. The server sends a different hash after a filter change.
local changes, reconnects = 0, 0
for cycle = 1, 3 do
  for _, show in ipairs({ true, false, true }) do
    trees.clear()
    T.check(not next(live), 'connection closed with no live rows')
    roads.setSession('fr-stream-' .. cycle .. '-' .. reconnects)
    roads.newSession()
    aid = 1
    local msg = message(stops[1][1], stops[1][2], show)
    if msg.h ~= last.h then changes = changes + 1 end
    reconnects = reconnects + 1
    T.check(msg.key == last.key and roads.onTile(msg, aid, anchor), 'restart at same key')
    settled(msg)
    last = msg
  end
end

-- Heavy frames can queue several destinations before the next import. Force the
-- Forest retirement budget down to three edits per pass and resume during a jump.
local bursts, hops, normalBudget = 12, 5, trees.PER_FRAME
trees.PER_FRAME, constrained = 1, true
for burst = 1, bursts do
  for hop = 1, hops do
    local msg = arrive(1 + (burst - 1) * hops + hop)
    roads.onDrop(last)
    last = msg
    blocked = hop <= 3
    step(blocked and 1 or 3)
  end
  settled(last)
end
T.check(maxResume > 0 and maxResume <= trees.PER_FRAME * trees.EVERY_N, 'respects constrained item budget')
trees.PER_FRAME, constrained = normalBudget, false
roads.onDrop(last)
step(120)
T.check(not next(live) and made == removed and trees.status().tiles == 0, 'all rows retired')
T.check(roads.status().tiles == 0 and roads.status().deleting == 0 and roads.queued() == 0, 'no pending roads')
for _, o in pairs(S.objects) do T.check(o.class ~= 'TSStatic', 'no static left after drop') end
local statics = S.calls.createObject_TSStatic
T.check(statics and statics > 0 and statics == S.calls.delete_TSStatic, 'balanced TSStatic lifetime')
collectgarbage('collect')
collectgarbage('collect')
T.check(next(handles) == nil, 'no strong Lua references to retired Forest items or static objects')
T.check(forests <= steadyForests + trees.POOL_SPARE_DRIVE, 'pooled Forest reuse under load')
print(string.format('steady jumps=%d made=%d peak=%d forests=%d', jumps, steadyMade, steadyPeak, steadyForests))
print(string.format('reconnects=%d filter changes=%d rapid jumps=%d max constrained edits=%d',
  reconnects, changes, bursts * hops, maxResume))
print(string.format('TSStatic created=%d deleted=%d', statics, S.calls.delete_TSStatic))
print(string.format('total made=%d removed=%d peak=%d forests=%d max road work=%d max layers=%d',
  made, removed, peak, forests, maxRoadWork, maxLayers))
T.done('test_fr_streaming')
