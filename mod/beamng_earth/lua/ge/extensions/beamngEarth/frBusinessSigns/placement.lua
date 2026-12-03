local M = {}

local EDGE_CLEARANCE = 0.35
local TENANT_GAP = 0.35
local DUPLICATE_PIN_DISTANCE = 0.75
local MIN_WIDTH = 1.65
local MAX_SIGNS = 36
local MAX_PER_BUILDING = 6
local MAX_PROBES = 512
local MAX_PROBES_PER_PLACE = 54
local WALL_TOLERANCE = 1.25
local PANEL_FLATNESS = 0.018
local PANEL_HEIGHT = 0.75
local WALL_START = 3.5
local FOOTPRINT_MATCH_M = 0.23
local FACE_BIN_M = 2
local DRAWN_SEAT_M = 0.035
local EMPTY = {}
local awningVenue = {
  bar = true, bakery = true, cafe = true, convenience = true, fast_food = true,
  pub = true, restaurant = true, shop = true,
}

-- Stock near road tiles start adding building colliders at 320 m from the car.
M.MAX_DISTANCE = 300

local excluded = {
  bridge_pier = true, bridge_structure = true, carport = true, garage = true, garages = true,
  parking = true, roof = true, shed = true, ship = true, shelter = true, silo = true, storage_tank = true,
}

local function finite(n)
  return type(n) == 'number' and n == n and n ~= math.huge and n ~= -math.huge
end

local function clamp(n, lo, hi)
  return math.max(lo, math.min(n, hi))
end

local function squared(x, y)
  return x * x + y * y
end

local function contains(building, x, y)
  if x < building.minX or x > building.maxX or y < building.minY or y > building.maxY then return false end
  local inside = false
  local points = building.points
  local a = points[#points]
  for _, b in ipairs(points) do
    if (a.y > y) ~= (b.y > y) and x < a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y) then
      inside = not inside
    end
    a = b
  end
  return inside
end

local function footprints(api, rows, alt)
  local buildings = {}
  for i, row in ipairs(rows) do
    if type(row.outline) == 'table' and not excluded[row.class] then
      local points, valid = {}, true
      local minX, minY, maxX, maxY = math.huge, math.huge, -math.huge, -math.huge
      for _, p in ipairs(row.outline) do
        local lat, lon = type(p) == 'table' and p[1], type(p) == 'table' and p[2]
        if not (finite(lat) and finite(lon)) then valid = false break end
        local x, y = api.toGame(lat, lon, alt)
        if not (finite(x) and finite(y)) then valid = false break end
        local prev = points[#points]
        if not prev or squared(x - prev.x, y - prev.y) > 0.0001 then
          points[#points + 1] = { x = x, y = y }
          minX, minY = math.min(minX, x), math.min(minY, y)
          maxX, maxY = math.max(maxX, x), math.max(maxY, y)
        end
      end
      local first, last = points[1], points[#points]
      if #points > 1 and squared(first.x - last.x, first.y - last.y) <= 0.0001 then points[#points] = nil end
      if valid and #points >= 3 then
        local twiceArea = 0
        local a = points[#points]
        for _, b in ipairs(points) do
          twiceArea = twiceArea + (a.x - minX) * (b.y - minY) - (b.x - minX) * (a.y - minY)
          a = b
        end
        if math.abs(twiceArea) >= 8 then
          if twiceArea < 0 then
            for p = 1, math.floor(#points / 2) do
              local q = #points + 1 - p
              points[p], points[q] = points[q], points[p]
            end
          end
          buildings[#buildings + 1] = {
            id = tostring(row.id or i), area = math.abs(twiceArea) / 2, points = points,
            minX = minX, minY = minY, maxX = maxX, maxY = maxY,
          }
        end
      end
    end
  end
  return buildings
end

local function closestRoad(nodes, wall, x, y, z)
  if not nodes then return end
  local n1, n2 = map.findClosestRoad(vec3(x + wall.nx * 1.5, y + wall.ny * 1.5, z))
  local a, b = nodes[n1], nodes[n2]
  if not (a and b and a.pos and b.pos and finite(a.pos.z) and finite(b.pos.z)) then return end
  local link = (a.links and a.links[n2]) or (b.links and b.links[n1])
  if not link or (finite(link.drivability) and link.drivability <= 0) then return end
  local dx, dy = b.pos.x - a.pos.x, b.pos.y - a.pos.y
  local length2 = squared(dx, dy)
  if length2 < 0.01 then return end
  local t = clamp(((x - a.pos.x) * dx + (y - a.pos.y) * dy) / length2, 0, 1)
  local rx, ry = a.pos.x + t * dx - x, a.pos.y + t * dy - y
  local distance = math.sqrt(squared(rx, ry))
  if distance > 42 or rx * wall.nx + ry * wall.ny < math.max(0.25, distance * 0.22) then return end
  local roadZ = a.pos.z + t * (b.pos.z - a.pos.z)
  if not finite(roadZ) or math.abs(z - roadZ) > 35 then return end
  local tangent = math.abs((dx * wall.dx + dy * wall.dy) / math.sqrt(length2))
  return distance + 4 * (1 - tangent), roadZ
end

local function facades(building, place, nodes, z)
  local walls, points = {}, building.points
  for i, a in ipairs(points) do
    local b = points[i % #points + 1]
    local length = math.sqrt(squared(b.x - a.x, b.y - a.y))
    if length >= MIN_WIDTH + 2 * EDGE_CLEARANCE then
      local dx, dy = (b.x - a.x) / length, (b.y - a.y) / length
      local along = clamp((place.x - a.x) * dx + (place.y - a.y) * dy, 0, length)
      local x, y = a.x + along * dx, a.y + along * dy
      local wall = { index = i, a = a, dx = dx, dy = dy, nx = dy, ny = -dx, length = length, along = along }
      local road, roadZ = closestRoad(nodes, wall, x, y, z)
      wall.score = (road or 50) + 0.7 * math.sqrt(squared(place.x - x, place.y - y))
      wall.roadZ = roadZ
      walls[#walls + 1] = wall
    end
  end
  table.sort(walls, function(a, b)
    if a.score == b.score then return a.index < b.index end
    return a.score < b.score
  end)
  return walls
end

local function freeSlots(occupied, wall, desiredWidth)
  local candidates = {}
  local start = EDGE_CLEARANCE
  local function consider(last)
    local width = math.min(desiredWidth, last - start)
    if width >= MIN_WIDTH then
      local center = clamp(wall.along, start + width / 2, last - width / 2)
      candidates[#candidates + 1] = { center = center, width = width }
    end
  end
  for _, slot in ipairs(occupied) do
    consider(slot.first - TENANT_GAP)
    start = slot.last + TENANT_GAP
  end
  consider(wall.length - EDGE_CLEARANCE)
  table.sort(candidates, function(a, b) return math.abs(a.center - wall.along) < math.abs(b.center - wall.along) end)
  return candidates
end

local function clearApproach(buildings, host, wall, x, y, width)
  for _, position in ipairs({ -width / 2, 0, width / 2 }) do
    for _, out in ipairs({ 0.22, 1.4, WALL_START }) do
      local px, py = x + wall.dx * position + wall.nx * out, y + wall.dy * position + wall.ny * out
      for _, other in ipairs(buildings) do
        if (other ~= host or out > 0.22) and contains(other, px, py) then return false end
      end
    end
  end
  return true
end

local function indexFacades(prepared, drawn)
  -- Only the row indices are cached. Read the current face, bounds and clearance
  -- from the live manifest on every fit, even when a bin's membership stays the same.
  local minima = prepared.faceMinima
  if minima and #minima == #drawn then
    local same = true
    for i, row in ipairs(drawn) do
      if minima[i] ~= (finite(row[6]) and row[6] or false) then
        same = false
        break
      end
    end
    if same then return prepared.faceBins end
  end
  local bins = {}
  minima = {}
  for i, row in ipairs(drawn) do
    local x = finite(row[6]) and row[6] or false
    minima[i] = x
    if x then
      local k = math.floor(x / FACE_BIN_M)
      local bin = bins[k]
      if not bin then bin = {}; bins[k] = bin end
      bin[#bin + 1] = i
    end
  end
  prepared.faceMinima, prepared.faceBins, prepared.faceAxes = minima, bins, {}
  return bins
end

local function hostFacades(host, drawn, bins, axes)
  local walls = {}
  local first = math.floor((host.minX - FOOTPRINT_MATCH_M) / FACE_BIN_M)
  local last = math.floor((host.minX + FOOTPRINT_MATCH_M) / FACE_BIN_M)
  for k = first, last do
    for _, i in ipairs(bins[k] or EMPTY) do
      local row = drawn[i]
      if math.abs(row[6] - host.minX) <= FOOTPRINT_MATCH_M and math.abs(row[7] - host.minY) <= FOOTPRINT_MATCH_M
          and math.abs(row[8] - host.maxX) <= FOOTPRINT_MATCH_M and math.abs(row[9] - host.maxY) <= FOOTPRINT_MATCH_M then
        local wall = axes[i]
        local x, y = row[1], row[2]
        local x1, y1 = row[3], row[4]
        if not wall or wall.a.x ~= x or wall.a.y ~= y or wall.x1 ~= x1 or wall.y1 ~= y1 then
          local dx, dy = x1 - x, y1 - y
          local length = math.sqrt(squared(dx, dy))
          wall = nil
          if length >= MIN_WIDTH + 2 * EDGE_CLEARANCE then
            dx, dy = dx / length, dy / length
            wall = {index = -i, a = {x = x, y = y}, x1 = x1, y1 = y1, dx = dx, dy = dy, nx = dy, ny = -dx, length = length}
          end
          axes[i] = wall
        end
        if wall then
          wall.overhang, wall.drawnZ = finite(row[10]) and row[10] or nil, row[5]
          walls[#walls + 1] = wall
        end
      end
    end
  end
  return walls
end

local function faceOrder(walls, place)
  for _, wall in ipairs(walls) do
    local x, y = place.x - wall.a.x, place.y - wall.a.y
    wall.along = clamp(x * wall.dx + y * wall.dy, 0, wall.length)
    wall.score = squared(x - wall.along * wall.dx, y - wall.along * wall.dy)
  end
  table.sort(walls, function(a, b)
    if a.score ~= b.score then return a.score < b.score end
    if a.a.x ~= b.a.x then return a.a.x < b.a.x end
    if a.a.y ~= b.a.y then return a.a.y < b.a.y end
    if a.dx ~= b.dx then return a.dx < b.dx end
    if a.dy ~= b.dy then return a.dy < b.dy end
    if a.length ~= b.length then return a.length < b.length end
    return a.index < b.index
  end)
end

local function confirmWall(ray, wall, x, y, z, width)
  local function hit(along, up)
    local dist = ray(x + wall.dx * along + WALL_START * wall.nx,
                     y + wall.dy * along + WALL_START * wall.ny, z + up,
                     -wall.nx, -wall.ny, 0, WALL_START + WALL_TOLERANCE + 0.01)
    if dist and math.abs(WALL_START - dist) <= WALL_TOLERANCE then return WALL_START - dist end
  end

  local half = width / 2
  local center = hit(0, 0)
  if not center then return end
  local left, right = hit(-half, 0), hit(half, 0)
  if not (left and right) then return end
  local middle = (left + right) / 2
  local slope = (right - left) / width
  if math.abs(center - middle) > PANEL_FLATNESS or math.abs(slope) > 0.18 then return end
  local outside = math.max(center - middle, 0)
  -- Wall hits have to agree across both rows of the panel. A fence, open door or overhang often hits only one.
  for _, up in ipairs({ -PANEL_HEIGHT / 2, PANEL_HEIGHT / 2 }) do
    for _, along in ipairs({ -half, 0, half }) do
      local measured = hit(along, up)
      local expected = middle + along * slope
      if not measured or math.abs(measured - expected) > PANEL_FLATNESS then return end
      outside = math.max(outside, measured - expected)
    end
  end
  local norm = math.sqrt(1 + slope * slope)
  local dx, dy = (wall.dx + slope * wall.nx) / norm, (wall.dy + slope * wall.ny) / norm
  local seat = middle + outside + 0.008
  return x + wall.nx * seat, y + wall.ny * seat, dx, dy
end

local function panel(ray, host, buildings, wall, slot, place, z)
  local x = wall.a.x + wall.dx * slot.center
  local y = wall.a.y + wall.dy * slot.center
  if not clearApproach(buildings, host, wall, x, y, slot.width) then return end
  if wall.drawnZ then
    local depth = wall.overhang
    return {id = place.id, category = place.category, variant = place.variant, x = x + wall.nx * DRAWN_SEAT_M,
      y = y + wall.ny * DRAWN_SEAT_M, z = wall.drawnZ, dx = wall.dx, dy = wall.dy,
      width = slot.width, height = PANEL_HEIGHT, town = place.town,
      awning = depth and slot.width >= 2.7 and awningVenue[place.category] and depth or nil,
      pharmacyBlade = depth and depth >= 1.05 and place.category == 'pharmacy' or nil}
  end
  local reference = wall.roadZ or z
  local high = reference + 38
  local ground = ray(x + wall.nx * 2.25, y + wall.ny * 2.25, high, 0, 0, -1, 93)
  if not ground then return end
  ground = high - ground
  if wall.roadZ and (ground > wall.roadZ + 6 or ground < wall.roadZ - 8) then return end
  for _, above in ipairs({ 3.15, 2.55 }) do
    local height = ground + above
    local sx, sy, dx, dy = confirmWall(ray, wall, x, y, height, slot.width)
    if sx then
      return {
        id = place.id, category = place.category, variant = place.variant, x = sx, y = sy, z = height, dx = dx, dy = dy,
        width = slot.width, height = PANEL_HEIGHT, town = place.town,
      }
    end
  end
end

local function isDuplicatePin(pins, place)
  for _, pin in ipairs(pins) do
    if pin.category == place.category
        and squared(place.x - pin.x, place.y - pin.y) <= DUPLICATE_PIN_DISTANCE * DUPLICATE_PIN_DISTANCE then
      return true
    end
  end
  return false
end

-- Every fit in the same snapshot shares one transform of the POIs and outlines.
-- The caller drops this snapshot when the anchor or source rows change.
function M.prepare(api, places, rows, pose, labels)
  local candidates = {}
  for _, p in ipairs(places or {}) do
    local variant = p.variant or 1
    local variants = labels[p.category]
    local label = type(variants) == 'table' and variants[variant]
    if p.id and type(label) == 'string' and label:match('%S') and finite(p.lat) and finite(p.lon) then
      local x, y = api.toGame(p.lat, p.lon, pose.alt)
      if finite(x) and finite(y) then
        local characters = #(label:gsub('[\128-\191]', ''))
        candidates[#candidates + 1] = { id = tostring(p.id), category = p.category, variant = variant,
                                       x = x, y = y, width = clamp(0.30 * characters + 0.8, 2.2, 7.5), town = p.town }
      end
    end
  end
  return {candidates = candidates, buildings = #candidates > 0 and footprints(api, rows or {}, pose.alt) or {}}
end

local function hostOf(place, buildings)
  if place.host ~= nil then return place.host end
  local host
  for _, building in ipairs(buildings) do
    if contains(building, place.x, place.y) and (not host or building.area < host.area
        or (building.area == host.area and building.id < host.id)) then host = building end
  end
  place.host = host or false
  return host
end

local function nearest(a, b)
  if a.distance2 == b.distance2 then return a.id < b.id end
  return a.distance2 < b.distance2
end

-- On verified multi-tenant frontage, POI identity determines who claims a shared
-- slot first. A car moving between two shops should never swap their signs.
local function stableFrontages(prepared, candidates, buildings, drawn)
  local bins, faces, first = indexFacades(prepared, drawn), {}, {}
  local grouped = false
  for i, place in ipairs(candidates) do
    local host = hostOf(place, buildings)
    place.frontOrder = i
    if host then
      local walls = faces[host]
      if not walls then
        walls = hostFacades(host, drawn, bins, prepared.faceAxes)
        faces[host] = walls
      end
      if #walls > 0 then
        if first[host] then
          place.frontOrder = first[host]
          grouped = true
        else
          first[host] = i
        end
      end
    end
  end
  if grouped then
    table.sort(candidates, function(a, b)
      if a.frontOrder == b.frontOrder then return a.id < b.id end
      return a.frontOrder < b.frontOrder
    end)
  end
  return faces, grouped
end

-- Return the panel back center and a unit tangent which points right when viewed from outside.
function M.place(api, places, rows, pose, labels, prepared, drawn)
  local signs = {}
  drawn = drawn or EMPTY
  local static = type(castRayStatic) == 'function' and vec3
  if not (api and type(api.toGame) == 'function' and (static or #drawn > 0)
          and pose and finite(pose.x) and finite(pose.y) and finite(pose.z) and type(labels) == 'table') then return signs end
  prepared = prepared or M.prepare(api, places, rows, pose, labels)
  local buildings, candidates = prepared.buildings, {}
  local rangeSquared = M.MAX_DISTANCE * M.MAX_DISTANCE
  for _, place in ipairs(prepared.candidates) do
    local distance2 = squared(place.x - pose.x, place.y - pose.y)
    if distance2 <= rangeSquared then
      place.distance2 = distance2
      candidates[#candidates + 1] = place
    end
  end
  if #candidates == 0 then return signs end
  table.sort(candidates, nearest)
  local frontages, grouped = EMPTY, false
  if #drawn > 0 then
    frontages, grouped = stableFrontages(prepared, candidates, buildings, drawn)
  else
    prepared.faceMinima, prepared.faceBins, prepared.faceAxes = nil, nil, nil
  end
  local haveGraph = static and map and type(map.getMap) == 'function' and type(map.findClosestRoad) == 'function'
  local triedGraph, nodes = false, nil
  local probes, probeLimit = 0, MAX_PROBES
  local function ray(x, y, z, dx, dy, dz, reach)
    if probes >= probeLimit then return end
    probes = probes + 1
    local distance = castRayStatic(vec3(x, y, z), vec3(dx, dy, dz), reach)
    if finite(distance) and distance > 0.001 and distance < reach then return distance end
  end

  local seen, reservations = {}, {}
  for _, place in ipairs(candidates) do
    if #signs >= MAX_SIGNS or (probes >= MAX_PROBES and #drawn == 0) then break end
    local host = hostOf(place, buildings)
    local held = host and reservations[host]
    if host and not seen[place.id] and (not held or #held.pins < MAX_PER_BUILDING and not isDuplicatePin(held.pins, place)) then
      if not held then
        held = {slots = {}, pins = {}}
        reservations[host] = held
      end
      probeLimit = math.min(MAX_PROBES, probes + MAX_PROBES_PER_PLACE)
      local sign
      local walls = frontages[host] or EMPTY
      if #walls > 0 then
        faceOrder(walls, place)
      elseif static and probes < MAX_PROBES then
        if haveGraph and not triedGraph then
          local graph = map.getMap()
          nodes, triedGraph = graph and graph.nodes, true
        end
        walls = facades(host, place, nodes, pose.z)
      end
      for _, wall in ipairs(walls) do
        local slots = held.slots[wall.index] or {}
        for _, slot in ipairs(freeSlots(slots, wall, place.width)) do
          if not wall.drawnZ and probes >= probeLimit then break end
          sign = panel(ray, host, buildings, wall, slot, place, pose.z)
          if sign then
            slots[#slots + 1] = { first = slot.center - slot.width / 2, last = slot.center + slot.width / 2 }
            table.sort(slots, function(a, b) return a.first < b.first end)
            held.slots[wall.index] = slots
            signs[#signs + 1] = sign
            if grouped then sign.distance2 = place.distance2 end
            held.pins[#held.pins + 1], seen[place.id] = place, true
            break
          end
        end
        if sign or (not wall.drawnZ and probes >= probeLimit) then break end
      end
    end
  end
  if grouped then table.sort(signs, nearest) end
  return signs
end

return M
