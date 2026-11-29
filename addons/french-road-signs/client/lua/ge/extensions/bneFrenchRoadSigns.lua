-- Optional photo-based sign props for reviewed sites on the BeamNG.Earth map.
local M = {}

local ROOT = '/art/shapes/bne_fr_d301_signs/'
local CATALOG = ROOT .. 'reviewed_placements.json'
local MATERIALS = ROOT .. 'main.materials.json'
local POLL_SECONDS = 0.25
local ENTER_M, EXIT_M = 410, 540
local MAX_SUPPORT_SPREAD_M = 0.80
local MIN_HEADROOM_M = 4.85
local RAY_RISE_M, RAY_LENGTH_M = 65, 220
local NORTH_SAMPLE_DEG = 0.0001

-- Coordinates are local to the installed DAE. Its sign face points toward -Y.
local MODELS = {
  d57_exit = { feet = { 0 }, clearance = 5.10, lanes = { -5.0, -3.85, -2.6 } },
  d941_exit = { feet = { 0 }, clearance = 5.10, lanes = { -5.2, -3.925, -2.6 } },
  d301_median = { feet = { 0 } },
  d301_roadside = { feet = { 0 } },
  calais_gantry = { feet = { -8.65, 8.65 }, footY = 0.10, clearance = 5.55,
    lanes = { -6.41, -2.43, 1.41, 5.39 } },
  bordeaux_gantry = { feet = { -8.70, 8.70 }, footY = 0.10, clearance = 5.57,
    lanes = { -7.32, -3.1, 1.12, 5.17 } },
  calais_gantry_wide = { feet = { -24.50, 14.75 }, footY = 0.10, clearance = 6.00, supportSpread = 1.80,
    lanes = { -16.90, -13.40, -7.52, -4.02, 4.02, 7.52 } },
  bordeaux_gantry_wide = { feet = { -25.75, 13.25 }, footY = 0.10, clearance = 6.02, supportSpread = 1.80,
    lanes = { -17.89, -14.39, -10.89, -5.25, -1.75, 1.75, 5.25 } },
  a5_distance = { feet = { -1.34, 1.34 }, footY = -0.091 },
  rain_speed_reminder = { feet = { -0.55, 0.55 }, footY = -0.091 },
  corridor_slow = { feet = { -0.495, 0.495 }, footY = -0.091 },
  corridor_move = { feet = { -0.495, 0.495 }, footY = -0.091 },
  corridor_change_lane = { feet = { -0.495, 0.495 }, footY = -0.091 },
}

local sites, frameLat, frameLon, legacyAnchor, geodesy
local live = {}
local untilPoll = 0

local function finite(value)
  return type(value) == 'number' and value == value and math.abs(value) < math.huge
end

local function fileExists(path)
  return FS and FS:fileExists(path)
end

local function remove(id)
  local entry = live[id]
  if not entry then return end
  local object = scenetree and scenetree.findObjectById(entry.objectId)
  if object then object:delete() end
  live[id] = nil
end

local function clear()
  for id in pairs(live) do remove(id) end
  frameLat, frameLon, legacyAnchor = nil, nil, nil
end

local function reset()
  clear()
  sites = nil
  untilPoll = 0
end

local function multiplayer()
  local network = rawget(_G, 'MPCoreNetwork')
  if type(network) ~= 'table' or type(network.isMPSession) ~= 'function' then return false end
  local ok, active = pcall(network.isMPSession)
  return ok and active == true
end

local function loadSites()
  if not fileExists(MATERIALS) or type(jsonReadFile) ~= 'function' then return end
  local ok, data = pcall(jsonReadFile, CATALOG)
  if not ok or type(data) ~= 'table' or type(data.placements) ~= 'table' then return end

  local list, seen = {}, {}
  for _, row in ipairs(data.placements) do
    local model = type(row) == 'table' and MODELS[row.shape]
    if model and type(row.id) == 'string' and row.id ~= '' and not seen[row.id]
        and finite(row.lat) and math.abs(row.lat) <= 90 and finite(row.lon) and math.abs(row.lon) <= 180
        and finite(row.bearing) then
      local path = ROOT .. 'bne_fr_d301_signs_' .. row.shape .. '.dae'
      local scaleX = row.scale_x or 1
      if finite(scaleX) and scaleX > 0 and fileExists(path) then
        local lanes = model.lanes
        if lanes and type(row.road_offsets_x_m) == 'table' and #row.road_offsets_x_m > 0 then
          local valid = true
          for _, offset in ipairs(row.road_offsets_x_m) do
            if not finite(offset) then valid = false; break end
          end
          if valid then lanes = row.road_offsets_x_m end
        end
        list[#list + 1] = { id = row.id, model = model, path = path, lat = row.lat, lon = row.lon,
          bearing = row.bearing, scaleX = scaleX, lanes = lanes }
        seen[row.id] = true
      end
    end
  end
  if #list > 0 then
    local loaded, result = pcall(loadJsonMaterialsFile, MATERIALS)
    if not loaded or result == false then return end
  end
  return list
end

local function groundZ(x, y, fromZ)
  local hit = castRayStatic(vec3(x, y, fromZ), vec3(0, 0, -1), RAY_LENGTH_M)
  if finite(hit) and hit >= 0 and hit < RAY_LENGTH_M then return fromZ - hit end
end

local function siteBase(site, x, y, angle, fromZ)
  local c, s = math.cos(angle), math.sin(angle)
  local function ground(localX, localY)
    localX = localX * site.scaleX
    return groundZ(x + c * localX + s * localY, y - s * localX + c * localY, fromZ)
  end

  local low, high = math.huge, -math.huge
  for _, footX in ipairs(site.model.feet) do
    local footY = site.model.footY or 0
    for _, offset in ipairs({ -0.12, 0, 0.12 }) do
      local z = ground(footX, footY + offset)
      if not z then return end
      low, high = math.min(low, z), math.max(high, z)
    end
  end
  if high - low > (site.model.supportSpread or MAX_SUPPORT_SPREAD_M) then return end

  if site.lanes then
    for _, laneX in ipairs(site.lanes) do
      local z = ground(laneX, -0.30)
      if not z or low + site.model.clearance - z < MIN_HEADROOM_M then return end
    end
  end
  return low
end

local function place(site, x, y, z, angle)
  local entry = live[site.id]
  local object = entry and scenetree.findObjectById(entry.objectId)
  if not object then
    object = createObject('TSStatic')
    if not object then return end
    object:setField('shapeName', 0, site.path)
    object:setField('collisionType', 0, 'None')
    object:setField('decalType', 0, 'None')
    object.canSave = false
    object:setScale(vec3(site.scaleX, 1, 1))
    object:setPosition(vec3(x, y, z))
    object:registerObject('')
    scenetree.MissionGroup:addObject(object)
    entry = { objectId = object:getID() }
    live[site.id] = entry
  end
  if entry.z == nil or math.abs(z - entry.z) > 0.025 then
    object:setPosRot(x, y, z, 0, 0, math.sin(angle / 2), math.cos(angle / 2))
    entry.z = z
  end
end

local function legacyToGame(lat, lon)
  return legacyAnchor:geodeticToWorld(lat, lon, 0)
end

local function siteAngle(site, toGame, x, y)
  -- The current frame's +Y points north at its origin. Sample the site's own meridian for true north there.
  local step = site.lat > 90 - NORTH_SAMPLE_DEG and -NORTH_SAMPLE_DEG or NORTH_SAMPLE_DEG
  local nx, ny = toGame(site.lat + step, site.lon)
  if finite(nx) and finite(ny) and (nx ~= x or ny ~= y) then
    return math.rad(site.bearing) + math.atan2((nx - x) / step, (ny - y) / step)
  end
end

function M.onUpdate(dtReal)
  untilPoll = untilPoll - (dtReal or 0)
  if untilPoll > 0 then return end
  untilPoll = POLL_SECONDS

  if not fileExists(CATALOG) then clear(); sites = nil; return end
  local api = rawget(_G, 'beamngEarth_api')
  if not (api and api.version() == 1 and api.inWorld() and api.ready()) or multiplayer()
      or not (scenetree and scenetree.MissionGroup and type(castRayStatic) == 'function') then
    clear()
    return
  end
  if type(api.rebasing) == 'function' and api.rebasing() then return end
  local pose = api.pose()
  if not (pose and finite(pose.x) and finite(pose.y) and finite(pose.z)
      and finite(pose.anchorLat) and finite(pose.anchorLon)) then
    clear()
    return
  end
  if frameLat ~= pose.anchorLat or frameLon ~= pose.anchorLon then
    clear()
    frameLat, frameLon = pose.anchorLat, pose.anchorLon
  end
  local toGame = api.toGame
  if type(toGame) ~= 'function' then
    -- Early v1 hosts predate the public transform.
    if not geodesy then
      local ok, module = pcall(require, 'beamngEarth/geodesy')
      if not ok then clear(); return end
      geodesy = module
    end
    legacyAnchor = legacyAnchor or geodesy.newAnchor(frameLat, frameLon)
    toGame = legacyToGame
  end
  if not sites then sites = loadSites() end
  if not sites then return end

  for _, site in ipairs(sites) do
    local x, y = toGame(site.lat, site.lon)
    local radius = live[site.id] and EXIT_M or ENTER_M
    local angle, z
    if finite(x) and finite(y) and (x - pose.x)^2 + (y - pose.y)^2 <= radius^2 then
      angle = siteAngle(site, toGame, x, y)
      if angle then z = siteBase(site, x, y, angle, pose.z + RAY_RISE_M) end
    end
    if z then place(site, x, y, z, angle) else remove(site.id) end
  end
end

function M.onBeamNGEarthWorldReady() untilPoll = 0 end

function M.onBeamNGEarthTeleported()
  clear()
  untilPoll = 0
end

M.onBeamNGEarthRebased = M.onBeamNGEarthTeleported
M.onClientEndMission = reset
M.onExtensionUnloaded = reset

return M
