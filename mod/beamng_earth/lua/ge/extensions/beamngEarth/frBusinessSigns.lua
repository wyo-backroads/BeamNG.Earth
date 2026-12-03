local M = {}

local names = require('beamngEarth/frBusinessSigns/names')
local places = require('beamngEarth/frBusinessSigns/places')
local placement = require('beamngEarth/frBusinessSigns/placement')
local renderer = require('beamngEarth/frBusinessSigns/renderer')
local text = require('beamngEarth/frBusinessSigns/text')
local version = require('beamngEarth/frBusinessSigns/version')

local COUNTRY, LANGUAGE = 'FR', 'fr'
local POLL_SECONDS = 0.5
local QUERY_MIN_SECONDS = 6
local QUERY_RETRY_SECONDS = 18
local QUERY_REFRESH_SECONDS = 45
local QUERY_DISTANCE = 75
local QUERY_RADIUS = 500
local QUERY_LEAD = 90
local QUERY_LEAD_MIN_SPEED = 3
local QUERY_PENDING_DISTANCE = QUERY_RADIUS - placement.MAX_DISTANCE
local QUERY_PENDING_TIMEOUT = 155 -- API v1 times out its own callbacks after 150 seconds.
local PLACEMENT_SECONDS = 4
local PLACEMENT_SETTLE_SECONDS = 1.5
local PLACEMENT_DISTANCE = 25

local clock, nextPoll, nextQuery = 0, 0, 0
local anchorLat, anchorLon
local request, response, previousResponse, lastPlacement, shown
local variantMemory = names.new()
local prepared, preparedLabels, sceneDirty, nearGeometryDirty
local enabled = false
local townSubtitle = false
local apiReason = 'waiting for BeamNG.Earth'
local placedCount = 0
local rendererResult, rendererError

local function clearResult()
  response, previousResponse, lastPlacement = nil, nil, nil
  prepared, preparedLabels, sceneDirty, nearGeometryDirty = nil, nil, nil, nil
  renderer.clear()
  shown = nil
  placedCount, rendererResult, rendererError = 0, nil, nil
end

local function reset()
  request, anchorLat, anchorLon = nil, nil, nil
  nextPoll, nextQuery = clock, clock
  clearResult()
end

local function distanceSquared(pose, point)
  local dx, dy = pose.x - point.x, pose.y - point.y
  return dx * dx + dy * dy
end

local function queryCenter(api, pose)
  local east, north = pose.ve or 0, pose.vn or 0
  local speed = math.sqrt(east * east + north * north)
  if speed >= QUERY_LEAD_MIN_SPEED and speed < math.huge and type(api.toGeo) == 'function' then
    local x = pose.x + QUERY_LEAD * east / speed
    local y = pose.y + QUERY_LEAD * north / speed
    local lat, lon = api.toGeo(x, y, pose.z)
    if type(lat) == 'number' and lat >= -90 and lat <= 90 and type(lon) == 'number' and lon >= -180 and lon <= 180 then
      return {x = x, y = y, lat = lat, lon = lon}
    end
  end
  return {x = pose.x, y = pose.y, lat = pose.lat, lon = pose.lon}
end

local function mergedRows(current, previous)
  if not previous then return current end
  local rows, seen = {}, {}
  for _, snapshot in ipairs({ current, previous }) do
    for _, row in ipairs(snapshot) do
      local id = row.id or row
      if not seen[id] then
        seen[id] = true
        rows[#rows + 1] = row
      end
    end
  end
  return rows
end

local function readyApi()
  if rawget(_G, 'beamngBusinessSigns') or extensions and extensions.isExtensionLoaded
      and extensions.isExtensionLoaded('beamngBusinessSigns') then
    return nil, 'standalone Business Signs is active'
  end
  local api = rawget(_G, 'beamngEarth_api')
  if not api then return nil, 'BeamNG.Earth API is not loaded' end
  if api.version() ~= 1 or not api.has('buildings') or not api.has('transform') or not api.has('rebase') then
    return nil, 'supported Places, Buildings and transform API required'
  end
  if api.rebasing() then return nil, 'BeamNG.Earth is rebasing' end
  if not api.ready() then return nil, 'BeamNG.Earth world is not ready' end
  return api
end

local function inCoverage(pose)
  -- A cheap precheck for metropolitan France and Corsica. The companion checks the actual border.
  return type(pose.lat) == 'number' and pose.lat >= 41 and pose.lat <= 52
     and type(pose.lon) == 'number' and pose.lon >= -6 and pose.lon <= 10
end

local function requestPlaces(api, pose)
  local center = queryCenter(api, pose)
  local query = { x = pose.x, y = pose.y, center = center, time = clock, pending = true }
  request = query
  nextQuery = clock + QUERY_MIN_SECONDS

  local id, why = api.buildings(center.lat, center.lon, {
    radius = QUERY_RADIUS, limit = 200, categories = places.categories, countryCode = COUNTRY,
    townSubtitles = townSubtitle or nil, storefronts = true,
  }, function(result)
    if request ~= query then return end
    if result.countryCode ~= COUNTRY then
      -- An older companion may answer with an unscoped query. Discard all such results.
      clearResult()
      query.pending, query.finished = false, clock
      query.error = result.error or 'companion did not confirm the French territory filter'
      nextQuery = clock + QUERY_RETRY_SECONDS
      return
    end
    query.pending = result.pending == true
    query.error = result.error
    if not query.pending then query.finished = clock end
    if query.error then return end
    local buildings = result.buildings or {}
    local filtered = places.filter(result.places or {})
    query.buildings, query.places = #buildings, #filtered
    query.incomplete = result.complete == false
    -- The first callback can contain only cached rows. Keep a usable snapshot until it can be replaced.
    if result.complete ~= true and (#buildings == 0 or #filtered == 0) then return end
    -- Follow-up callbacks refine this query without displacing its previous area.
    if response and response.query ~= query then previousResponse = response end
    if result.complete == true and previousResponse and distanceSquared(center, previousResponse.query.center) < 1 then
      previousResponse = nil
    end
    response = {
      query = query, buildings = buildings, places = filtered,
    }
    prepared, sceneDirty, nearGeometryDirty = nil, true, true
  end)
  if not id then
    query.pending, query.finished, query.error = false, clock, why or 'Buildings request was declined'
    nextQuery = clock + QUERY_RETRY_SECONDS
  end
end

local function shouldQuery(pose)
  if not request then return true end
  local distance2 = distanceSquared(pose, request)
  if request.pending then
    local coverage2 = QUERY_PENDING_DISTANCE * QUERY_PENDING_DISTANCE
    return distance2 >= coverage2 or distanceSquared(pose, request.center) >= coverage2
        or clock - request.time >= QUERY_PENDING_TIMEOUT
  end
  local interval = (request.error or request.incomplete) and QUERY_RETRY_SECONDS or QUERY_REFRESH_SECONDS
  return distance2 >= QUERY_DISTANCE * QUERY_DISTANCE or clock - request.finished >= interval
end

local function updateSigns(api, pose)
  if not response then return end
  local radius2 = QUERY_RADIUS * QUERY_RADIUS
  if previousResponse and distanceSquared(pose, previousResponse.query.center) > radius2 then
    previousResponse = nil
    prepared, sceneDirty = nil, true
  end
  if distanceSquared(pose, response.query.center) > radius2 then
    response, previousResponse, lastPlacement = previousResponse, nil, nil
    prepared = nil
  end
  if not response then
    clearResult()
    return
  end
  if lastPlacement then
    local elapsed = clock - lastPlacement.time
    if elapsed < PLACEMENT_SETTLE_SECONDS then return end
    local moved = distanceSquared(pose, lastPlacement) >= PLACEMENT_DISTANCE * PLACEMENT_DISTANCE
    -- A newly drawn façade or rebuilt collider has already passed the stream's own pacing.
    -- Recheck on the next bounded placement slot instead of waiting the ordinary scene interval.
    local due = nearGeometryDirty or elapsed >= PLACEMENT_SECONDS
        and (sceneDirty or rendererResult == 'failed' or not api.has('contentChanged'))
    if not (moved or due) then return end
  end
  lastPlacement = { x = pose.x, y = pose.y, time = clock }
  sceneDirty, nearGeometryDirty = false, false

  local labels = text.labels(LANGUAGE)
  if not labels then
    rendererResult, rendererError = 'failed', 'sign lettering is not ready'
    return
  end
  if not prepared or preparedLabels ~= labels then
    local nearbyPlaces = mergedRows(response.places, previousResponse and previousResponse.places)
    local nearbyBuildings = mergedRows(response.buildings, previousResponse and previousResponse.buildings)
    names.assign(nearbyPlaces, variantMemory, labels)
    prepared = placement.prepare(api, nearbyPlaces, nearbyBuildings, pose, labels)
    preparedLabels = labels
  end
  local roads = package.loaded['beamngEarth/roads']
  local facades = roads and roads.storefrontFacesNear
  local signs = placement.place(api, nil, nil, pose, labels, prepared,
      facades and facades(pose.x, pose.y, placement.MAX_DISTANCE))
  placedCount = #signs
  for _, sign in ipairs(signs) do
    sign.language = LANGUAGE
    if not townSubtitle then sign.town = nil end
  end
  if #signs > 0 or shown or rendererResult == 'failed' then
    local ok, errorMessage = renderer.replace(signs)
    rendererResult = ok and 'accepted' or 'failed'
    rendererError = errorMessage
    if ok then shown = #signs > 0 end
  end
end

function M.setTownSubtitle(value)
  local enabled = value == true
  if enabled == townSubtitle then return end
  townSubtitle, lastPlacement = enabled, nil
  if enabled then
    if request then nextQuery = math.max(clock, request.time + QUERY_MIN_SECONDS) end
    request = nil
  end
end

function M.setEnabled(value)
  local on = value == true
  if on == enabled then return end
  enabled = on
  reset()
end

function M.hasWork()
  return enabled and renderer.hasWork()
end

function M.drainOne()
  local ok, failure = renderer.drainOne()
  if not ok then
    rendererResult, rendererError = 'failed', failure
  end
end

function M.onBeamNGEarthContentChanged(info)
  if not lastPlacement or type(info) ~= 'table' or type(info.kinds) ~= 'table' then return end
  local k = info.kinds
  if not (k.buildings or k.collision or k.graph or k.roads) then return end
  local near = true
  if info.x0 and info.y0 and info.x1 and info.y1 then
    local x, y = lastPlacement.x, lastPlacement.y
    local dist = placement.MAX_DISTANCE + 25
    near = x + dist >= info.x0 and x - dist <= info.x1 and y + dist >= info.y0 and y - dist <= info.y1
  end
  if not near and not k.graph then return end
  sceneDirty = true
  if near and (k.buildings or k.collision) then nearGeometryDirty = true end
end

function M.onUpdate(dtReal)
  if not enabled then return end
  clock = clock + (dtReal or 0)
  if clock < nextPoll then return end
  nextPoll = clock + POLL_SECONDS

  local api, reason = readyApi()
  local pose = api and api.pose()
  if pose and not inCoverage(pose) then pose, reason = nil, 'outside the French scenery area' end
  apiReason = reason or (not pose and 'player position is not ready') or nil
  if not pose then
    if request or response or shown then reset() end
    return
  end

  if anchorLat ~= pose.anchorLat or anchorLon ~= pose.anchorLon then
    reset()
    anchorLat, anchorLon = pose.anchorLat, pose.anchorLon
    nextPoll = clock + POLL_SECONDS
  end

  if clock >= nextQuery and shouldQuery(pose) then requestPlaces(api, pose) end
  updateSigns(api, pose)
end

function M.status()
  local phase
  if not enabled then phase = 'disabled'
  elseif apiReason then phase = 'waiting for API or world'
  elseif rendererResult == 'failed' then phase = 'renderer failed'
  elseif shown then phase = 'signs accepted by renderer'
  elseif request and request.error then phase = 'map request failed'
  elseif not response or request and request.pending then phase = 'waiting for map data'
  else phase = 'no sign placements' end
  return {
    version = version, phase = phase, apiReady = apiReason == nil, apiReason = apiReason,
    requestPending = not not (request and request.pending), requestError = request and request.error,
    places = response and #response.places or 0, buildings = response and #response.buildings or 0,
    requestPlaces = request and request.places, requestBuildings = request and request.buildings,
    placed = placedCount, renderer = rendererResult, rendererError = rendererError, townSubtitle = townSubtitle,
    enabled = enabled, renderWork = renderer.stats(),
  }
end

M.onBeamNGEarthRebased = reset
M.onBeamNGEarthTeleported = reset
M.onClientEndMission = reset
function M.onExtensionLoaded()
  renderer.clear()
  local settings = rawget(_G, 'beamngEarth_settings')
  if settings and settings.get then
    M.setEnabled(settings.get('frBusinessSigns') == true)
    M.setTownSubtitle(settings.get('frBusinessTownSubtitle'))
  end
  if log then log('I', 'frBusinessSigns', 'French Business Signs ' .. version .. ' loaded') end
end
M.onExtensionUnloaded = reset

return M
