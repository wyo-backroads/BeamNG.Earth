-- Match a spawned vehicle to its French department once. Artwork is from psioptimus's separately mounted plate pack.
local M = {}
local PLATES = 'vehicles/common/licenseplates/'
local BATCH_SIZE = 24
local WAIT_S = 5
local LETTERS = 'ABCDEFGHJKLMNPQRSTVWXYZ'

local queued, inactive, ready, observed = {}, {}, {}, {}
local batch, serial, packAvailable = nil, 0, nil
local warned, reported = false, false
local designs = {}
local now = require('beamngEarth/stopwatch').clock()

local function exists(path)
  return FS and FS:fileExists('/' .. PLATES .. path)
end

function M.refreshPack()
  packAvailable, designs = nil, {}
end

local function mounted()
  if packAvailable == nil then
    local installed = exists('eu_plates_bg/plate_75_eu.png')
    packAvailable = installed and exists('beamng_earth_fr/glyphs/65.png') or false
    if installed and not packAvailable and not warned and log then
      warned = true
      log('W', 'beamngEarth', 'regional plates: the French pack is mounted but its generated glyphs are missing')
    end
  end
  return packAvailable
end

-- The same two ratios are used by the game's regular European and square plate meshes.
local function design(department)
  if type(department) ~= 'string' or not department:match('^%d%d$') and not department:match('^2[AB]$')
        and not department:match('^97[12346]$') then return nil end
  local code = department:lower()
  local path = designs[code]
  if path == nil then
    local template = 'json/user_license_plate_' .. department .. '.sktemplate.json'
    path = exists(template) and exists('eu_plates_bg/plate_' .. code .. '_eu.png')
      and exists('us_plates_bg/plate_' .. code .. '_us.png') and PLATES .. template or false
    designs[code] = path
  end
  return path
end

local function designSlot(name)
  return type(name) == 'string' and name:find('licenseplate_design', 1, true) == 1
end

local function userPlatePart(node, slot)
  if type(node) ~= 'table' then return nil end
  local automatic
  if designSlot(node.id) or designSlot(slot) then
    local choice = node.decisionMethod
    if choice == 'user' or choice == 'user-empty' then return true end
    if choice == 'default' or choice == 'default-empty' then automatic = false end
  end
  if type(node.children) == 'table' then
    for name, child in pairs(node.children) do
      local choice = userPlatePart(child, name)
      if choice then return true end
      if choice == false then automatic = false end
    end
  end
  return automatic
end

local function customPlate(id)
  local manager = rawget(_G, 'core_vehicle_manager')
  local data = manager and manager.getVehicleData and manager.getVehicleData(id)
  local cfg = data and data.config
  if type(cfg) ~= 'table' then return nil end
  if type(cfg.licenseName) == 'string' and cfg.licenseName ~= '' then return true end
  local choice = userPlatePart(cfg.partsTree)
  if choice ~= nil then return choice end
  if type(cfg.parts) == 'table' then
    for slot, part in pairs(cfg.parts) do
      if designSlot(slot) and type(part) == 'string' and part ~= '' and not part:find('default', 1, true) then
        return true
      end
    end
  end
  return false
end

local function own(id, multiplayer)
  if not multiplayer then return true end
  local mp = rawget(_G, 'MPVehicleGE')
  return mp and mp.isOwn and mp.isOwn(id) == true
end

function M.remove(id)
  if type(id) ~= 'number' then return end
  inactive[id], ready[id], queued[id] = nil, nil, nil
end

function M.destroyed(id)
  if type(id) ~= 'number' then return end
  M.remove(id)
  observed[id] = nil
end

local function getText(vehicles, object)
  local value = vehicles.getVehicleLicenseText and vehicles.getVehicleLicenseText(object)
  return type(value) == 'string' and value or ''
end

local function designKey(path)
  return type(path) == 'string' and path:gsub('^/', '') or ''
end

local function getDesign(object)
  if object.getDynDataFieldbyName then return designKey(object:getDynDataFieldbyName('licenseDesign', 0)) end
  if object.getField then return designKey(object:getField('licenseDesign', 0)) end
  return ''
end

local function stockDesign(path)
  if path == '' then return true end
  local file = path:match('^vehicles/common/licenseplates/default/([^/]+)$')
            or path:match('^vehicles/common/licenseplates/beamng_earth/([^/]+)$')
  return file == 'licensePlate-default.sktemplate.json' or file == 'licensePlate-default.json'
    or file and file:match('^licensePlate%-default%-%d%d%-%d%d%a?%a?%.sktemplate%.json$') ~= nil
end

function M.seed(id)
  if type(id) ~= 'number' or id < 0 or observed[id] then return end
  observed[id] = true
  queued[id] = { id = id }
end

-- Parts Selector rebuilds the same vehicle using this hook. Duplicate notifications
-- also occur while loading, so keep the active ticket and verify its plate before writing.
M.spawn = M.seed

function M.replace(id)
  -- Vehicle Selector can replace a whole vehicle while reusing its scene ID.
  local previous = observed[id]
  if previous then
    M.remove(id)
    observed[id] = nil
    M.seed(id)
    if queued[id] then
      queued[id].replacing = true
      queued[id].previous = type(previous) == 'table' and previous or nil
    end
  end
end

function M.changed(text, id, path)
  local entry = queued[id] or ready[id]
  if entry and entry.requested
      and ((type(text) == 'string' and text ~= entry.text)
        or (type(path) == 'string' and path ~= '' and designKey(path) ~= entry.design)) then
    M.remove(id)
  end
end

function M.activate(id)
  if inactive[id] then
    queued[id], inactive[id] = inactive[id], nil
  end
end

function M.clearPending()
  queued, inactive, ready, batch = {}, {}, {}, nil
end

function M.reset()
  M.clearPending()
  observed = {}
  warned, reported = false, false
  M.refreshPack()
end

function M.hasWork()
  return (batch ~= nil or next(queued) ~= nil or next(ready) ~= nil) and mounted()
end

function M.hasReady() return next(ready) ~= nil and mounted() end

function M.result(msg)
  if not batch or msg.id ~= batch.id then return end
  local codes = type(msg.departments) == 'table' and msg.departments or {}
  for i, entry in ipairs(batch.vehicles) do
    if queued[entry.id] == entry then
      queued[entry.id] = nil
      if type(codes[i]) == 'string' then entry.department, ready[entry.id] = codes[i], entry end
    end
  end
  batch = nil
end

local function character(max)
  local j = math.random(max)
  return LETTERS:sub(j, j)
end

local function registration()
  return string.format('%s%s-%03d-%s%s', character(8), character(#LETTERS), math.random(999),
                       character(#LETTERS), character(#LETTERS))
end

-- Look up a group together and stagger GPU-backed plate creation through the streaming budget.
function M.update(anchor, clock, send, governor, multiplayer)
  local vehicles = rawget(_G, 'core_vehicles')
  if not (mounted() and vehicles and vehicles.setPlateText) then return end
  local id, entry = next(ready)
  if id and governor:try('licensePlate', 'mid') then
    ready[id] = nil
    local object = scenetree.findObjectById(id)
    if object and own(id, multiplayer) and customPlate(id) == false
        and getText(vehicles, object) == entry.text and getDesign(object) == entry.design then
      local started = now()
      local path = design(entry.department)
      if path then
        local text = registration()
        vehicles.setPlateText(text, id, path)
        observed[id] = { text = text, design = path }
        if not reported and log then
          reported = true
          log('I', 'beamngEarth', 'regional plates: requested department ' .. entry.department .. ' design')
        end
      end
      governor:charge('licensePlate', now() - started, 'mid')
    end
  end
  if batch and clock >= batch.timeout then M.result({ id = batch.id }) end
  if batch or not send or not anchor or not next(queued) then return end
  local coords, entries = {}, {}
  for vid, row in pairs(queued) do
    local object = scenetree.findObjectById(vid)
    local custom = customPlate(vid)
    local text = object and getText(vehicles, object)
    local currentDesign = object and getDesign(object)
    local previous = row.previous
    local keptAutomatic = previous and previous.design == currentDesign and previous.text == text
    if row.replacing then
      row.replacing = nil -- let the vehicle reinitialize its stock plate and loaded parts
    elseif not own(vid, multiplayer) or custom or currentDesign and not stockDesign(currentDesign) and not keptAutomatic then
      queued[vid] = nil
    elseif object and object.getActive and not object:getActive() then
      queued[vid], inactive[vid] = nil, row
    elseif not object or custom == nil then
      row.waitUntil = row.waitUntil or clock + WAIT_S
      if clock >= row.waitUntil then queued[vid] = nil end
    elseif text == '' and (not row.waitUntil or clock < row.waitUntil) then
      -- The level may have no stock template. Keep an empty automatic plate eligible after initialization.
      row.waitUntil = row.waitUntil or clock + WAIT_S
    else
      -- The game can set the initial stock plate after its spawn notification.
      -- Sample it now, alongside the loaded config, and recheck when lookup returns.
      row.text = text
      row.design = currentDesign
      local p = object:getPosition()
      local lat, lon = anchor:worldToGeodetic(p.x, p.y, p.z)
      if type(lat) == 'number' and type(lon) == 'number' and lat >= -90 and lat <= 90 and lon >= -180 and lon <= 180 then
        coords[#coords + 1], coords[#coords + 2] = lat, lon
        entries[#entries + 1] = row
        if #entries >= BATCH_SIZE then break end
      else
        queued[vid] = nil
      end
    end
  end
  if #entries > 0 then
    serial = serial + 1
    if send({ type = 'plate_departments', id = serial, coords = coords }) then
      for _, entry in ipairs(entries) do entry.requested = true end
      batch = { id = serial, timeout = clock + WAIT_S, vehicles = entries }
    end
  end
end

return M
