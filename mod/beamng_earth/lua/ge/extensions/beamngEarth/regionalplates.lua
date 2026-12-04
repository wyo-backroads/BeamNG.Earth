-- Match a spawned vehicle to its French department once. Artwork is from psioptimus's separately mounted plate pack.
local M = {}
local PLATES = 'vehicles/common/licenseplates/'
local BATCH_SIZE = 24
local WAIT_S = 5
local LETTERS = 'ABCDEFGHJKLMNPQRSTVWXYZ'

local queued, inactive, ready = {}, {}, {}
local batch, serial, packAvailable = nil, 0, nil
local designs = {}
local now = require('beamngEarth/stopwatch').clock()

local function exists(path)
  return FS and FS:fileExists('/' .. PLATES .. path)
end

function M.refreshPack()
  packAvailable, designs = nil, {}
end

local function mounted()
  if packAvailable == nil then packAvailable = exists('eu_plates_bg/plate_75_eu.png') == true end
  return packAvailable
end

-- The same two ratios are used by the game's regular European and square plate meshes.
local function design(department)
  if type(department) ~= 'string' or not department:match('^%d%d$') and not department:match('^2[AB]$')
        and not department:match('^97[12346]$') then return nil end
  local code = department:lower()
  local path = designs[code]
  if path == nil then
    local template = 'beamng_earth_fr/plate_' .. code .. '.sktemplate.json'
    path = exists(template) and exists('eu_plates_bg/plate_' .. code .. '_eu.png')
      and exists('us_plates_bg/plate_' .. code .. '_us.png') and PLATES .. template or false
    designs[code] = path
  end
  return path
end

local function customPlate(id)
  local manager = rawget(_G, 'core_vehicle_manager')
  local data = manager and manager.getVehicleData and manager.getVehicleData(id)
  local cfg = data and data.config
  if type(cfg) ~= 'table' then return false end
  if type(cfg.licenseName) == 'string' and cfg.licenseName ~= '' then return true end
  local parts = cfg.parts
  local designSlot = type(parts) == 'table' and (parts.licenseplate_design_2_1 or parts.licenseplate_design)
  return type(designSlot) == 'string' and designSlot ~= '' and not designSlot:find('default', 1, true)
end

local function own(id, multiplayer)
  if not multiplayer then return true end
  local mp = rawget(_G, 'MPVehicleGE')
  return mp and mp.isOwn and mp.isOwn(id) == true
end

function M.spawn(id)
  if type(id) ~= 'number' or id < 0 or not mounted() then return end
  inactive[id], ready[id] = nil, nil
  queued[id] = { id = id }
end

function M.remove(id)
  if type(id) ~= 'number' then return end
  inactive[id], ready[id], queued[id] = nil, nil, nil
end

function M.activate(id)
  if inactive[id] then M.spawn(id) end
end

function M.reset()
  queued, inactive, ready, batch = {}, {}, {}, nil
  M.refreshPack()
end

function M.hasWork()
  return batch ~= nil or next(queued) ~= nil or next(ready) ~= nil
end

function M.hasReady() return next(ready) ~= nil end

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

local function getText(vehicles, object)
  return vehicles.getVehicleLicenseText and vehicles.getVehicleLicenseText(object) or nil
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
  if not (mounted() and vehicles and vehicles.setPlateText) then M.reset(); return end
  local id, entry = next(ready)
  if id and governor:try('licensePlate', 'mid') then
    ready[id] = nil
    local object = scenetree.findObjectById(id)
    if object and own(id, multiplayer) and not customPlate(id) and getText(vehicles, object) == entry.text then
      local started = now()
      local path = design(entry.department)
      if path then vehicles.setPlateText(registration(), id, path) end
      governor:charge('licensePlate', now() - started, 'mid')
    end
  end
  if batch and clock >= batch.timeout then M.result({ id = batch.id }) end
  if batch or not send or not anchor or not next(queued) then return end
  local coords, entries = {}, {}
  for vid, row in pairs(queued) do
    local object = scenetree.findObjectById(vid)
    if not object or not own(vid, multiplayer) or customPlate(vid) then
      queued[vid] = nil
    elseif object.getActive and not object:getActive() then
      queued[vid], inactive[vid] = nil, true
    else
      local p = object:getPosition()
      local lat, lon = anchor:worldToGeodetic(p.x, p.y, p.z)
      if type(lat) == 'number' and type(lon) == 'number' and lat >= -90 and lat <= 90 and lon >= -180 and lon <= 180 then
        row.text = getText(vehicles, object)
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
      batch = { id = serial, timeout = clock + WAIT_S, vehicles = entries }
    end
  end
end

return M
