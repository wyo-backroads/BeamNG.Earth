-- Keep trunks immediately beside visible winter equipment signs from covering their plates.
-- The clearings are indexed in the vegetation geotile's own frame, so rebases need no updates.
local geotile = require('beamngEarth/geotile')
local M = { RADIUS = 2 }

local treeGroups = { deciduous = true, conifer = true, pine_west = true, oak_west = true, palm = true,
  juniper = true, tropical = true, mediterranean = true, eucalyptus = true, poplar = true, oak = true,
  beech = true, birch = true, pine = true, fir = true, redwood = true, cypress = true, olive = true,
  holm_oak = true, leafoff_n = true, leafoff_s = true }
local codes = { B58 = true, B59 = true }
local byRoad, byVeg = {}, {}
local function coordinate(value) return type(value) == 'number' and math.abs(value) < 1e5 end

local function winterBoard(record)
  if type(record) ~= 'table' or (record.kind ~= 'fr-winter-sign' and record.kind ~= 'fr-mapped-sign') then return false end
  if codes[record.code] then return true end
  if type(record.codes) == 'table' then
    for _, code in ipairs(record.codes) do if codes[code] then return true end end
  end
  return false
end

function M.drop(roadKey)
  local touched = byRoad[roadKey]
  if not touched then return nil end
  byRoad[roadKey] = nil
  for key in pairs(touched) do
    local cell = byVeg[key]
    cell[roadKey] = nil
    if not next(cell) then byVeg[key] = nil end
  end
  return touched
end

-- Return the vegetation keys to refresh, including neighbors if a sign is near a seam.
function M.set(roadKey, frame, records)
  local touched = M.drop(roadKey)
  if type(records) ~= 'table' then return touched end
  local own = nil
  local r = M.RADIUS
  for _, record in ipairs(records) do
    if winterBoard(record) and type(record.pos) == 'table' then
      local x, y, z = record.pos[1], record.pos[2], record.pos[3]
      if coordinate(x) and coordinate(y) and coordinate(z) then
        local a, b = frame:worldToGeodetic(x-r, y-r, z)
        local c, d = frame:worldToGeodetic(x+r, y+r, z)
        local e, f = frame:worldToGeodetic(x-r, y+r, z)
        local g, h = frame:worldToGeodetic(x+r, y-r, z)
        local west, south = geotile.tileOf(math.min(a, c, e, g), math.min(b, d, f, h))
        local east, north = geotile.tileOf(math.max(a, c, e, g), math.max(b, d, f, h))
        own, touched = own or {}, touched or {}
        for gx = west, east do
          for gy = north, south do
            local key = geotile.key(gx, gy)
            local source = own[key]
            if not source then
              source = {}
              own[key], touched[key] = source, true
              local residents = byVeg[key] or {}
              byVeg[key], residents[roadKey] = residents, source
            end
            local e, n, h = x, y, z
            if key ~= roadKey then e, n, h = geotile.worldMap(frame, geotile.frameOf(key), x, y, z) end
            source[#source + 1] = { e, n, h }
          end
        end
      end
    end
  end
  byRoad[roadKey] = own
  return touched
end

function M.at(key) return byVeg[key] end

function M.hides(clearings, group, x, y, z, height)
  if not treeGroups[group] then return false end
  local r2 = M.RADIUS * M.RADIUS
  for _, road in pairs(clearings) do
    for _, sign in ipairs(road) do
      local dx, dy, dz = x-sign[1], y-sign[2], z-sign[3]
      if dx*dx + dy*dy < r2 and dz <= 3.2 and dz + height >= 1.25 then return true end
    end
  end
  return false
end

function M.reset()
  local touched = byVeg
  byRoad, byVeg = {}, {}
  return touched
end

return M
