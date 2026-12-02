local M = {}

local MEMORY_LIMIT = 1024

-- Unit-sphere chord distances keep neighborhoods continuous across the antimeridian.
local CHORD_LIMIT2 = (2 * math.sin(150 / (2 * 6371000))) ^ 2

local function position(row)
  local lat, lon = math.rad(row.lat), math.rad(row.lon)
  local xy = math.cos(lat)
  return xy * math.cos(lon), xy * math.sin(lon), math.sin(lat)
end

local function preferredVariant(key, count)
  local hash = 0
  for i = 1, #key do hash = (hash * 131 + key:byte(i)) % 2147483647 end
  return hash % count + 1
end

local function selectVariant(key, point, neighbors, count)
  local nearest = {}
  for _, other in ipairs(neighbors) do
    local dx, dy, dz = point.x - other.x, point.y - other.y, point.z - other.z
    local distance2 = dx * dx + dy * dy + dz * dz
    local variant = other.variant
    if distance2 <= CHORD_LIMIT2 and (not nearest[variant] or distance2 < nearest[variant]) then
      nearest[variant] = distance2
    end
  end

  local preferred = preferredVariant(key, count)
  local fallback, separation = preferred, -1
  for offset = 0, count - 1 do
    local variant = (preferred - 1 + offset) % count + 1
    local distance2 = nearest[variant]
    if not distance2 then return variant end
    if distance2 > separation then fallback, separation = variant, distance2 end
  end
  return fallback
end

function M.new()
  return {assignments = {}, tick = 0}
end

-- Assign in place without changing the Places API's nearest-first row order.
-- Keep the same memory table during a drive so overlapping queries retain their choices.
function M.assign(rows, memory, labels)
  memory = memory or M.new()
  memory.tick = memory.tick + 1
  local assignments = memory.assignments
  local pending = {}
  for _, row in ipairs(rows) do
    local count = #(labels[row.category] or {})
    if count <= 1 then
      row.variant = 1
    else
      local key = row.category .. '\0' .. row.id
      local known = assignments[key]
      if known and known.variant <= count then
        known.x, known.y, known.z = position(row)
        known.used = memory.tick
        row.variant = known.variant
      else
        pending[#pending + 1] = {key = key, row = row, count = count}
      end
    end
  end
  if #pending == 0 then return rows end

  local categories, ordered = {}, {}
  for key, record in pairs(assignments) do
    local neighbors = categories[record.category] or {}
    categories[record.category] = neighbors
    neighbors[#neighbors + 1] = record
    ordered[#ordered + 1] = {key = key, used = record.used}
  end

  table.sort(pending, function(a, b) return a.key < b.key end)
  for _, item in ipairs(pending) do
    local row = item.row
    local x, y, z = position(row)
    local point = {category = row.category, x = x, y = y, z = z, used = memory.tick}
    local neighbors = categories[row.category] or {}
    categories[row.category] = neighbors
    point.variant = selectVariant(item.key, point, neighbors, item.count)
    row.variant = point.variant
    assignments[item.key] = point
    neighbors[#neighbors + 1] = point
    ordered[#ordered + 1] = {key = item.key, used = point.used}
  end

  if #ordered > MEMORY_LIMIT then
    table.sort(ordered, function(a, b)
      if a.used == b.used then return a.key < b.key end
      return a.used < b.used
    end)
    for i = 1, #ordered - MEMORY_LIMIT do assignments[ordered[i].key] = nil end
  end
  return rows
end

return M
