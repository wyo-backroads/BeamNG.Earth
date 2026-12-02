-- Fictional French category labels are shaped into geometry at build time.
local M = {}

local CATALOG = '/art/frBusinessSigns/catalogs/fr.json'
local EXPANDED = '/art/frBusinessSigns/catalogs/fr-expanded.json'
local RETRY_SECONDS = 2
local PLAN_LIMIT = 128
local catalog, nextRead
local expanded, expandedRead, combinedLabels
local plans, order = {}, {}

local function frenchCatalog(language)
  if language ~= 'fr' then return nil end
  if catalog then return catalog end
  if not jsonReadFile then return nil end

  -- The game may still be mounting the ZIP when the extension starts.
  local now = os.time()
  if nextRead and now < nextRead then return nil end
  nextRead = now + RETRY_SECONDS
  local ok, result = pcall(jsonReadFile, CATALOG)
  if ok and type(result) == 'table'
      and type(result.labels) == 'table' and type(result.shapes) == 'table' then
    catalog = result
    nextRead = nil
  end
  return catalog
end

local function more()
  if expanded then return expanded end
  local now = os.time()
  if not jsonReadFile or expandedRead and now < expandedRead then return nil end
  expandedRead = now + RETRY_SECONDS
  local ok, data = pcall(jsonReadFile, EXPANDED)
  if ok and type(data) == 'table' and data.format == 1 and type(data.glyphs) == 'table'
      and type(data.labels) == 'table' then
    expanded = data
  end
  return expanded
end

local function shape(value, maxChars, maxRects)
  if type(value) ~= 'string' or #value < 1 or #value > 4 * maxChars then return nil end
  local asset = more()
  if not asset then return nil end
  local key = string.char(maxChars) .. value
  if plans[key] then return plans[key] end
  local x, count, bytes, rects = 0, 0, 0, {}
  local left, top, right, bottom = math.huge, math.huge, -math.huge, -math.huge
  for ch in value:gmatch('[%z\1-\127\194-\244][\128-\191]*') do
    local glyph = asset.glyphs[ch]
    if not glyph then return nil end
    count, bytes = count + 1, bytes + #ch
    if count > maxChars or #rects + #glyph - 1 > maxRects then return nil end
    for i = 2, #glyph do
      local p = glyph[i]
      local x0, y0, x1, y1 = x + p[1], p[2], x + p[3], p[4]
      left, top = math.min(left, x0), math.min(top, y0)
      right, bottom = math.max(right, x1), math.max(bottom, y1)
      rects[#rects + 1] = {x0, y0, x1, y1}
    end
    x = x + glyph[1]
  end
  if #rects == 0 or bytes ~= #value then return nil end
  for _, p in ipairs(rects) do
    p[1], p[2], p[3], p[4] = p[1] - left, p[2] - top, p[3] - left, p[4] - top
  end
  local plan = {width = right - left, height = bottom - top, rects = rects}
  plans[key], order[#order + 1] = plan, key
  if #order > PLAN_LIMIT then plans[table.remove(order, 1)] = nil end
  return plan
end

function M.ready(language)
  if not frenchCatalog(language) then return false, 'French sign lettering is not ready' end
  return true
end

function M.labels(language)
  local data = frenchCatalog(language)
  if not data then return nil end
  local asset = more()
  if not asset then return data.labels end
  if not combinedLabels then
    combinedLabels = {}
    for kind, names in pairs(data.labels) do
      local all = {}
      for _, value in ipairs(names) do all[#all + 1] = value end
      for _, value in ipairs(asset.labels[kind] or {}) do all[#all + 1] = value end
      combinedLabels[kind] = all
    end
  end
  return combinedLabels
end

function M.plan(category, language, variant)
  local data = frenchCatalog(language)
  local labels = M.labels(language)
  local names = labels and labels[category]
  if not names then return nil end
  local value = names[variant or 1] or names[1]
  return data.shapes[value] or shape(value, 35, 384)
end

function M.subtitle(town)
  return shape(town, 36, 240)
end

return M
