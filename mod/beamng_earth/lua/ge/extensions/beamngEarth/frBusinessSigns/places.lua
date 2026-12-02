local M = {}

-- The Places API accepts up to 32 category filters. Use precise food and civic
-- filters because it returns the basic category even when the taxonomy matches.
-- group:shop covers shop labels and basic categories ending in _store.
M.categories = {
  'group:shop', 'shop', 'retail', 'florist', 'bookstore', 'optician',
  'bakery', 'bagel_shop', 'pastry_shop',
  'pharmacy', 'drugstore', 'pharmacy_and_drug_store',
  'bar', 'pub', 'cafe', 'coffee_shop', 'restaurant', 'fast_food_restaurant', 'fast_food',
  'superstore', 'supermarket', 'grocery_store', 'convenience_store',
  'town_hall', 'townhall', 'city_hall', 'police_station', 'police_department', 'police', 'hospital',
}

local aliases = {
  bakery = 'bakery', bagel_shop = 'bakery', pastry_shop = 'bakery', casual_eatery = 'bakery',
  pharmacy = 'pharmacy', drugstore = 'pharmacy', pharmacy_and_drug_store = 'pharmacy',
  bar = 'bar', pub = 'pub', cafe = 'cafe', coffee_shop = 'cafe', restaurant = 'restaurant',
  fast_food = 'fast_food', fast_food_restaurant = 'fast_food',
  supermarket = 'supermarket', superstore = 'supermarket', grocery_store = 'supermarket',
  convenience = 'convenience', convenience_store = 'convenience',
  town_hall = 'townhall', townhall = 'townhall', city_hall = 'townhall', government_office = 'townhall',
  police_station = 'police', police_department = 'police', police = 'police', hospital = 'hospital',
  shop = 'shop', shopping = 'shop', retail = 'shop', market = 'shop', farmers_market = 'shop',
  shopping_mall = 'shop', florist = 'shop', bookstore = 'shop', optician = 'shop',
}

local closed = {closed = true, temporarily_closed = true, permanently_closed = true}

local function text(value)
  if type(value) ~= 'string' then return '' end
  return (value:gsub('%c', ' '):gsub('%s+', ' '):match('^%s*(.-)%s*$'))
end

local function category(value)
  local kind = text(value):lower()
  if kind:match('^online_') or kind:match('^virtual_') or kind:match('^gas_station') then return nil end
  if aliases[kind] then return aliases[kind] end
  if kind:match('_store$') then return 'shop' end
end

local function coordinates(lat, lon)
  return type(lat) == 'number' and lat >= -90 and lat <= 90
     and type(lon) == 'number' and lon >= -180 and lon <= 180
end

-- Normalize the nearest-first result.places from a query using M.categories.
-- Only the targeted bakery and town hall taxonomies produce the ambiguous
-- casual_eatery and government_office labels under this category filter.
function M.filter(rows)
  local result, seen = {}, {}
  if type(rows) ~= 'table' then return result end
  for _, row in ipairs(rows) do
    if type(row) == 'table' and coordinates(row.lat, row.lon) and not closed[text(row.open):lower()] then
      local id, kind = text(row.id), category(row.category)
      if id ~= '' and kind and not seen[id] then
        seen[id] = true
        local town = text(row.town)
        result[#result + 1] = {id = id, category = kind, lat = row.lat, lon = row.lon, town = town ~= '' and town or nil}
      end
    end
  end
  return result
end

return M
