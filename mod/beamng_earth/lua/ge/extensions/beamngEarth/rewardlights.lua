-- A mapped French R22v responds to an approaching player's speed on its own lane.
local M = {}
local tiles, elapsed = {}, 0
local RED, AMBER, GREEN = 1, 2, 3
local fields = { 'instanceColor', 'instanceColor1', 'instanceColor2' }

local function colour(light, value)
  if light.colour == value then return end
  for i, name in ipairs(fields) do
    light.object:setField(name, 0, i == value and '1 1 1 1' or '0 0 0 1')
  end
  if light.object.updateInstanceRenderData then light.object:updateInstanceRenderData() end
  light.colour = value
end

local function place(row)
  if not scenetree.MissionGroup then return end
  local h = math.rad(row[5])
  local object = createObject('TSStatic')
  if not object then return end
  local light = { object = object, x = row[2], y = row[3], z = row[4], dx = math.cos(h), dy = math.sin(h),
    half = row[6], limit = row[7], timer = 0 }
  local ok, err = pcall(function()
    local signalshape = require('beamngEarth/signalshape')
    signalshape.loadFrenchMaterials()
    object:setField('shapeName', 0, signalshape.FR_SPEED .. '.dae')
    object:setField('collisionType', 0, 'None')
    object:setField('decalType', 0, 'None')
    object:setField('dynamic', 0, 'true')
    object.useInstanceRenderData = true
    object.canSave = false
    local matrix = MatrixF(true)
    matrix:setFromEuler(vec3(0, 0, -(h - math.pi / 2)))
    matrix:setPosition(vec3(row[8], row[9], row[10]))
    assert(object:registerObject('') ~= false, 'could not register the signal head')
    object:setTransform(matrix)
    scenetree.MissionGroup:addObject(object)
    colour(light, RED)
  end)
  if ok then return light end
  pcall(function() object:delete() end)
  if log then log('W', 'beamngEarth.rewardlights', tostring(err)) end
end

function M.dropKey(key)
  for _, light in ipairs(tiles[key] or {}) do light.object:delete() end
  tiles[key] = nil
end

function M.onRows(key, rows)
  M.dropKey(key)
  local lights = {}
  for _, row in ipairs(rows or {}) do
    local light = place(row)
    if light then lights[#lights + 1] = light end
  end
  if #lights > 0 then tiles[key] = lights end
end

function M.resetMotion()
  elapsed = 0
  for _, lights in pairs(tiles) do
    for _, light in ipairs(lights) do
      light.vehicleId, light.timer = nil, 0
      colour(light, RED)
    end
  end
end

function M.clear()
  for key in pairs(tiles) do M.dropKey(key) end
  elapsed = 0
end

local function compliant(light, player)
  if not player or not player.vehicleId or math.abs(player.z - light.z) > 3.5 then return false end
  local x, y = player.x - light.x, player.y - light.y
  local ahead = -x * light.dx - y * light.dy
  if ahead < 0 or ahead > 32 or math.abs(x * light.dy - y * light.dx) > light.half then return false end
  local forward = player.vx * light.dx + player.vy * light.dy
  local onApproach = forward > .35 and forward >= .78 * player.speed
  if onApproach then light.vehicleId = player.vehicleId end
  return player.speed * 3.6 <= light.limit
    and (onApproach or (player.speed < .5 and ahead <= 7 and light.vehicleId == player.vehicleId))
end

function M.update(player, dtSim)
  if dtSim <= 0 or next(tiles) == nil then return end
  elapsed = elapsed + dtSim
  if elapsed < .10 then return end
  local dt = elapsed
  elapsed = 0
  for _, lights in pairs(tiles) do
    for _, light in ipairs(lights) do
      if light.colour ~= AMBER and compliant(light, player) then
        light.timer = 2
        colour(light, GREEN)
      elseif light.colour ~= RED then
        light.timer = light.timer - dt
        if light.timer <= 0 then
          if light.colour == GREEN then
            light.timer = 3
            colour(light, AMBER)
          else
            light.vehicleId = nil
            colour(light, RED)
          end
        end
      end
    end
  end
end

return M
