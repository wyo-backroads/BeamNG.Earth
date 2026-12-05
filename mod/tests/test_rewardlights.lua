local dir = arg[0]:match('^(.*)[/\\]') or '.'
local T = dofile(dir .. '/testlib.lua')
local S = dofile(dir .. '/stubs.lua')
local M = require('beamngEarth/rewardlights')
local create = createObject

MatrixF = function()
  return { setFromEuler = function(self, e) self.euler = e end,
    setPosition = function(self, p) self.pos = p end }
end
createObject = function(class)
  local o = create(class)
  o.setTransform = function(self, m) self.transform = m end
  return o
end

local row = { 'n1:1', 0, -1.5, 100, 0, 1.42, 30, 0, -3.7, 100 }
M.onRows('tile', { row })
local head
for _, o in pairs(S.objects) do if o.class == 'TSStatic' then head = o end end
T.check(head and head.fields.shapeName:find('bne_fr_signal_speed.dae', 1, true), 'standalone signal shape')
T.check(head.transform.pos.y == -3.7 and math.abs(head.transform.euler.z - math.pi / 2) < .001, 'head planted and facing approach')

local function light()
  for i, k in ipairs({ 'instanceColor', 'instanceColor1', 'instanceColor2' }) do
    if head.fields[k] == '1 1 1 1' then return i end
  end
end
local function drive(x, y, vx, z)
  M.update({ x=x, y=y, z=z or 100, vx=vx, vy=0, speed=math.abs(vx), vehicleId=3 }, .11)
end
T.check(light() == 1, 'red at rest')
drive(-24, -1.5, 40 / 3.6)
T.check(light() == 1, 'overspeed stays red')
drive(-24, 1.5, 28 / 3.6)
drive(-24, -1.5, -28 / 3.6)
drive(-24, -1.5, 28 / 3.6, 108)
T.check(light() == 1, 'adjacent lane, departing driver and overpass stay red')
drive(-24, -1.5, 28 / 3.6)
T.check(light() == 3, 'a compliant approach gets green')
local writes = S.calls.updateInstanceRenderData
drive(-23, -1.5, 28 / 3.6)
T.check(S.calls.updateInstanceRenderData == writes, 'no render changes during a steady green')
M.update(nil, 2.1)
T.check(light() == 2, 'returns through amber after clearing')
M.update(nil, 3.1)
T.check(light() == 1, 'returns to red')
M.dropKey('tile')
T.check(not scenetree.findObjectById(head.id), 'dropping the tile retires the lamp')
T.done('test_rewardlights')
