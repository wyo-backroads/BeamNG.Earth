local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
dofile(dir .. '/stubs.lua')
local plates = require('beamngEarth/regionalplates')

local mounted, open = false, false
local objects, configurations, requests, applied = {}, {}, {}, {}
FS = { fileExists = function(_, path) return mounted and not path:find('plate_21', 1, true) end }
scenetree.findObjectById = function(id) return objects[id] end
core_vehicle_manager = { getVehicleData = function(id) return { config = configurations[id] or {} } end }
core_vehicles = {
  getVehicleLicenseText = function(vehicle) return vehicle.text end,
  setPlateText = function(value, id, path) applied[#applied+1] = { value = value, id = id, path = path } end,
}
local world = { worldToGeodetic = function(_, lat, lon) return lat, lon end }
local budget = { try = function() return open end, charge = function() end }
local function send(msg) requests[#requests+1] = msg; return true end
local function spawn(id, lat, lon, active)
  objects[id] = { text = 'STOCK', active = active ~= false,
    getActive = function(self) return self.active end,
    getPosition = function() return { x = lat, y = lon, z = 10 } end }
  plates.spawn(id)
end
local function answer(code)
  local q = requests[#requests]
  local departments = {}
  for i = 1, #q.coords/2 do departments[i] = code[q.coords[2*i-1]] or false end
  plates.result({ id = q.id, departments = departments })
end
local function platePart(choice, part)
  return { partsTree = { children = { body = { children = {
    licenseplate_design_2_1 = { decisionMethod = choice, chosenPartName = part },
  } } } } }
end

spawn(100, 48, 2)
T.check(not plates.hasWork(), 'no work without the plate pack')
mounted = true
plates.refreshPack()
spawn(1, 48, 2)
spawn(2, 41.9, 8.7)
spawn(3, 51, 0)
spawn(4, 45, 5, false)
spawn(5, 47, 5)
spawn(6, 47.1, 5.1)
spawn(18, 47.2, 5.2)
spawn(19, 47.3, 5.3)
spawn(20, 47.4, 5.4)
configurations[5] = { licenseName = 'MY CAR' }
configurations[6] = { partsTree = { children = {} }, parts = { licenseplate_design_2_1 = 'custom_design_2_1' } }
configurations[18] = platePart('user', 'license_plate_italy_2_1')
configurations[19] = platePart('user', 'license_plate_default_2_1')
configurations[20] = platePart('user-empty', '')
configurations[1] = platePart('default-empty', '')
plates.seed(1)
plates.update(nil, 0, send, budget, false)
T.check(#requests == 0, 'initial spawn waits for its georeferenced world')
plates.update(world, 1, send, budget, false)
T.check(#requests == 1 and #requests[1].coords == 6, 'only active untouched plates are batched')
answer({[48] = '75', [41.9] = '2A'})
plates.update(world, 2, send, budget, false)
T.check(#applied == 0, 'plate texture creation waits for frame budget')
open = true
plates.update(world, 3, send, budget, false)
T.check(#applied == 1, 'at most one plate in a frame')
plates.update(world, 4, send, budget, false)
T.check(#applied == 2 and not plates.hasWork(), 'foreign car and custom plates stayed unchanged')
local paths = {}
for _, r in ipairs(applied) do
  paths[r.id] = r.path
  T.check(r.value:match('^%u%u%-%d%d%d%-%u%u$') and not r.value:find('[IOU]'), 'valid French registration')
end
T.check(paths[1]:match('/json/user_license_plate_75%.sktemplate%.json$')
          and paths[2]:match('/json/user_license_plate_2A%.sktemplate%.json$'),
        'uses Paris and Corsica templates from the actual spawned positions')
objects[1].text = 'MY OWN PLATE'
plates.spawn(1)
plates.update(world, 4.1, send, budget, false)
T.check(#requests == 1 and #applied == 2, 'reloading an already assigned car gives the owner control')
objects[4].active = true
plates.activate(4)
plates.update(world, 5, send, budget, false)
answer({[45] = '69'})
plates.update(world, 6, send, budget, false)
T.check(#applied == 3 and applied[3].id == 4 and applied[3].path:find('plate_69', 1, true),
        'a pooled vehicle is handled at first activation')

spawn(7, 47, 5)
plates.update(world, 7, send, budget, false)
answer({[47] = '21'})
plates.update(world, 8, send, budget, false)
T.check(#applied == 3, 'missing department artwork is safe')

MPVehicleGE = { isOwn = function(id) return id == 9 end }
spawn(8, 48, 2)
spawn(9, 48.2, 2.3)
plates.update(world, 9, send, budget, true)
T.check(#requests[#requests].coords == 2 and requests[#requests].coords[1] == 48.2, 'only local BeamMP vehicles')
objects[9].text = 'MANUAL'
answer({[48.2] = '75'})
plates.update(world, 10, send, budget, true)
T.check(#applied == 3, 'license edited while the request was pending is preserved')
spawn(10, 48, 2)
plates.update(world, 11, send, budget, false)
local stale = requests[#requests].id
plates.remove(10)
spawn(10, 47.6, 5.6)
spawn(11, 45, 5)
plates.result({ id = stale, departments = { '75' } })
plates.update(world, 12, send, budget, false)
answer({[45] = '69'})
plates.update(world, 13, send, budget, false)
T.check(#applied == 4 and applied[4].id == 11 and applied[4].path:find('plate_69', 1, true),
        'an earlier reply cannot affect a destroyed or rebuilt vehicle')

spawn(12, 48, 2)
spawn(13, 48.1, 2.1)
spawn(14, 48.2, 2.2)
plates.replace(15)
spawn(15, 48.3, 2.3)
plates.replace(12)
plates.spawn(12)
objects[13].text = 'MY PLATE BEFORE REQUEST'
plates.update(world, 14, send, budget, false)
T.check(#requests[#requests].coords == 4, 'explicit replacement and manual text before a request cancel auto')
configurations[14] = platePart('user', 'user_license_plate_69_2_1')
plates.spawn(15)
answer({[48.2] = '75', [48.3] = '75'})
plates.update(world, 15, send, budget, false)
T.check(#applied == 4 and not plates.hasWork(), 'pending response preserves changed parts or a second spawn')

plates.reset()
spawn(10, 45, 5)
plates.update(world, 16, send, budget, false)
answer({[45] = '69'})
plates.update(world, 17, send, budget, false)
T.check(#applied == 5 and applied[5].id == 10, 'a new mission assigns plates to newly spawned vehicles')
T.done('test_regionalplates')
