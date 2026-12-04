local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
dofile(dir .. '/stubs.lua')
local plates = require('beamngEarth/regionalplates')

local mounted, glyphs, open = false, false, false
local objects, configurations, requests, applied = {}, {}, {}, {}
local stockDesign = 'vehicles/common/licenseplates/default/licensePlate-default.sktemplate.json'
local fileChecks = 0
FS = { fileExists = function(_, path)
  fileChecks = fileChecks + 1
  if path:find('/glyphs/', 1, true) then return glyphs end
  return mounted and not path:find('plate_21', 1, true)
end }
scenetree.findObjectById = function(id) return objects[id] end
core_vehicle_manager = { getVehicleData = function(id)
  if configurations[id] ~= false then return { config = configurations[id] or {} } end
end }
core_vehicles = {
  getVehicleLicenseText = function(vehicle) return vehicle.text end,
  setPlateText = function(value, id, path) applied[#applied+1] = { value = value, id = id, path = path } end,
}
local world = { worldToGeodetic = function(_, lat, lon) return lat, lon end }
local budget = { try = function() return open end, charge = function() end }
local function send(msg) requests[#requests+1] = msg; return true end
local function spawn(id, lat, lon, active)
  objects[id] = { text = 'STOCK', design = stockDesign, active = active ~= false,
    getDynDataFieldbyName = function(self, field) return field == 'licenseDesign' and self.design end,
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
spawn(100, 48, 2)
T.check(not plates.hasWork(), 'a mounted dependency waits for the generated glyphs')
plates.destroyed(100)
glyphs = true
plates.refreshPack()
spawn(1, 48, 2)
objects[1].text, objects[1].design = '', ''
spawn(2, 41.9, 8.7)
spawn(3, 51, 0)
spawn(4, 45, 5, false)
objects[4].text = ''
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
objects[1].text, objects[1].design = 'STOCK', stockDesign
plates.spawn(1)
plates.update(world, 1, send, budget, false)
T.check(#requests == 1 and #requests[1].coords == 6, 'late stock initialization and a duplicate spawn preserve lookup')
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
objects[4].text = 'STOCK'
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
configurations[12] = { licenseName = 'OLD VEHICLE' }
plates.replace(12)
plates.spawn(12)
objects[13].text = 'MY PLATE BEFORE REQUEST'
configurations[13] = { licenseName = objects[13].text }
plates.update(world, 14, send, budget, false)
T.check(#requests[#requests].coords == 4, 'defer the replacement load and retain manual text on a saved config')
configurations[12] = nil
configurations[14] = platePart('user', 'user_license_plate_69_2_1')
plates.changed(objects[15].text, 15, 'different-design')
answer({[48.2] = '75', [48.3] = '75'})
plates.update(world, 15, send, budget, false)
T.check(#applied == 4 and plates.hasWork(), 'preserve a changed part or a manual design with unchanged text')
answer({[48] = '75'})
plates.update(world, 15.5, send, budget, false)
T.check(#applied == 5 and applied[5].id == 12, 'Vehicle Selector replacement can get the regional plate on a reused ID')

plates.reset()
spawn(10, 45, 5)
plates.update(world, 16, send, budget, false)
answer({[45] = '69'})
plates.update(world, 17, send, budget, false)
T.check(#applied == 6 and applied[6].id == 10, 'a new mission assigns plates to newly spawned vehicles')

configurations[21] = false
spawn(21, 48, 2)
local before = #requests
plates.update(world, 18, send, budget, false)
T.check(#requests == before and plates.hasWork(), 'a vehicle waits while its config is still loading')
configurations[21] = nil
objects[21].text = ''
plates.update(world, 19, send, budget, false)
T.check(#requests == before and plates.hasWork(), 'wait for the engine to set the initial stock text')
objects[21].text = 'STOCK'
plates.update(world, 19.5, send, budget, false)
answer({[48] = '75'})
objects[21].design = 'manual-design'
plates.update(world, 20, send, budget, false)
T.check(#applied == 6, 'read back the active design even if the engine sends no license change hook')

spawn(22, 48, 2)
plates.update(world, 21, send, budget, false)
plates.destroyed(22)
spawn(22, 45, 5)
answer({[48] = '75'})
plates.update(world, 22, send, budget, false)
answer({[45] = '69'})
plates.update(world, 23, send, budget, false)
T.check(#applied == 7 and applied[7].id == 22 and applied[7].path:find('plate_69', 1, true),
        'an older reply cannot change the plate of a new object reusing the ID')

plates.reset()
spawn(23, 46.23264824, 6.52950406)
objects[23].text, objects[23].design = '', ''
spawn(24, 46, 5)
objects[24].text, objects[24].design = nil, ''
spawn(25, 47, 5)
objects[25].design = '/vehicles/common/licenseplates/custom/driver.sktemplate.json'
spawn(26, 49, 5)
objects[26].text, configurations[26] = '', { licenseName = 'SAVED PLATE' }
before = #requests
plates.update(world, 24, send, budget, false)
T.check(#requests == before, 'let an empty engine plate initialize and leave an existing custom design alone')
plates.update(world, 29, send, budget, false)
T.check(#requests == before + 1 and #requests[#requests].coords == 4,
        'look up automatic plates even if the stock plate never initialized')
answer({[46.23264824] = '74', [46] = '69'})
objects[24].text = 'MANUAL AFTER LOOKUP'
plates.update(world, 30, send, budget, false)
plates.update(world, 31, send, budget, false)
T.check(#applied == 8 and applied[8].id == 23 and applied[8].path:find('plate_74', 1, true),
        'the reported Haute-Savoie spawn gets its plate and a later manual text change is preserved')

plates.reset()
mounted = false
spawn(27, 45, 5)
T.check(not plates.hasWork(), 'vehicles awaiting the optional dependency do not schedule per-frame work')
local previousChecks = fileChecks
T.check(not plates.hasWork() and not plates.hasWork() and fileChecks == previousChecks,
        'FS availability is cached until the mount changes')
mounted = true
plates.refreshPack()
objects[27].design = '/vehicles/common/licenseplates/default/licensePlate-default-52-11.sktemplate.json'
T.check(plates.hasWork(), 'mounting the French artwork recovers already-spawned vehicles')
before = #requests
plates.update(world, 32, send, budget, false)
T.check(#requests == before + 1, 'recovered vehicle is looked up without respawning')
answer({[45] = '69'})
plates.update(world, 33, send, budget, false)
T.check(#applied == 9 and applied[9].id == 27, 'a late-mount lookup assigns the recovered plate once')

local first = applied[9]
objects[27].text, objects[27].design = first.value, first.path
plates.replace(27)
spawn(27, 46.23264824, 6.52950406)
objects[27].text, objects[27].design = first.value, first.path
plates.update(world, 34, send, budget, false)
plates.update(world, 35, send, budget, false)
answer({[46.23264824] = '74'})
plates.update(world, 36, send, budget, false)
T.check(#applied == 10 and applied[10].id == 27 and applied[10].path:find('plate_74', 1, true),
        'a new car in a reused object can replace the earlier automatic registration')

local streamingGovernor = require('beamngEarth/governor').new()
spawn(28, 45, 5)
plates.update(world, 37, send, streamingGovernor, false)
answer({[45] = '69'})
for frame = 1, 60 do
  streamingGovernor:beginFrame(plates.hasReady(), 16.7)
  plates.update(world, 37 + frame / 60, send, streamingGovernor, false)
end
T.check(#applied == 11 and applied[11].id == 28,
        'the real frame governor admits plates with no other streaming work')
T.done('test_regionalplates')
