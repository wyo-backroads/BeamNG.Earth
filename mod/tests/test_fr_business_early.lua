-- A loaded real façade can carry a sign before the building's collision data.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
local placement = require('beamngEarth/frBusinessSigns/placement')

local places = {{id = 'poi', category = 'bakery', lat = 201, lon = 9, town = 'Calais'}}
local buildings = {{id = 'building', outline = {{193, 0}, {215, 0}, {215, 20}, {193, 20}}}}
local labels = {bakery = {'Le Pain du Midi'}}
local expected = {{193, 0, 215, 0, 12.85, 193, 0, 215, 20}}
local pose = {x = 0, y = -4, z = 8}
local api = {toGame = function(x, y) return x, y end}
local ready, probes = false, 0
function vec3(x, y, z) return {x = x, y = y, z = z} end
function castRayStatic(origin, direction, reach)
  probes = probes + 1
  if not ready then return reach end
  if direction.z == -1 then return origin.z - 10 end
  return 3.5
end

local prepared = placement.prepare(api, places, buildings, pose, labels)
local function draw(faces) return placement.place(api, nil, nil, pose, labels, prepared, faces) end
local early = draw(expected)
T.check(#early == 1 and early[1].town == 'Calais' and probes == 0,
  'the matching drawn façade accepts mapped shop 200m ahead with no collision work')
T.near(early[1].y, -.035, 1e-9, 'panel seated immediately in front of the wall')
T.near(early[1].z, 12.85, 1e-9, 'the rendered wall height puts it above the door')
T.check(#draw({{193, 0, 215, 0, 12.85, 193, 0, 217, 20}}) == 0 and probes > 0,
  'a façade from a different host cannot replace proof')
T.check(#draw(nil) == 0, 'old cached tiles with no metadata still require collider confirmation')

probes, ready = 0, true
local fixed = draw(expected)
T.check(#fixed == 1 and fixed[1].y == early[1].y and fixed[1].z == early[1].z and probes == 0,
  'the sign stays put when collision finally goes live')
T.check(#draw(nil) == 1 and probes > 0, 'older tiles still place the sign once ordinary collision is ready')

T.check(not early[1].awning, 'old 9-field metadata never guesses a safe overhang')
expected[1][10] = 1.40
local shaded = draw(expected)
T.check(#shaded == 1 and shaded[1].awning == 1.40, 'historic awning uses serialized safe depth')
places[1].category = 'pharmacy'
labels.pharmacy = {'Pharmacie des Halles'}
local pharmacy = placement.prepare(api, places, buildings, pose, labels)
local blade = placement.place(api, nil, nil, pose, labels, pharmacy, expected)
T.check(blade[1] and blade[1].pharmacyBlade and not blade[1].awning, 'a verified pharmacy frontage can use a projecting cross')
expected[1][10] = nil
local flush = placement.place(api, nil, nil, pose, labels, pharmacy, expected)
T.check(flush[1] and not flush[1].pharmacyBlade, 'the display stays on the board where clearance is unknown')

local tenants = {
  {id = 'a', category = 'bakery', lat = 201, lon = 9},
  {id = 'b', category = 'bakery', lat = 203, lon = 9},
}
local shared = placement.prepare(api, tenants, buildings, pose, labels)
local left = {x = 192, y = -4, z = 8}
local right = {x = 216, y = -4, z = 8}
local graphReads = 0
map = {
  getMap = function() graphReads = graphReads + 1; return nil end,
  findClosestRoad = function() return nil end,
}
probes, ready = 0, false
local before = placement.place(api, nil, nil, left, labels, shared, expected)
local after = placement.place(api, nil, nil, right, labels, shared, expected)
T.check(#before == 2 and #after == 2 and before[1].id == after[2].id and before[2].id == after[1].id,
  'co-tenants remain nearest first when the vehicle moves past their shared frontage')
T.check(before[1].x == after[2].x and before[2].x == after[1].x and probes == 0 and graphReads == 0,
  'reversing camera priority preserves both exact sign slots without probing the road graph or collisions')
T.check(#placement.place(api, nil, nil, right, labels, shared) == 0 and probes > 0 and graphReads == 1,
  'a previously measured wall does not replace live proof after its visible tile goes away')

T.done('Early French storefront façade placement')
