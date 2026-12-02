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

T.done('Early French storefront façade placement')
