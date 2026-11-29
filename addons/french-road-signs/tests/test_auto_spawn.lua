-- Run with luajit or texlua from the repository root.
-- Optional arguments select the host's Lua extension directory and the unpacked ZIP root.
local testDir = (arg[0]:match('^(.*)[/\\]') or '.')
local root = testDir .. '/../../..'
local client = arg[2] or testDir .. '/../client'
local T = dofile(root .. '/mod/tests/testlib.lua')
local S = dofile(root .. '/mod/tests/stubs.lua')
local host = arg[1] or root .. '/mod/beamng_earth/lua/ge/extensions'
package.path = host .. '/?.lua;' .. package.path
local geo = require('beamngEarth/geodesy')

local materialPath = '/art/shapes/bne_fr_d301_signs/main.materials.json'
local cataloguePath = '/art/shapes/bne_fr_d301_signs/reviewed_placements.json'
local assetPrefix = '/art/shapes/bne_fr_d301_signs/bne_fr_d301_signs_'
local near = { id = 'near', shape = 'd301_roadside', lat = 50.45125, lon = 2.55031, bearing = 90,
               road_offsets_x_m = { -6.8 } }
local nextSite = { id = 'next', shape = 'corridor_slow', lat = near.lat + 0.0056, lon = near.lon, bearing = 90 }
local far = { id = 'far', shape = 'a5_distance', lat = 48.182, lon = 4.168, bearing = 110 }
local calais = { id = 'calais', shape = 'calais_gantry_wide', lat = 50.933, lon = 1.88, bearing = 90,
                 road_offsets_x_m = { -16.90, -13.40, -7.52, -4.02, 4.02, 7.52 } }
local bordeaux = { id = 'bordeaux', shape = 'bordeaux_gantry_wide', lat = 44.80, lon = -0.52, bearing = 90,
                   road_offsets_x_m = { -17.89, -14.39, -10.89, -5.25, -1.75, 1.75, 5.25 } }
local catalogue = { format = 1, placements = { near, nextSite, far, calais, bordeaux } }
local assetFiles = {
  [materialPath] = true,
  [cataloguePath] = true,
}
for _, site in ipairs(catalogue.placements) do assetFiles[assetPrefix .. site.shape .. '.dae'] = true end
function FS:fileExists(path) return assetFiles[path] == true end
function jsonReadFile(path)
  T.check(path == cataloguePath, 'read the mounted catalogue by its namespaced path')
  if path == cataloguePath then return catalogue end
end
local materials = {}
function loadJsonMaterialsFile(path) materials[#materials + 1] = path end

local mode = {}
function setExtensionUnloadMode(name, value) mode[name] = value end
dofile(client .. '/scripts/bne_french_road_signs/modScript.lua')
T.check(mode.bneFrenchRoadSigns == 'manual', 'modScript registers the extension with the BeamNG mod manager')

-- The mod manager can start the extension in a game without BeamNG.Earth installed.
local scene = 'gridmap_v2'
function getCurrentLevelIdentifier() return scene end
local privateLoads = 0
local function forbidPrivateGeodesy()
  privateLoads = privateLoads + 1
  error('private BeamNG.Earth geodesy is unavailable')
end
package.loaded['beamngEarth/geodesy'] = nil
package.preload['beamngEarth/geodesy'] = forbidPrivateGeodesy
extensions = {}
local addon = dofile(client .. '/lua/ge/extensions/bneFrenchRoadSigns.lua')
if addon.onExtensionLoaded then addon.onExtensionLoaded() end
addon.onUpdate(1, 1)
T.check(#S.liveOf('TSStatic') == 0, 'a standalone install on a stock map is idle')
package.preload['beamngEarth/geodesy'] = nil
package.loaded['beamngEarth/geodesy'] = geo

local ground, connected, surface = false, false, false
local st = { inOurLevel = false }
beamngEarth_core = {
  _state = function() return st end,
  groundReady = function() return ground end,
}
package.loaded['beamngEarth/net'] = { isConnected = function() return connected end }
local api = require('beamngEarth/api')
extensions = { beamngEarth_api = api }
beamngEarth_api = api
if api.toGame then
  package.loaded['beamngEarth/geodesy'] = nil
  package.preload['beamngEarth/geodesy'] = forbidPrivateGeodesy
end

local surfaceHeight = 110
local raisedAtY, raisedBy, rays = nil, 0, 0
function castRayStatic(position, direction, distance)
  rays = rays + 1
  if direction.z < 0 and surface then
    local height = surfaceHeight + (raisedAtY and math.abs(position.y - raisedAtY) < 0.05 and raisedBy or 0)
    local hit = position.z - height
    if hit >= 0 and hit < distance then return hit end
  end
  return distance
end

local function visit(lat, lon, anchor)
  st.anchor = anchor or geo.newAnchor(lat, lon)
  local x, y = st.anchor:geodeticToWorld(lat, lon, surfaceHeight + 1)
  st.player = { x = x, y = y, z = surfaceHeight + 1, lat = lat, lon = lon, camera = true }
end
local function tick()
  addon.onUpdate(1, 1)
  addon.onUpdate(1, 1)
end
local function signs() return S.liveOf('TSStatic') end
local function oneSign(label)
  local objects = signs()
  assert(#objects == 1, label .. ': expected one TSStatic, got ' .. #objects)
  return objects[1]
end

visit(near.lat, near.lon)
tick()
T.check(#signs() == 0, 'a stock map never receives the Earth signs')
T.check(rays == 0, 'a stock map does not look for sign bases')

scene, st.inOurLevel, connected = 'beamng_earth', true, true
tick()
T.check(not api.ready() and #signs() == 0, 'an Earth scene without ready ground has no signs')

ground = true
addon.onBeamNGEarthWorldReady()
tick()
T.check(api.ready() and #signs() == 0, 'readiness alone cannot place sign bases over unloaded terrain')

surface = true
tick()
local first = oneSign('near the Rocade Minière fixture')
T.check(first.fields.shapeName == assetPrefix .. near.shape .. '.dae', 'spawn the correct nearby assembly')
T.check(first.fields.collisionType == 'None' and first.fields.decalType == 'None', 'preview props do not alter road physics')
T.check(first.canSave == false or first.fields.canSave == '0', 'the streamed prop cannot be saved into the map')
T.check(materials[1] == materialPath, 'load the namespaced materials before placing props')
local p = first:getPosition()
T.near(p.x, 0, 0.05, 'first anchor east coordinate')
T.near(p.y, 0, 0.05, 'first anchor north coordinate')
T.near(p.z, surfaceHeight, 0.10, 'prop base is on the terrain')
local xx, yy = geo.beamngRotate(first.rot.x, first.rot.y, first.rot.z, first.rot.w, 0, 1, 0)
T.near(xx, 1, 0.01, 'right-angle travel bearing points the prop into traffic')
T.near(yy, 0, 0.01, 'right-angle travel bearing has no north component')

tick()
T.check(oneSign('repeated update'):getID() == first:getID(), 'repeated frames do not duplicate or rebuild the prop')

visit(near.lat + 0.0024, near.lon, st.anchor)
tick()
T.check(#signs() == 2, 'nearby sites in range can coexist')
visit(near.lat, near.lon, st.anchor)
tick()
T.check(oneSign('returning to the first site'):getID() == first:getID(), 'an out-of-range neighbor is independently removed')

if api.rebasing then
  local before = rays
  st.rebasing = {}
  tick()
  T.check(rays == before and oneSign('while rebasing'):getID() == first:getID(),
    'a public rebase in progress leaves props and collider probes alone')
  st.rebasing = nil
end
local newAnchor = geo.newAnchor(near.lat + 0.020, near.lon + 0.035)
visit(near.lat, near.lon, newAnchor)
addon.onBeamNGEarthRebased()
T.check(#signs() == 0, 'the rebase hook clears props in the old frame immediately')
tick()
local rebased = oneSign('same site after a rebase')
local x, y = newAnchor:geodeticToWorld(near.lat, near.lon, 0)
T.near(rebased.pos.x, x, 0.10, 'rebase updates local east coordinate')
T.near(rebased.pos.y, y, 0.10, 'rebase updates local north coordinate')
local nx, ny = newAnchor:northAt(x, y)
xx, yy = geo.beamngRotate(rebased.rot.x, rebased.rot.y, rebased.rot.z, rebased.rot.w, 0, 1, 0)
T.near(xx, ny, 0.000001, 'true-north sample updates the bearing east component')
T.near(yy, -nx, 0.000001, 'true-north sample updates the bearing north component')

st.pending = { purpose = 'teleport' }
addon.onBeamNGEarthTeleported()
tick()
T.check(not api.ready() and #signs() == 0, 'teleport clears the old prop before sign placement resumes')
st.pending = nil
visit(far.lat, far.lon)
addon.onBeamNGEarthWorldReady()
tick()
T.check(oneSign('far site after teleport').fields.shapeName == assetPrefix .. far.shape .. '.dae',
        'the new anchor selects only its nearby site')

for _, site in ipairs({ calais, bordeaux }) do
  visit(site.lat, site.lon)
  for _, lane in ipairs(site.road_offsets_x_m) do
    raisedAtY = -lane  -- the model's local lateral x points south for eastbound traffic
    raisedBy = 2
    tick()
    T.check(#signs() == 0, string.format('%s: headroom is checked over lane at x=%.2f', site.id, lane))
  end
  raisedAtY = site == calais and 24.5 or 25.75
  raisedBy = 2
  tick()
  T.check(#signs() == 0, site.id .. ': reject uneven ground at the extended support')
  raisedAtY = nil
  tick()
  T.check(oneSign('safe ' .. site.id .. ' site').fields.shapeName == assetPrefix .. site.shape .. '.dae',
          site.id .. ': spawn the wide variant when its supports and lanes clear')
end

MPCoreNetwork = { isMPSession = function() return true end }
tick()
T.check(#signs() == 0, 'the local add-on does not place signs during a multiplayer session')
MPCoreNetwork = nil
tick()
oneSign('returning to single-player')

assetFiles[cataloguePath] = nil
tick()
T.check(#signs() == 0, 'unmounting the ZIP removes its active props')
assetFiles[cataloguePath] = true
tick()
oneSign('remounting the ZIP reloads its catalogue')

visit(far.lat + 0.3, far.lon)
tick()
T.check(#signs() == 0, 'leaving all site radii unloads the props')
visit(near.lat, near.lon)
tick()
oneSign('returning into range')
addon.onClientEndMission()
T.check(#signs() == 0, 'end of mission deletes its sign')

scene, st.inOurLevel = 'gridmap_v2', false
tick()
T.check(#signs() == 0, 'the extension stays loaded without leaking props into a stock map')
scene, st.inOurLevel = 'beamng_earth', true
addon.onBeamNGEarthWorldReady()
tick()
oneSign('another Earth mission')
addon.onExtensionUnloaded()
T.check(#signs() == 0, 'extension unload deletes its sign')

-- API 1.6 has the public transform but predates the rebase hook. It can omit the private module entirely.
local projected = {}
local transform = api.toGame or function(lat, lon) return st.anchor:geodeticToWorld(lat, lon, 0) end
beamngEarth_api = {
  version = function() return 1, 6 end,
  inWorld = api.inWorld, ready = api.ready, pose = api.pose,
  toGame = function(lat, lon)
    if lon == near.lon then projected[lat] = true end
    return transform(lat, lon)
  end,
}
package.loaded['beamngEarth/geodesy'] = nil
package.preload['beamngEarth/geodesy'] = forbidPrivateGeodesy
addon = dofile(client .. '/lua/ge/extensions/bneFrenchRoadSigns.lua')
visit(near.lat, near.lon)
tick()
oneSign('API 1.6 without a private module')
T.check(projected[near.lat] and projected[near.lat + 0.0001], 'public transform projects both sign and true north')
visit(near.lat, near.lon, newAnchor)
tick()
local polled = oneSign('API 1.6 rebase without an event')
T.near(polled.pos.x, x, 0.10, 'poll sees the new anchor without a rebase hook')
T.near(polled.pos.y, y, 0.10, 'poll places the sign in the new frame')
beamngEarth_api.toGame = function() return nil end
tick()
T.check(#signs() == 0, 'unavailable public coordinates remove the old prop')
T.check(privateLoads == 0, 'public API hosts never attempt a private geodesy require')

local legacyLoads = 0
beamngEarth_api.version = function() return 1, 5 end
beamngEarth_api.toGame = nil
package.preload['beamngEarth/geodesy'] = function() legacyLoads = legacyLoads + 1; return geo end
tick()
local legacy = oneSign('legacy v1 without public transform')
T.check(legacyLoads == 1, 'legacy host lazily loads its private geodesy fallback')
T.near(legacy.pos.x, x, 0.10, 'legacy fallback projects the sign in the current frame')
addon.onExtensionUnloaded()

T.done('French road sign auto placement')
