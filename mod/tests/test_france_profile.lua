-- Offline France tester profile: conflicting saved settings, restart-only overrides,
-- live comparisons and the next normal server in the same game process.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
dofile(dir .. '/stubs.lua')
local settings = require('beamngEarth/settings')
local trees = require('beamngEarth/trees')
local lights = require('beamngEarth/nightlights')
local saved = {
  version = 5, quality = 'low', trees = 'low', propDistance = 'farther', rocks = false, roads = false,
  naturalCliffs = false, cliffRoadCuts = false, cliffTextures = '4k', townFarmConstructionProps = false,
  highwaySigns = false, roadSigns = false, directionSigns = false, maxRamGb = '3', expRoadRevamp = false,
  telemetry = false, expVegOverhaul = false, expEuScenery = false, terrainShadows = false, streetLampBeam = 62,
  powerPlants = false, distantTraffic = true,
}
local writes, writable = 0, true
function jsonReadFile() return saved end
function jsonWriteFile(path, data)
  if not writable then return false end
  writes, saved = writes + 1, data
  return true
end
FS = { fileExists = function() return true end }
local hello = {
  sessionId = 'fr-a', vegOverhaul = true, cliffs = { available = true },
  frTester = { profile = 'quality', maxRamGb = 'auto' },
  startSettings = { naturalCliffs = true, cliffRoadCuts = true, cliffTextures = 'bundled', cliffDetail = 'high',
    groundSource = 'photos', expRoadRevamp = true, roadSigns = true, telemetry = true, expEuScenery = true,
    serverPriority = 'invalid', airTrafficConsent = 1 },
  startFixed = { 'naturalCliffs', 'cliffRoadCuts', 'cliffTextures', 'cliffDetail', 'groundSource', 'expRoadRevamp',
    'roadSigns', 'expEuScenery', 'serverPriority', 'telemetry', 'airTrafficConsent' }
}
local errors = {}
function log(level, _, text)
  if level == 'W' or level == 'E' then errors[#errors + 1] = text end
end
settings.onExtensionLoaded()
local initial = settings.getAll()
settings.franceSession(hello)
local f, g = settings.getAll(), settings.serverGraphics()
T.check(f.quality == 'custom' and trees.quality == 'high' and trees.distance == 'normal' and trees.propDistance == 'normal',
  'high density with bounded distances')
T.check(f.groundCover and f.groundCoverDensity == 'high' and f.rocks and f.townFarmConstructionProps and f.powerPlants,
  'scenery switches from a saved Low preset')
T.check(g.lodScale == 1.3 and g.lodPx == 0 and g.treeScale == 1 and g.buildingScale == 1.5 and g.viewM == 0,
  'server graphics uses high detail, horizon, standard reach and far buildings')
T.check(g.photoPx == 2048 and f.limitGroundUploads and f.softTerrainSwaps and f.terrainShadows, 'ground streaming')
T.check(f.groundGrid == '1' and f.groundSource == 'photos' and f.expVegOverhaul and f.expEuScenery,
  'actual server vegetation, scenery and ground generation')
T.check(f.naturalCliffs and f.cliffRoadCuts and f.cliffDetail == 'high' and f.cliffTextures == 'bundled', 'cliffs')
T.check(f.roads and f.roadDetail == 'full' and f.expRoadRevamp and f.highwaySigns and f.roadSigns and f.directionSigns
  and not f.townSigns, 'one French sign family, full road detail')
T.check(f.nightLights == 'normal' and lights.LIGHTS_MAX == 128 and f.streetLampBrightness == 85 and f.streetLampGlow == 75
  and f.streetLampBeam == 100 and not f.distantTraffic, 'light budget')
T.check(f.maxRamGb == 'auto' and settings.maxRamGb() == 0 and f.serverPriority == initial.serverPriority,
  'reset stale memory cap and reject invalid enums')
T.check(not f.telemetry and f.airTrafficConsent == initial.airTrafficConsent and not f.runtimeProfiler,
  'no elevation of privacy / debugging settings')
T.check(settings.uiState().status.frTester == 'quality', 'active profile identified on the settings page')
T.check(not settings.uiSet('expRoadRevamp', false).ok and settings.get('expRoadRevamp'), 'fixed generation switch')
T.check(settings.uiSet('roadSigns', false).ok and settings.uiSet('streetLampBeam', 128).ok, 'live comparison knobs')
settings.franceSession(hello)
settings.onExit()
T.check(writes == 0 and not settings.get('roadSigns') and settings.get('streetLampBeam') == 128,
  'reconnect preserves comparison values without persistence')
T.check(settings.uiSet('quality', 'low').ok and trees.quality == 'low' and settings.get('groundGrid') == '1'
  and settings.get('cliffDetail') == 'high' and writes == 0, 'temporary comparison keeps fixed generation settings')
settings.uiReset()
T.check(writes == 0 and trees.quality == 'high' and settings.get('roadSigns') and settings.get('streetLampBeam') == 100,
  'restore launcher profile without changing the file')
T.check(settings.uiSet('cacheCapGb', 67).ok and writes == 1 and saved.cacheCapGb == 67,
  'explicit unrelated changes remain saveable')
for _, k in ipairs({ 'roadSigns', 'directionSigns', 'highwaySigns', 'roads', 'trees', 'groundGrid', 'quality',
  'cliffDetail', 'maxRamGb', 'expRoadRevamp', 'streetLampBeam', 'expEuScenery', 'naturalCliffs', 'expVegOverhaul' }) do
  T.check(saved[k] == initial[k], 'ordinary file preserved: ' .. k)
end
writable = false
settings.uiSet('cacheCapGb', 77)
T.check(settings.get('expEuScenery') and settings.get('groundGrid') == '1', 'unrelated write failure keeps the profile')
writable = true
settings.onExtensionLoaded()
T.check(settings.get('streetLampBeam') == 100 and settings.get('expEuScenery'), 'extension load order')
settings.uiSet('streetLampBeam', 59)
hello.sessionId = 'fr-b'
settings.franceSession(hello)
T.check(settings.get('streetLampBeam') == 100, 'new tester session reapplies initial settings')
settings.franceSession({ sessionId = 'ordinary' })
for k, v in pairs(initial) do
  if k ~= 'cacheCapGb' then T.check(settings.get(k) == v, 'normal server restores ' .. k) end
end
T.check(settings.get('cacheCapGb') == 67 and trees.quality == 'low' and settings.uiState().status.frTester == nil,
  'normal server, latest saved cache cap')
hello.frTester.profile = 'saved'
settings.franceSession(hello)
T.check(trees.quality == 'low' and writes == 1, 'manual profile opt-out')
T.check(#errors == 0, 'no apply warnings: ' .. table.concat(errors, ', '))
T.done('test_france_profile')
