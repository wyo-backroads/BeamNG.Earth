-- Run only inside tools/atlas_world_check.lua_client. Use the installed files,
-- including modScript, core, net and the real frame encoder and terrain consumer.
jsonDecode, jsonEncode = json.decode, json.encode
function dofile(name)
  local rel = name:gsub('^/', '')
  return assert(loadstring(assert(source[rel], rel), '@' .. rel))()
end
package.loaders[2] = function(name)
  local rel = 'lua/ge/extensions/' .. name .. '.lua'
  if source[rel] then return assert(loadstring(source[rel], '@' .. rel)) end
end
local failure
function log(level, _, text)
  if level == 'E' and text:find('message .* failed') then failure = text end
end
-- No stock BeamNG assets exist in this server fixture.
function jsonReadFile() return nil end
local memory = { ['/levels/beamng_earth/art/shapes/beamngEarth/cliff_materials.src.json'] = cliffSource }
function readFile(path) return memory[path] end
function writeFile(path, data) memory[path] = data end
FS.directoryCreate = function() return true end
local manual = {}
manualCount = 0
function setExtensionUnloadMode(name, mode)
  assert(mode == 'manual' and not manual[name])
  manualCount = manualCount+1
  manual[name] = name:gsub('_', '/')
  assert(source['lua/ge/extensions/' .. manual[name] .. '.lua'])
end
dofile('/scripts/beamng_earth/modScript.lua')
assert(manual.beamngEarth_core and manual.beamngEarth_settings)
package.loaded.socket = { gettime = os.clock, tcp = function()
  return { settimeout = function() end, connect = function() return 1 end,
    setoption = function() end, close = function() end,
    send = function(_, data, i, j) send(data:sub(i,j)); return j end,
    receive = function(_, n) return recv(n) end }
end }
FS.getUserPath = function() return userPath end
FS.fileExists = function(_, p) return source[p:gsub('^/', '')] ~= nil or checkFile(p) end
local create = TerrainBlock
function TerrainBlock()
  local obj = create()
  local import = obj.importMaps
  function obj:importMaps(path, ...)
    checkMap(path)
    return import(self, path, ...)
  end
  return obj
end
getPlayerVehicle = function() end
getAllVehicles = function() return {} end
commands = { isFreeCamera = function() return true end }
core_celestial = { setLocation = function() end }
guihooks = { trigger = function() end }
local ptr = function(v) return { [0] = v } end
ui_imgui = setmetatable({ Begin = function() return true end,
  BoolPtr = ptr, DoublePtr = ptr, FloatPtr = ptr, Button = function() return false end },
  { __index = function() return function() end end })
local core = require(manual.beamngEarth_core)
beamngEarth_core = core
captures = debug.getinfo(require('beamngEarth/trees').update, 'u').nups
assert(captures <= 60)
require('beamngEarth/ui').getLatLon = function() return lat,lon end
require('beamngEarth/statusbar').enabled = false
local group = scenetree.MissionGroup
scenetree.MissionGroup = nil
core.onExtensionLoaded()
core.onUpdate(.016,.016)
local net = require('beamngEarth/net')
assert(net.isConnected() and not net.isReady(), 'expected TCP before hello')
scenetree.MissionGroup = group
core.onClientStartMission()
assert(not core._state().pending and not core._state().autoTeleportDone)
function step()
  core.onUpdate(.016,.016)
  core.onPreRender(.016,.016)
  assert(not failure, failure)
  return core._state().anchorId ~= nil and core._state().block ~= nil
end
