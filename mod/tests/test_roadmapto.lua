-- luajit mod/tests/test_roadmapto.lua
-- The mod-owned binding matches the current and cached sidewalk patch slot.
-- On an older install that lacks it, the stock material can still be remapped.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
local S = dofile(dir .. '/stubs.lua')
local roads = require('beamngEarth/roads')
local function mat(mapTo)
  local m = { f = { mapTo = mapTo }, flushed = 0 }
  function m:getField(k) return self.f[k] end
  function m:setField(k, _, v) self.f[k] = v end
  function m:flush() self.flushed = self.flushed + 1 end
  function m:reload() end
  return m
end
local all = {}
for _, n in ipairs(roads.MAPTO_FIX) do all[n] = mat('unmapped_mat') end
T.check(all.repair1_west_coast_usa ~= nil, 'repair1 is in the fix list')
T.check(roads.fixMapTo(function(n) return all[n] end) == #roads.MAPTO_FIX, 'all fixed')
T.check(all.repair1_west_coast_usa.f.mapTo == 'repair1_west_coast_usa', 'mapTo is the name')
T.check(roads.fixMapTo(function(n) return all[n] end) == 0, 'second call changes nothing')
T.check(roads.fixMapTo(function() return nil end) == 0, 'missing material: nothing')
all.repair1_west_coast_usa = mat('unmapped_mat')
all.bne_sidewalk_repair = mat('repair1_west_coast_usa')
T.check(roads.fixMapTo(function(n) return all[n] end) == 0, 'mod material already binds the mesh slot')
T.check(all.repair1_west_coast_usa.f.mapTo == 'unmapped_mat' and all.repair1_west_coast_usa.flushed == 0,
  'a bundled binding leaves the stock material alone')
T.done('roadmapto')
