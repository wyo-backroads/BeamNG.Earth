local T = dofile((arg[0]:match('^(.*)[/\\]') or '.') .. '/testlib.lua')
local watch = require('beamngEarth/resourcewatch')
local MiB, reads, gpuReads = 1048576, 0, 0
local lines = {}
function log(_, _, message) lines[#lines + 1] = message end

local game, free, vram = 6000, 12000, 4000
Engine = {
  Platform = {
    getMemoryInfo = function()
      reads = reads + 1
      return { processPhysUsed = game * MiB, osPhysAvailable = 16000 * MiB, osPhysUsed = (16000 - free) * MiB }
    end,
    getGPUInfo = function()
      gpuReads = gpuReads + 1
      return { memoryMB = 8017, name = 'a private adapter name' }
    end,
  },
  Render = { getVRAMUsage = function() return vram * MiB end },
}

watch.tick(0)
T.check(reads == 1 and #lines == 1, 'first sample is preserved in the game log')
T.check(watch.latest().gameMB == 6000 and watch.latest().freeMB == 12000 and watch.latest().vramMB == 4000,
  'memory available to the performance summary is read in MiB')
for t = 1, 4 do watch.tick(t) end
T.check(reads == 1 and #lines == 1, 'no reads or logs between samples')
game, free, vram = 6700, 11000, 4400
watch.tick(5)
game, free, vram = 6100, 0, 4250
watch.tick(10)
T.check(watch.latest().freeMB == 0 and #lines == 1, 'zero free RAM is kept and the log waits for its window')
game, free, vram = 6050, 11900, 4100
watch.tick(15)
T.check(reads == 4 and #lines == 2 and gpuReads == 1, 'one log per window and a cached adapter capacity')
T.check(lines[2]:find('game RAM high 6700 MiB', 1, true) and lines[2]:find('system free RAM low 0 MiB', 1, true)
  and lines[2]:find('VRAM high 4400 MiB of 8017 MiB', 1, true), 'the intermediate extrema survive until the log')
T.check(not table.concat(lines, '\n'):find('a private adapter name', 1, true), 'logs carry counters without hardware identity')
watch.tick(60)
T.check(#lines == 3 and not lines[3]:find('6700', 1, true), 'no catch-up burst or old peaks after a clock jump')

watch.reset()
Engine = {
  Platform = { getMemoryInfo = function() return { processPhysUsed = 0 / 0, availableBytes = 3072 * MiB } end },
  Render = { getVRAMUsage = function() error('private engine text') end },
}
watch.tick(0)
T.check(#lines == 4 and lines[4] == 'perf memory (sampled) system free RAM low 3072 MiB',
  'a new level can log immediately and omits invalid counters and private error text')
watch.reset()
Engine = nil
watch.tick(0)
T.check(#lines == 4 and next(watch.latest()) == nil, 'missing engine APIs stay quiet')

T.done('test_resourcewatch')
