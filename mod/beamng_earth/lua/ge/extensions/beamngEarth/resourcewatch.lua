-- Recent resource pressure for native crash logs. Only the game's local log gets the aggregate line.
local M = { SAMPLE_S = 5, LOG_S = 15 }

local sampleAt, logAt = 0, 0
local sample, peaks = {}, {}
local capacity

local function read(method)
  if type(method) ~= 'function' then return nil end
  local ok, result = pcall(method)
  if ok then return result end
end

local function value(v)
  local n = tonumber(v)
  if n and n >= 0 and n < 2 ^ 53 then return n end
end

local function mib(bytes)
  local n = value(bytes)
  if n then return n / 1048576 end
end

local function counters()
  local p, r = Engine and Engine.Platform, Engine and Engine.Render
  local mem = read(p and p.getMemoryInfo)
  local vram = mib(read(r and r.getVRAMUsage))
  local game, free
  if type(mem) == 'table' then
    game, free = mib(mem.processPhysUsed), mib(mem.availableBytes)
    if free == nil then
      local total, used = value(mem.osPhysAvailable), value(mem.osPhysUsed)
      if total and used and total >= used then free = mib(total - used) end
    end
  end
  return { gameMB = game, freeMB = free, vramMB = vram and vram > 0 and vram or nil }
end

function M.reset()
  sampleAt, logAt = 0, 0
  sample, peaks = {}, {}
  capacity = nil
end

-- The existing opt-in performance summary reads this same sample.
function M.latest() return sample end

function M.tick(now)
  if now < sampleAt then return end
  sampleAt = now + M.SAMPLE_S
  sample = counters()
  if sample.gameMB then peaks.game = math.max(peaks.game or 0, sample.gameMB) end
  if sample.freeMB then peaks.free = math.min(peaks.free or math.huge, sample.freeMB) end
  if sample.vramMB then peaks.vram = math.max(peaks.vram or 0, sample.vramMB) end
  if now < logAt then return end
  logAt = now + M.LOG_S

  local fields = {}
  if peaks.game then fields[#fields + 1] = string.format('game RAM high %.0f MiB', peaks.game) end
  if peaks.free then fields[#fields + 1] = string.format('system free RAM low %.0f MiB', peaks.free) end
  if peaks.vram then
    if capacity == nil then
      local p = Engine and Engine.Platform
      local gpu = read(p and p.getGPUInfo)
      capacity = type(gpu) == 'table' and value(gpu.memoryMB) or false
    end
    local total = capacity and capacity > 0 and string.format(' of %.0f MiB', capacity) or ''
    fields[#fields + 1] = string.format('VRAM high %.0f MiB%s', peaks.vram, total)
  end
  if #fields > 0 and type(log) == 'function' then
    log('I', 'beamngEarth', 'perf memory (sampled) ' .. table.concat(fields, ', '))
  end
  peaks = {}
end

return M
