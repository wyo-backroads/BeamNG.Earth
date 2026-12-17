-- Python verifies the DDS headers, mip payloads and hashes before publishing
-- the entire immutable directory. Confirm that this client sees that same set.
local M = { ready = false }
local previous, registered
local maps = {'source.color.dds', 'normal.normal.dds', 'ao.data.dds', 'roughness.data.dds',
              'coverage.data.dds', 'threshold.data.dds', 'contact.materials.json'}

local function size(path)
  local ok, n = pcall(function() return FS:fileSize(path) end)
  if ok and type(n)=='number' and n>0 then return n end
  local got, st = pcall(function() return FS:stat(path) end)
  if got and type(st)=='table' and st.filesize then return st.filesize end
  local bytes = readFile(path)
  return bytes and #bytes
end

local function inspect(kind, id, files)
  if type(id)~='string' or #id~=32 or not id:match('^[0-9a-f]+$') then return end
  local root = '/temp/beamngearth/shapes/cliff_'..kind..'_v2/'..id..'/'
  local stamp = jsonReadFile(root..'sources.json')
  if not stamp or stamp.generation~=id then return end
  for _, file in ipairs(files) do
    local n = stamp.sizes[file]
    if not n or n<128 or not FS:fileExists(root..file) or size(root..file)~=n then return end
  end
  return root
end

function M.directory(kind, id, files)
  local ok, root = pcall(inspect, kind, id, files)
  if ok then return root end
end

function M.configure(flags)
  M.ready = false
  previous = flags
  if not flags or not (flags.natural or flags.roadCuts) then return end
  local mode = flags.contactMode or 'A'
  if mode=='C' or mode=='D' then return end
  if mode=='B' then
    M.ready = scenetree.findObject('rocks_desert_ca') ~= nil
    if not M.ready then log('E','beamngEarth.cliffcontact','INVALID test B, stock rocks_desert_ca absent') end
    return
  end
  local root = M.directory('contact', flags.contactSet, maps)
  if root then
    if registered==root and scenetree and scenetree.findObject('bne_cliff_contact_strip') then
      M.ready = true
      return
    end
    local ok, result = pcall(loadJsonMaterialsFile, root..'contact.materials.json')
    M.ready = ok and result~=false and (not scenetree or scenetree.findObject('bne_cliff_contact_strip')~=nil)
    if M.ready then registered = root end
  end
  if not M.ready then
    log('W','beamngEarth.cliffcontact','Cliff contact material unavailable or incomplete. Restart the launcher to prepare it.')
  end
end

function M.onMissionStart()
  M.configure(previous)
end
return M
