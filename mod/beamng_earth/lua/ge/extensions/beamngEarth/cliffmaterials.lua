-- Load only the enabled material families. The authored maps live in the mod;
-- optional stock-derived ground detail lives in the player's private cache.
local M = {}
local SOURCE = '/levels/beamng_earth/art/shapes/beamngEarth/cliff_materials.src.json'
local ROOT = '/temp/beamngEarth/shapes/'
local GROUND = ROOT..'cliff_ground_v1/'
local DETAIL = {
  detailMap = 'detailBaseColorMapStrength', detailNormalMap = 'detailNormalMapStrength',
  ambientOcclusionDetailMap = 'detailAoMapStrength', roughnessDetailMap = 'detailRoughnessMapStrength',
}

local function enabled(name, flags)
  if name:find('roadcut_arid', 1, true) then return flags.natural or flags.roadCuts end
  if name:find('roadcut', 1, true) then return flags.roadCuts end
  return flags.natural
end

function M.configure(flags)
  if not flags or not (flags.natural or flags.roadCuts) then return end
  local text = readFile(SOURCE)
  local ok, materials = pcall(jsonDecode, text or '')
  if not ok or type(materials) ~= 'table' then
    log('E', 'beamngEarth.cliffmaterials', 'Cliff materials are unavailable; reinstall the mod with the cliff flags enabled.')
    return
  end
  local ground = require('beamngEarth/cliffcontact').directory('ground', flags.groundSet,
    {'detail.data.dds','normal.normal.dds','ao.data.dds','roughness.data.dds'})
  local selected = {}
  for name, material in pairs(materials) do
    if enabled(name, flags) then
      do
        for _, stage in ipairs(material.Stages or {}) do
          for map, strength in pairs(DETAIL) do
            if type(stage[map]) == 'string' and stage[map]:sub(1, #GROUND) == GROUND then
              if ground then
                local name = stage[map]:sub(#GROUND+1)
                stage[map] = ground..(name=='normal.dds' and 'normal.normal.dds' or name)
              else
                stage[map], stage[strength] = '', 0
              end
            end
          end
        end
      end
      selected[name] = material
    end
  end
  if not ground then
    log('W', 'beamngEarth.cliffmaterials', 'Private ground detail is unavailable; using authored cliff maps without that decoration.')
  end
  local path = ROOT..'cliff_session_'..(ground and flags.groundSet or 'base')
    ..(flags.natural and '_n' or '')..(flags.roadCuts and '_r' or '')..'.materials.json'
  local encoded = jsonEncode(selected)
  FS:directoryCreate(ROOT, true)
  if readFile(path) ~= encoded then writeFile(path, encoded) end
  if readFile(path)~=encoded then
    log('E','beamngEarth.cliffmaterials','Incomplete session material file')
    return
  end
  if M.registered==encoded and scenetree then
    local present = true
    for name in pairs(selected) do
      if not scenetree.findObject(name) then present=false; break end
    end
    if present then return end
  end
  if loadJsonMaterialsFile(path)~=false then M.registered=encoded end
end

return M
