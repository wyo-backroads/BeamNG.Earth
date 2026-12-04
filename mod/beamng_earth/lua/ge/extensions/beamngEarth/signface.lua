-- Textured traffic signs return headlights using BeamNG's opaque v1.5 Material.
local M = {}

function M.register(name, texture, fallbackColor)
  local m = scenetree.findObject(name)
  local path = texture or ''
  if m and tostring(m:getField('version', 0)) == '1.5'
      and (m:getField('baseColorMap', 0) or '') == path
      and (tonumber(m:getField('retroreflectivity', 0)) or 0) > 0 then
    return false
  end

  local existing = m ~= nil
  m = m or createObject('Material')
  m:setField('mapTo', 0, name)
  m:setField('version', 0, '1.5')
  m:setField('baseColorMap', 0, path)
  m:setField('baseColorFactor', 0, texture and '1 1 1 1' or fallbackColor)
  m:setField('roughnessFactor', 0, '0.45')
  m:setField('retroreflectivity', 0, '0.8')
  m:setField('useAnisotropic', 0, '1')
  if existing then
    pcall(function() m:flush() end)
    pcall(function() m:reload() end)
  else
    m.canSave = false
    m:registerObject(name)
  end
  return not existing
end

return M
