-- The original pack's 2D glyphs are cropped locally by the tester launcher.
-- Skia places the individual images, preserving the old plate's dimensions and lettering.
local M = {}
local PATH = 'vehicles/common/licenseplates/beamng_earth_fr/glyphs/'
local SCALE = 1.7
local layouts = {
  ['52-11'] = { width = 1024, maxLineWidth = 830, lines = { { 1, 9, 17.12 } } },
  ['30-15'] = { width = 740, maxLineWidth = 600, lines = { { 1, 3, 24.90 }, { 4, 9, 195.10 } } },
}

local function advance(char)
  return (char == ' ' or char == '-') and 28 or 58
end

function M.resolve(text, format, design)
  local layout = layouts[format]
  if not layout then return {} end
  text = tostring(text or ''):upper():gsub('[^A-Z0-9 %-]', ''):sub(1, 9)
  local suffix = design and design.name == 'BeamNG.Earth France CO' and '-light.png' or '.png'
  local nodes = {}
  for _, line in ipairs(layout.lines) do
    local first, last, top = line[1], math.min(line[2], #text), line[3]
    local units = 0
    for i = first, last do
      units = units + advance(text:sub(i, i))
    end
    if units > 0 then
      local scaleX = math.min(SCALE, layout.maxLineWidth / units)
      local left = (layout.width - units * scaleX) / 2
      for i = first, last do
        local char = text:sub(i, i)
        if char ~= ' ' then
          nodes['glyph' .. i] = {
            src = PATH .. char:byte() .. suffix,
            style = { position = 'absolute', left = left, top = top,
                      width = (char == '-' and 22 or 58) * scaleX, height = 89 * SCALE },
          }
        end
        left = left + advance(char) * scaleX
      end
    end
  end
  return { nodes = nodes }
end

return M
