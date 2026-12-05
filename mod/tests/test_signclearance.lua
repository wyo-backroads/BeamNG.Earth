-- luajit mod/tests/test_signclearance.lua
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
local geotile = require('beamngEarth/geotile')
local clear = require('beamngEarth/signclearance')

local function winter(code, x, y, z)
  return { kind = 'fr-winter-sign', code = code, pos = { x, y, z } }
end

-- Route des Sept Laux, D250. The terrain/vegetation replay placed the B58 and
-- the offending 18.89 m tree 1.2 m apart, with the tree rooted 0.39 m lower.
local lat, lon, h = 45.2704227, 5.9515182, 550
local gx, gy = geotile.tileOf(lat, lon)
local owner = geotile.key(gx, gy)
local frame = geotile.frameOf(owner)
local sx, sy, sz = frame:geodeticToWorld(lat, lon, h)
local tx, ty, tz = frame:geodeticToWorld(45.270412066, 5.951515796, h - .39)
local changed = clear.set(owner, frame, {
  winter('B58', sx, sy, sz),
  winter('B26', sx + 10, sy, sz),
  { kind = 'fr-work-sign', code = 'B59', pos = { sx - 10, sy, sz } },
  { kind = 'fr-winter-sign', code = 'B59', pos = {} },
  { kind = 'fr-mapped-sign', codes = { 'A4', 'B59' }, pos = { sx, sy + 10, sz } },
})
T.check(changed and changed[owner], 'B58 metadata refreshes the forest tile at D250')
local rows = clear.at(owner)
T.check(rows and rows[owner] and #rows[owner] == 2, 'only seasonal equipment boards with valid positions are indexed')
T.near(math.sqrt((tx - sx)^2 + (ty - sy)^2), 1.2, .03, 'replayed trunk distance from the post')
T.check(clear.hides(rows, 'deciduous', tx, ty, tz, 18.89), 'the existing tree covering the D250 B58 is removed')
T.check(clear.hides(rows, 'conifer', sx + 1.99, sy, sz, 10), 'tree inside the two-metre horizontal limit')
T.check(not clear.hides(rows, 'conifer', sx + 2.01, sy, sz, 10), 'tree beyond the two-metre limit stays')
T.check(not clear.hides(rows, 'conifer', sx + 1.5, sy + 1.5, sz, 10), 'the horizontal limit is circular')
T.check(not clear.hides(rows, 'deciduous', tx, ty, sz + 3.3, 18.89), 'trees entirely above the board stay')
T.check(not clear.hides(rows, 'deciduous', tx, ty, sz - 3, 4.2), 'trees ending below the board stay')
T.check(clear.hides(rows, 'deciduous', tx, ty, sz - 3, 4.3), 'trees growing up from below still clear the board')
T.check(clear.hides(rows, 'oak', sx, sy + 10, sz, 10), 'mapped B59 in a multi-face record also clears trees')
T.check(not clear.hides(rows, 'conifer', sx + 10, sy, sz, 10), 'chain signs have no clearing')
T.check(not clear.hides(rows, 'conifer', sx - 10, sy, sz, 10), 'wrong record kinds have no clearing')
for _, group in ipairs({ 'shrub', 'rock', 'lamp', 'fence', 'bale' }) do
  T.check(not clear.hides(rows, group, tx, ty, tz, 18.89), group .. ' is retained near the board')
end
T.check(clear.drop(owner)[owner] and not clear.at(owner), 'dropping the owning road tile restores its forest')
T.check(clear.drop(owner) == nil, 'dropping an absent road tile is a no-op')

-- A sign and tree may straddle a tile seam. Follow the real Mercator boundary
-- and test each clearing in the receiving forest tile's coordinate frame.
local east = geotile.key(gx + 1, gy)
local eastFrame = geotile.frameOf(east)
local midLat = geotile.centre(geotile.Z, gx, gy)
local _, _, _, seam = geotile.bounds(geotile.Z, gx, gy)
local dlon = .6 / (111320 * math.cos(math.rad(midLat)))
sx, sy, sz = frame:geodeticToWorld(midLat, seam - dlon, h)
tx, ty, tz = eastFrame:geodeticToWorld(midLat, seam + dlon, h)
changed = clear.set(owner, frame, { winter('B58', sx, sy, sz) })
T.check(changed and changed[owner] and changed[east], 'a seam clearing refreshes both forest tiles')
T.check(not changed[geotile.key(gx + 2, gy)], 'more distant forest tiles are untouched')
rows = clear.at(east)
local px, py, pz = eastFrame:geodeticToWorld(midLat, seam - dlon, h)
T.near(rows[owner][1][1], px, 1e-5, 'neighbor clearing has the correct east coordinate')
T.near(rows[owner][1][2], py, 1e-5, 'neighbor clearing has the correct north coordinate')
T.near(rows[owner][1][3], pz, 1e-5, 'neighbor clearing has the correct altitude')
T.check(clear.hides(rows, 'conifer', tx, ty, tz, 10), 'the tree across the boundary is removed')

clear.set(east, eastFrame, { winter('B59', tx, ty, tz) })
T.check(clear.at(east)[owner] and clear.at(east)[east], 'neighboring road owners can share one forest clearing cell')
changed = clear.drop(owner)
T.check(changed[owner] and changed[east] and not clear.at(east)[owner], 'owner drop refreshes both tiles without a stale entry')
T.check(clear.hides(clear.at(east), 'conifer', tx, ty, tz, 10), 'the other owner protects its sign after the drop')

changed = clear.set(east, eastFrame, { winter('B59', 0, 0, h) })
T.check(changed[owner] and changed[east] and not clear.at(owner), 'replacement refreshes old cells and removes the seam clearing')
T.check(not clear.hides(clear.at(east), 'conifer', tx, ty, tz, 10), 'trees at the old location can return after the move')
T.check(clear.hides(clear.at(east), 'conifer', 0, 0, h, 10), 'trees at the new location clear the replacement board')
changed = clear.reset()
T.check(changed[east] and not clear.at(east) and not clear.drop(east), 'reset releases all forest and road ownership state')

T.done('test_signclearance')
