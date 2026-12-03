-- Exercise the bundled France-only business signs against Places API v1.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')

local queries, renders, labels = {}, {}, {}
local clears, preparations, drained = 0, 0, 0
package.loaded['beamngEarth/frBusinessSigns/placement'] = {
  MAX_DISTANCE = 300,
  prepare = function(_, places, buildings, _, catalog)
    T.check(#places == 1 and places[1].id == 'cafe' and places[1].category == 'cafe',
      'only eligible open stores reach placement')
    T.check(#buildings == 1 and buildings[1].id == 'building', 'the scoped building list reaches placement')
    T.check(catalog.cafe ~= nil, 'the French catalogue reaches placement')
    preparations = preparations + 1
    return places
  end,
  place = function(_, _, _, _, _, prepared)
    return {{ id = prepared[1].id, category = 'cafe', town = prepared[1].town }}
  end,
}
package.loaded['beamngEarth/frBusinessSigns/renderer'] = {
  clear = function() clears = clears + 1 end,
  replace = function(signs) renders[#renders + 1] = signs; return true end,
  hasWork = function() return true end,
  drainOne = function() drained = drained + 1; return false, 'test page import failure' end,
  stats = function() return {} end,
}
local catalog = { cafe = { 'known-cafe' } }
package.loaded['beamngEarth/frBusinessSigns/text'] = {
  labels = function(lang) labels[#labels + 1] = lang; return catalog end,
}

local pose = { lat = 50.70345, lon = 2.889, anchorLat = 50.7, anchorLon = 2.89,
  x = 0, y = 0, z = 3, ve = 0, vn = 0 }
beamngEarth_api = {
  version = function() return 1, 13 end,
  has = function() return true end,
  rebasing = function() return false end,
  ready = function() return true end,
  pose = function() return pose end,
  place = function() return { country = 'Belgium' } end,
  buildings = function(lat, lon, opts, cb)
    queries[#queries + 1] = { lat = lat, lon = lon, opts = opts, callback = cb }
    return #queries
  end,
}

local signs = require('beamngEarth/frBusinessSigns')
local rows = {
  { id = 'cafe', category = 'cafe', lat = 50.70345, lon = 2.889, open = 'open', town = 'Saint-Omer' },
  { id = 'closed', category = 'cafe', lat = 50.70346, lon = 2.889, open = 'permanently_closed' },
  { id = 'unrelated', category = 'bank', lat = 50.70347, lon = 2.889, open = 'open' },
}
local buildings = {{ id = 'building' }}

signs.onUpdate(1)
T.check(#queries == 0 and signs.status().phase == 'disabled', 'optional storefronts issue no Places request by default')
signs.setEnabled(true)
signs.onUpdate(1)
T.check(#queries == 1 and queries[1].opts.countryCode == 'FR', 'begin with a scoped Places request')
T.check(queries[1].opts.townSubtitles == nil, 'town subtitle disabled by default')
queries[1].callback({ places = rows, buildings = buildings, complete = true })
signs.onUpdate(1)
T.check(#renders == 0 and #labels == 0, 'an old server response without the country scope draws nothing')
T.check(#queries == 1, 'an unscoped response does not defeat the retry interval')

signs.onBeamNGEarthTeleported()
signs.onUpdate(1)
T.check(#queries == 2 and queries[2].opts.countryCode == 'FR', 'teleport makes a new scoped lookup')
queries[2].callback({ places = rows, buildings = buildings, countryCode = 'FR', complete = true })
signs.onUpdate(1)
T.check(#renders == 1 and #renders[1] == 1, 'render scoped data once')
T.check(labels[1] == 'fr' and renders[1][1].language == 'fr',
  'the French catalogue and face language ignore a stale status-bar country name')
T.check(not renders[1][1].town, 'a known locality remains hidden when disabled')

signs.onUpdate(6)
T.check(#renders == 1 and preparations == 1, 'unchanged idle world performs no fresh fits')
signs.onBeamNGEarthContentChanged({kinds = {collision = true}, x0 = 400, y0 = 400, x1 = 500, y1 = 500})
signs.onUpdate(1)
T.check(#renders == 1, 'distant collision edits do not rerun storefront fit')
signs.onBeamNGEarthContentChanged({kinds = {buildings = true}, x0 = -20, y0 = -20, x1 = 10, y1 = 20})
signs.onUpdate(1)
T.check(#renders == 2 and preparations == 1, 'nearby collision loading reuses prepared geography and refits')

signs.setTownSubtitle(true)
signs.onUpdate(1)
T.check(#queries == 3 and queries[3].opts.townSubtitles == true, 'enabling requests locality in the same scoped query')
queries[3].callback({ places = rows, buildings = buildings, countryCode = 'FR', complete = true })
signs.onUpdate(4)
T.check(renders[#renders][1].town == 'Saint-Omer', 'the stored verified town reaches the French face')
signs.setTownSubtitle(false)
signs.onUpdate(1)
T.check(not renders[#renders][1].town and #queries == 3, 'disabling removes subtitle with no new request')

local clearCount = clears
local renderCount = #renders
pose.lat = 55
signs.onUpdate(1)
T.check(clears > clearCount and #queries == 3, 'leaving the French map area clears the faces without a query')
queries[3].callback({ places = rows, buildings = buildings, countryCode = 'FR', complete = true })
signs.onUpdate(1)
T.check(#renders == renderCount and #queries == 3, 'an old callback cannot restore signs outside coverage')

pose.lat = 50.70345
beamngBusinessSigns = {}
signs.onUpdate(1)
T.check(#queries == 3 and #renders == renderCount, 'the standalone add-on owns signs when it is already active')
beamngBusinessSigns = nil
signs.onUpdate(1)
T.check(#queries == 4 and queries[4].opts.countryCode == 'FR', 'bundled signs resume after standalone unload')

T.check(signs.hasWork(), 'scheduled storefronts expose render work to the governor')
signs.drainOne()
T.check(drained == 1 and signs.status().rendererError == 'test page import failure',
  'a deferred import failure reaches the extension retry state')
clearCount = clears
signs.setEnabled(false)
queries[4].callback({ places = rows, buildings = buildings, countryCode = 'FR', complete = true })
signs.onUpdate(60)
T.check(clears > clearCount and #queries == 4 and #renders == renderCount and not signs.hasWork()
    and signs.status().phase == 'disabled', 'disabling cancels lookups and discards their late responses')
signs.setEnabled(true)
signs.onUpdate(1)
T.check(#queries == 5 and signs.status().enabled, 're-enable starts a fresh lookup immediately')

T.done('French business signs')
