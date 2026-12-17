-- Only compiled-in European drive IDs. No coordinates or commands from a network peer.
local M = {}
function M.find(id)
  if type(id) ~= "string" then return end
  local ok, list = pcall(jsonReadFile, '/lua/ge/extensions/beamngEarth/atlas-places.json')
  if not ok or not list or list.version ~= 1 then return end
  for _,p in ipairs(list.places) do
    if p.id == id and p.country == 'FR' and p.build == list.build and p.approved == true
        and p.spawn and p.spawn.width >= 5.5 and p.spawn.heading >= 0 and p.spawn.heading < 360 then
      return p
    end
  end
end

-- Ground alone isn't sufficient. Require a loaded nav link at this height and alignment,
-- a continuous static footprint and a free swept box around a passenger car.
function M.ready(st, api)
  local veh = getPlayerVehicle(0)
  if not veh or not map or not be or not castRayStatic or st.floorZ or not st.startHeading then return end
  local x,y = st.placeX,st.placeY
  local dx,dy = api.headingDir(st.startHeading,x,y)
  local ray = api.groundRay(st.placeZ)
  local z = ray(x,y)
  if not z or math.abs(z-st.placeZ+1)>1.35 then return end
  local a,b = map.findClosestRoad(vec3(x,y,z))
  local nodes = map.getMap().nodes
  local u,v = nodes[a],nodes[b]
  if not u or not v then return end
  local link = (u.links and u.links[b]) or (v.links and v.links[a])
  if not link then return end
  local p,q = u.pos,v.pos
  local ex,ey = q.x-p.x,q.y-p.y
  local n = math.sqrt(ex*ex+ey*ey)
  if n < 0.01 or math.abs(dx*ex+dy*ey)<n*0.93 then return end
  local t = math.max(0,math.min(1,((x-p.x)*ex+(y-p.y)*ey)/(n*n)))
  local f = math.sqrt((x-p.x-t*ex)^2+(y-p.y-t*ey)^2)
  local r = math.min(u.radius or link.inRadius or 0,v.radius or link.outRadius or 0)
  if f+1.1>r or math.abs(p.z+t*(q.z-p.z)-z)>1 then return end
  local bb = veh:getSpawnWorldOOBB():getHalfExtents()
  local w,l = math.max(bb.x+.2,1.14),math.max(bb.y+.4,2.9)
  if w*2>st.atlas.spawn.width or l>6 then return end
  for _,k in ipairs({-l,0,l}) do
    for _,j in ipairs({-w,0,w}) do
      local px,py = x+dx*k+dy*j,y+dy*k-dx*j
      local h = ray(px,py)
      if not h or math.abs(h-z)>.17+.095*math.abs(k) then return end
      local d = castRayStatic(vec3(px,py,h+.18),vec3(0,0,1),bb.z*2+.4)
      if d and d<bb.z*2+.39 then return end
    end
    for _,s in ipairs({-1,1}) do
      local d = castRayStatic(vec3(x+dx*k,y+dy*k,z+.63),vec3(s*dy,-s*dx,0),w+.12)
      if d and d<w+.11 then return end
    end
  end
  for i=0,be:getObjectCount()-1 do
    local obj = be:getObject(i)
    if obj and obj:getID()~=veh:getID() then
      local o = obj:getPosition()
      if (o.x-x)^2+(o.y-y)^2 < (l+15)^2 and math.abs(o.z-z)<5 then return end
    end
  end
  return z+1
end
return M
