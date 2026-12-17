-- No engine objects or teleports. Exercise the actual gate used before final placement.
local dir = arg[0]:match('^(.*)[/\\]') or '.'
local A = dofile(dir .. '/../beamng_earth/lua/ge/extensions/beamngEarth/atlas.lua')
local checks = 0
local function check(v)
  checks = checks+1
  assert(v,'Atlas gate #'..checks)
end
local record={id='drive',approved=true,country='FR',build='4.2.2',spawn={width=7,heading=0}}
function jsonReadFile() return {version=1,build='4.2.2',places={record}} end
check(A.find('drive')==record)
check(not A.find('unknown'))
record.country='NZ'
check(not A.find('drive'))
record.country='FR'
record.approved=false
check(not A.find('drive'))
record.approved=true
function vec3(x,y,z) return {x=x,y=y,z=z} end
local veh={getID=function()return 1 end,getSpawnWorldOOBB=function()
  return {getHalfExtents=function()return vec3(.9,2,.8) end} end}
function getPlayerVehicle() return veh end
local st={placeX=0,placeY=0,placeZ=101,startHeading=0,atlas=record}
local api={headingDir=function()return 0,1 end,groundRay=function()return function()return 100 end end}
local g={nodes={{pos=vec3(0,-5,100),links={[2]={}},radius=3.5},{pos=vec3(0,5,100),radius=3.5}}}
map={getMap=function()return g end,findClosestRoad=function()return 1,2 end}
be={getObjectCount=function()return 0 end}
function castRayStatic(p,v,d)return d end
check(A.ready(st,api)==101)
st.placeZ=89
check(not A.ready(st,api))
st.placeZ=101
g.nodes[1].pos.z=94
check(not A.ready(st,api))
g.nodes[1].pos.z=100
g.nodes[1].radius=.9
check(not A.ready(st,api))
g.nodes[1].radius=3.5
be.getObjectCount=function()return 1 end
be.getObject=function()return {getID=function()return 2 end,getPosition=function()return vec3(2,0,100) end} end
check(not A.ready(st,api))
be.getObjectCount=function()return 0 end
function castRayStatic(p,v,d)return .4 end
check(not A.ready(st,api))
getPlayerVehicle=function()end
check(not A.ready(st,api))
print('Atlas gates passed',checks)
