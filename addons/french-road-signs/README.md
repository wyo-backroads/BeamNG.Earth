# French road signs in BeamNG.Earth

On Windows, `tester_france.bat` starts the fork's world server and opens
BeamNG.drive through the standard launcher. This enables the launcher's
terrain swap and frame pacing optimizations on supported game builds.
For a server-only session, use `tester_france.bat --server-only`.
On Linux, run `BNE_EU_ROAD_DETAILS=on ./run_server.sh -- --regional-poles europe`.
Keep **Highway signs** enabled for the guide boards and **Trees** enabled
for the roadside safety boards. They all appear automatically as you drive.

If the earlier French road signs ZIP is still installed, deactivate it in
BeamNG.drive’s Mod Manager to avoid duplicate signs at the test sites.

## Test routes

| Test route | BeamNG.Earth map pin | Drive toward |
| --- | --- | --- |
| D301 / D941 | `50.452833, 2.563944` | Béthune exit, eastbound |
| D301 / D57 | `50.46210, 2.53701` | Houdain exit, southeastbound |
| A26 Exit 13 | `49.61057, 3.65141` | Reims, southeastbound |
| Calais A16 / A26 split | `50.9349, 1.8965` | Dunkerque, eastbound |
| Calais A216 shared advance signs | `50.9455024, 1.9047803` | A16, southbound |
| Calais A216 motorway end | `50.9535586, 1.9062196` | N216 and Calais-Port, northbound |
| Calais port roundabout diagram | `50.9545246, 1.9063308` | Exit 3 ramp and Calais-Port, northbound |
| Bordeaux A630 / A62 | `44.77822, -0.56630` | Exit 19, eastbound |
| Bordeaux A630 procedural stack | `44.780618, -0.578787` | Exit 18, east-southeast |
| Bordeaux A630 Exit 18 cantilever | `44.7832967, -0.5880527` | Exit 18, eastbound |
| Aire de Thouars Nord cantilever | `44.7804071, -0.5772593` | Thouars Nord, westbound |
| Villenave-d’Ornon roundabout directions | `44.7786634, -0.5723694` | Le Brucat, east-southeast |
| Haillicourt and Houdain country-road directions | `50.4637731, 2.5587949` | Junction, eastbound |
| A5 distance board | `48.22920, 4.17964` | Langres, eastbound |
| A11 130/110 rain reminder and safety corridor | `48.5116, 1.7640` | Chartres, westbound |
| A7 safety corridor | `45.4500, 4.8290` | Vienne, southbound |
| A10 safety corridor | `45.0420, -0.4475` | Virsac, northwestbound |

BeamNG.Earth fits supports to the loaded road. At Calais, the Exit 47 advance
stack sits above the two blue stacks on the A16/A26 split gantry. The actual
Exit 47 decision is farther ahead. On the A216 southbound outside Calais, the
500 m Tunnel sous la Manche board and the 1,000 m Dunkerque and Lille board
share a cantilever. Nearby advance signs on the same approach share a support
where there is room. At qualifying motorway forks, an estimated guardrail
starts beyond the green J14a beacon. The blue board with a red slash marks
the end of the motorway on both the A216 northbound mainline and the Exit 3
ramp. The fork also generates diagram guides and round blue keep-right arrows
at suitable roundabout approaches.

At Bordeaux, the advance boards use right-side cantilevers where the road and
shoulder can accommodate them.
On the A5, the photographed distances are shown at a reviewed test station.
Elsewhere, generated boards take destinations and kilometer values from the
road index.

The *corridor de sécurité* boards are planned at 300 m intervals on the A7,
A10, A11 and A62. The 130/110 rain reminder needs an explicitly mapped 130 km/h
dry limit. Both use the live road and skip shoulders with insufficient
clearance. [French trial sites](https://www.legifrance.gouv.fr/jorf/id/JORFSCTA000045570830)

## Development updates

The procedural signs are part of the fork’s world server. When merging a
later upstream `dev` build into `french-road-sign-addon`, run the French sign
checks in the quality gate before packaging the fork.

Run `python tools/build_french_motorway_safety.py` from the repository root to
rebuild the four safety models and lossless face sources. The regular installer
cooks the sources into mipmapped BC7 sRGB DDS textures. Typoroute L1 and D-DIN
are distributed under the SIL Open Font License. [Font notices](../../tools/fonts/town/NOTICE.md)
