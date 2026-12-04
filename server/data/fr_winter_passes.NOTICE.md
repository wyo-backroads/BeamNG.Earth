# French mountain-pass approaches

`fr_winter_passes.json.gz` uses named pass nodes, tagged elevations and the road alignments from OpenStreetMap contributors, under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). [OpenStreetMap copyright and attribution](https://www.openstreetmap.org/copyright)

The 47 records estimate suitable advance-warning positions on mapped approaches to 34 French passes. They depict a slippery-road warning with a frequent-ice plate. At each pass, the builder selects up to two driving approaches and prefers a readable section roughly 315 metres from the summit. Actual mounting checks the rendered road, verge, obstacles and mapped winter signs at tile generation. These records carry no equipment requirement.

Rebuild with `tools/build_fr_winter_passes.py` and a France border band file. Its docstring gives the Overpass query. The December 4 UTC extracts covered the southern Alps, the northern border highlands, the eastern Pyrenees, the Massif Central, the Jura and Vosges, and central Corsica. The bundle records the individual OSM timestamps and source pass IDs.
