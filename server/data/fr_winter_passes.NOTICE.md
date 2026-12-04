# French mountain-pass approaches

`fr_winter_passes.json.gz` uses named pass nodes, tagged elevations and the road alignments from OpenStreetMap contributors, under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). [OpenStreetMap copyright and attribution](https://www.openstreetmap.org/copyright)

The 166 records estimate suitable advance-warning positions on mapped approaches to 114 French passes. They depict a slippery-road warning with a frequent-ice plate. The builder selects up to two driving approaches per pass, skips roads tagged for seasonal closure, and prefers a readable section roughly 315 metres from the summit. Actual mounting checks the rendered road, verge, obstacles and mapped winter signs at tile generation. These records carry no equipment requirement.

Rebuild with `tools/build_fr_winter_passes.py` and the full production country border band file. Its docstring gives the Overpass query. The extracts cover the Alps, the Pyrenees, the Massif Central, the Jura and Vosges, and central Corsica. The bundle records the individual OSM timestamps and source pass IDs.
