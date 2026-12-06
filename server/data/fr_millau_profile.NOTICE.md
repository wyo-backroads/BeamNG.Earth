# Millau Viaduct road profiles

The two carriageways come from the Overture Maps Foundation transportation release
2026-11-18.0, including OpenStreetMap data © OpenStreetMap contributors, available
under ODbL 1.0. They are Overture segments `227e5200-de35-438b-8e72-00c530aa60a1`
(southbound) and `62d20ba1-3841-4b19-b14a-8f509b62ad40` (northbound).
The profiles were solved by BeamNG.Earth's bridge profile solver from the complete
mapped spans. The end points match the adjoining road centrelines and the end
heights hold the pavement above the terrain shoulders. The deck heights blend
the existing solved curve toward a steady longitudinal grade. The ground
grading approaches meet the four deck ends.

The NPZ stores one array per carriageway in its driving direction. Each row
contains east, north and up metres in the BeamNG.Earth world frame anchored at
44.080° N, 3.022° E. The renderer transforms them into the requesting frame.

[Overture Maps licensing](https://docs.overturemaps.org/attribution/) ·
[OpenStreetMap attribution](https://www.openstreetmap.org/copyright)
