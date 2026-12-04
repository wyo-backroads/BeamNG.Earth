# Mapped French winter road signs

This catalogue supplements the French regulatory signs with 114 mapped signs. It contains 106 A4 slippery-road warnings, four B26 chain signs, one B44 end-of-chain sign and three B58 winter equipment entries. The source query also checks for B59 exits. OpenStreetMap contributors provide the data under the Open Database License 1.0. [OpenStreetMap copyright and license](https://www.openstreetmap.org/copyright)

The Dresden Overpass mirror reported an OSM base timestamp of `2026-12-03T23:00:51Z`. The query covers metropolitan France and Corsica and checks all three supported direction tags. The existing catalogue builder filters the results to France and keeps a road ID when exactly one mapped motor road contains the node. The original tags, including any supplementary plates or direction, are preserved. [Dresden Overpass endpoint](https://ovp.dresel.systems/api/interpreter)

```overpass
[out:json][timeout:80];
node(41.20,-6.00,51.50,10.00)[~"^traffic_sign(:forward|:backward)?$"~"(^|[;,:[:space:]])(FR:)?(A4|B26|B44|B58|B59)([^A-Z0-9-]|$)",i]->.winter;
.winter out meta;
way(bn.winter)["highway"];
out body;
```

```sh
python tools/build_fr_regulatory_signs.py bne-fr-winter-signs-all.json \
  --country-bands /path/to/country_bands.bin \
  --snapshot 2026-12-03T23:00:51+00:00 --coverage national \
  --source-url https://ovp.dresel.systems/api/interpreter \
  --out server/data/fr_winter_signs.json.gz
```
