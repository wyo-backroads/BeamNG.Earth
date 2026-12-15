# Replaying the French cliff audit

The offline tools are separate from the tester. They compare a frozen scene in two
server trees. No coordinates or output from the audit are used for streaming.
Follow [the sampling instructions](FR_CLIFF_SAMPLING.md) to prepare the input.
Keep both server trees, their matching release kernels and the regional data cache
available. Run these commands from the new repository with the test environment
in [CONTRIBUTING.md](../CONTRIBUTING.md).

Set `OLD` to the baseline tree, `CACHE` to the existing cache containing
`country_bands.bin`, `INPUT` to the frozen sample, and `OUT` to an empty evidence
directory. The two geometry workers use separate processes so imports and native
state cannot leak between versions. The source selector and audit tools come from
the new tree in both cases.

```sh
export OPENBLAS_NUM_THREADS=1 BNE_TELEMETRY=off
py=.venv/bin/python
split=dev
for stage in before after; do
  tree="$OLD"
  if [ "$stage" = after ]; then tree=.; fi
  "$py" tools/audit_fr_cliff.py "$stage" "$INPUT" "$OUT/paired" --tree "$tree" --regional "$CACHE" --split "$split"
  "$py" tools/audit_fr_shore.py "$stage" "$INPUT" "$OUT/shore" --tree "$tree" --split "$split"
done
"$py" tools/audit_fr_shore.py compare "$INPUT" "$OUT/shore" --split "$split" --preview all
"$py" tools/audit_fr_cliff.py compare "$INPUT" "$OUT/paired" --shore "$OUT/shore" --split "$split" --preview all
```

After freezing the changes, repeat the block with `split=held`. Run the last
command again with `--split both` for the final roll-up. To save render time,
replace `all` with a space-separated list of site IDs or omit `--preview`. The
controlled z15 and coarse z12 diagnostics use the same cliff commands on the two
additional source roots, each with a separate output directory. Keep those
repeated sites out of the regional totals. `--only` restricts an individual
replay. Use `--resume` only with the same frozen sources and code.

## What the measurements describe

* One zoom-17 geotile owns the cliff result at each sampled pin. The site centre
  can differ from the tile centre. The tool clips ground polylines at ±380 m so a
  remote feature endpoint cannot sample outside the frozen DEM. The local solve
  uses the project road plans, junction snaps, hairpin cores, vanilla batter fit
  with building-wall rays, and retaining-wall generator. Tagged bridge spans,
  building footprints and independent mapped walls supply additional exclusions.
  The audit omits regional corridor planning, measured road widths, entrances,
  deck profile solves and optional enrichment. The shoreline replay uses its own
  water model. Results at mixed cliff and water sites need a combined in-game check.
* Both natural cliffs and cuts run at normal detail with bundled assets and
  debugging off. Direct compact profiles require the frozen tiles at the requested
  fine zoom. An intentionally coarsened source cannot supply that evidence.
  Coverage uses the final decoded compiled near mesh at full detail. Rim and clearance
  work counts include aprons. Contacts are projected onto the quantized terrain
  receiver at a 1/64 m height quantum. The face and collision checks compare the
  full triangle multisets after the writer’s normal collision offset, up to 1 mm
  per horizontal axis. They check the shape references and payloads. In-game
  collision cooking, driving and cache reloads remain separate checks.
* Areas use projected unions at 25 cm pitch in the centred, integer-metre
  inscribed square. Covering the same ground twice cannot increase the measured
  footprint. Small patches are isolated 8-connected components from 1 to under
  25 m² clear of the crop edge. A patch is a review cue and may be a valid outcrop.
  The seam check independently assembles a neighbouring 16 m strip across the
  most populated clip plane in the same frame. It counts boundary vertices from
  both sides without a partner within 1 cm. A blank edge contributes no probes.
  This checks clipping and halo continuity, with no claim about other anchors.
* The clearance screen uses enclosing discs and elevation ranges for the final
  face triangles against ground-road capsules. For candidates with physical wall
  support, extra checks cover the full vehicle height and generated wall solids.
  `protected_m2` measures projected
  overlap on mapped buildings and bridge footprints. `mapped_wall_m2` uses a
  quarter-metre buffer on masonry centrelines with unknown heights. Built and
  cropland cover are coarse labels, so their overlaps require review.
* The gap screen samples a 2 m grid with at least 0.84 rise/run on both source
  and graded ground, gradient agreement of 0.85 or higher, compatible dry cover
  and a clear position. A skin hit covers at least a quarter of the cell. Runs
  must follow the predominant contour axis for 4–36 m with agreement of 0.8
  or higher and existing skin on both sides. Connected test runs count once,
  using their longest projected extent in metres. This is a conservative
  diagnostic for plausible breaks, sensitive to pixel phase, width, curvature
  and alignment. A free steep probe alone cannot establish exposed bedrock.
* `sites.csv` includes successful, zero-output and failed cases. `groups.csv`,
  `splits.csv` and `regions.csv` use site counts. `measurements.csv` sums
  physical and export measurements over comparable sites by group and split.
  Eligibility means actual
  selection or emission on either cliff run, or a qualifying line-bank cut for
  the hydrographic audit. An unchanged exclusion has limited support or an
  expected negative result. Cases without enough evidence remain undetermined.
  The second set of columns partitions outcomes into missing, failed, improved,
  regressed, unchanged and unresolved. A withdrawn angular overlay or added
  coverage on corroborated terrain can improve the measured condition. Net
  area alone cannot. Flagged losses, uncorroborated changes, selected faces
  without a final mesh and residual breaks need inspection. Controls count once
  even when evaluated by both tools. Check their separate shoreline fields.
* Previews show the same oblique and 1.5 m above-ground views in each pair.
  They use a software depth buffer, the drawn terrain diagonals and diagnostic
  colours. A clear road-centreline sightline is preferred where available.
  Camera coordinates in the table are local ENU offsets plus approximate
  latitude and longitude. These views omit distant tiles, contacts, water,
  buildings, rendered pavement, vegetation and client materials. They cannot
  establish final lighting, texture quality or game performance.
