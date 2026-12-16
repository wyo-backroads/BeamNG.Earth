//! Secondary vegetation from mapped patches, canopy structure, soil and corridor evidence.
//! Cells own half-open pieces of a common projected lattice. No neighbour requests or
//! additional caches here. The reservations are rebuilt from this cell's retained items.
use crate::vegclumps::mix;
use numpy::{ndarray::Array2, IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

/// Two-pass chamfer distance to the outside of the *drawn* carriageway mask, in decimetres.
/// The mask already includes walks, shoulders and the normal foliage clearance. Reuse this
/// transform for the existing edge pass in place of repeated whole-raster square dilations.
#[pyfunction]
pub fn landscape_bands<'py>(
    py: Python<'py>,
    road: PyReadonlyArray2<'py, u8>,
    metres_per_pixel: f64,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let (h, w) = (road.shape()[0], road.shape()[1]);
    let mask = road.as_slice()?;
    if w == 0 || h == 0 || !metres_per_pixel.is_finite() || metres_per_pixel <= 0. {
        return Err(PyValueError::new_err("invalid road raster"));
    }
    let step = (10. * metres_per_pixel).round().clamp(1., 255.) as u8;
    let diag = (10. * std::f64::consts::SQRT_2 * metres_per_pixel)
        .round()
        .clamp(1., 255.) as u8;
    let dist = py.detach(|| {
        let mut a = vec![255u8; mask.len()];
        if !mask.iter().any(|&r| r != 0) {
            return a;
        }
        for i in 0..a.len() {
            if mask[i] != 0 {
                a[i] = 0;
                continue;
            }
            let c = i % w;
            let mut d = if c > 0 {
                a[i - 1].saturating_add(step)
            } else {
                255
            };
            if i >= w {
                d = d.min(a[i - w].saturating_add(step));
                if c > 0 {
                    d = d.min(a[i - w - 1].saturating_add(diag));
                }
                if c + 1 < w {
                    d = d.min(a[i - w + 1].saturating_add(diag));
                }
            }
            a[i] = d;
        }
        for i in (0..a.len()).rev() {
            let mut d = a[i];
            if d == 0 {
                continue;
            }
            let c = i % w;
            if c + 1 < w {
                d = d.min(a[i + 1].saturating_add(step));
            }
            if i + w < a.len() {
                d = d.min(a[i + w].saturating_add(step));
                if c > 0 {
                    d = d.min(a[i + w - 1].saturating_add(diag));
                }
                if c + 1 < w {
                    d = d.min(a[i + w + 1].saturating_add(diag));
                }
            }
            a[i] = d;
        }
        a
    });
    Ok(Array2::from_shape_vec((h, w), dist)
        .unwrap()
        .into_pyarray(py))
}

// frlandscape.py: one raster, independent evidence bits. A reservation always wins.
const BLOCK: u16 = 1;
const SCRUB: u16 = 2;
const HEDGE: u16 = 4;
const MARGIN: u16 = 8;
const WATER: u16 = 16;
const WOOD: u16 = 32;
const TOWN: u16 = 64;
const PLANTED: u16 = 128;
const LINE: u16 = 256;
const HEATH: u16 = 512;
const UNKNOWN: u16 = 1024;
const QUIET: u16 = 2048;
const PASTURE: u16 = 4096;
const POCKET: u16 = 8192; // Narrow sloping strip. The finer grid replaces, never overlays, ordinary scatter.
const FINE: u16 = HEDGE | SCRUB | POCKET;

// Role IDs in frlandscape.LAYERS
const LOW: u8 = 1;
const BANK: u8 = 2;
const THICKET: u8 = 3;
const BOCAGE: u8 = 4;
const MEADOW: u8 = 5;
const RIVER: u8 = 6;
const EDGE: u8 = 7;
const GAP: u8 = 8;
const STRIP: u8 = 9;
const DRY: u8 = 10;
const SHRUB: u8 = 0;
const SAPLING: u8 = 1;
const SOIL: u8 = 2;
const POPLAR: u8 = 3;

struct Cell<'a> {
    flags: &'a [u16],
    road: &'a [u8],
    canopy: &'a [f32],
    cover: &'a [u8],
    slope: &'a [f32],
    stride: usize,
    w: usize,
    h: usize,
    pixel: f64,
    // x0, y0, projected pixel size; west, south, east, north
    grid: [f64; 3],
    bounds: [f64; 4],
}

impl Cell<'_> {
    fn pixel_at(&self, x: f64, y: f64) -> Option<usize> {
        let c = ((x - self.grid[0]) / self.grid[2]).floor() as isize;
        let r = ((self.grid[1] - y) / self.grid[2]).floor() as isize;
        self.idx(c, r)
    }
    fn idx(&self, c: isize, r: isize) -> Option<usize> {
        if c < 0 || r < 0 || c as usize >= self.w || r as usize >= self.h {
            None
        } else {
            Some((r as usize) * self.w + c as usize)
        }
    }

    // Eight short sight lines to nearby crowns. Stop at roads, water, gates, managed
    // parcels, exposed stone or missing heights. A mature tree across a road is not
    // evidence for closing a glade on this side of it.
    fn neighbours(&self, c: isize, r: isize) -> u8 {
        let mut n = 0;
        for (dx, dy) in [
            (1, 0),
            (0, 1),
            (-1, 0),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ] {
            let reach = if dx == 0 || dy == 0 { 9.0 } else { 6.4 };
            for d in 1..=(reach / self.pixel).round() as isize {
                let Some(p) = self.idx(c + dx * d, r + dy * d) else {
                    break;
                };
                if self.flags[p] & (BLOCK | UNKNOWN) != 0 {
                    break;
                }
                if self.canopy[p] >= 3.0 {
                    n += 1;
                    break;
                }
            }
        }
        n
    }

    // One byte per CHM pixel. A low plant can grow below a crown, never through a
    // trunk. The wider exclusion is for other trunks. These are ground metres.
    fn stamp(&self, taken: &mut [u8], p: usize, near: f64, far: f64) {
        let c = (p % self.w) as isize;
        let r = (p / self.w) as isize;
        let span = (far / self.pixel).floor().min(12.) as isize;
        for dy in -span..=span {
            for dx in -span..=span {
                let Some(q) = self.idx(c + dx, r + dy) else {
                    continue;
                };
                let d2 = (dx * dx + dy * dy) as f64 * self.pixel * self.pixel;
                if d2 <= far * far {
                    taken[q] |= if d2 <= near * near { 3 } else { 2 };
                }
            }
        }
    }

    fn generate(&self, existing: &[f64]) -> (Vec<f64>, Vec<usize>) {
        let mut taken = vec![0u8; self.w * self.h];
        for item in existing.chunks_exact(4) {
            if let Some(p) = self.pixel_at(item[0], item[1]) {
                self.stamp(
                    &mut taken,
                    p,
                    item[2].clamp(0.5, 2.5),
                    item[3].clamp(1., 5.),
                );
            }
        }
        let [west, south, east, north] = self.bounds;
        let mut out = Vec::new();
        // All candidate origins belong to exactly one reason or output row.
        let mut stats = vec![0usize; 12];
        // A tiny hedge in one corner must not incur a dense second pass over an
        // entire map cell. Index only the fine lattice columns touched by a patch
        // on each scanline, including partial pixel overlaps at the boundaries.
        for fine in [false, true] {
            if fine && !self.flags.iter().any(|m| m & FINE != 0) {
                break;
            }
            let step = if fine { 1.82 } else { 3.64 };
            let salt = if fine { 965 } else { 916 };
            for j in (south / step).floor() as i64..(north / step).ceil() as i64 {
                let mut start = (west / step).floor() as i64;
                let mut end = (east / step).ceil() as i64;
                if fine {
                    let [x0, y0, dx] = self.grid;
                    let top = ((y0 - (j + 1) as f64 * step) / dx).floor() as usize;
                    let bottom = ((y0 - j as f64 * step) / dx).ceil() as usize;
                    let mut left = self.w;
                    let mut right = 0;
                    for row in top..bottom.min(self.h) {
                        let range = &self.flags[row * self.w..(row + 1) * self.w];
                        if let Some(c) = range.iter().position(|m| m & FINE != 0) {
                            left = left.min(c);
                            right =
                                right.max(1 + range.iter().rposition(|m| m & FINE != 0).unwrap());
                        }
                    }
                    if left >= right {
                        continue;
                    }
                    start = start.max(((x0 + left as f64 * dx) / step).floor() as i64);
                    end = end.min(((x0 + right as f64 * dx) / step).ceil() as i64);
                }
                for i in start..end {
                    let rand = |s: u64| mix(i, j, salt + s);
                    let x = (i as f64 + 0.10 + 0.80 * rand(0)) * step;
                    let y = (j as f64 + 0.10 + 0.80 * rand(1)) * step;
                    if x < west || x >= east || y < south || y >= north {
                        continue;
                    }
                    let Some(p) = self.pixel_at(x, y) else {
                        continue;
                    };
                    let f = self.flags[p];
                    let mapped = f & (SCRUB | HEDGE) != 0;
                    let pocket = f & POCKET != 0;
                    if fine != (mapped || pocket) {
                        continue;
                    }
                    stats[0] += 1;
                    let road = self.road[p];
                    if f & BLOCK != 0 || road == 0 {
                        stats[1] += 1;
                        continue;
                    }
                    let lc = self.cover[p];
                    let unknown = f & UNKNOWN != 0;
                    if unknown {
                        stats[10] += 1;
                    }
                    // A mapped scrub patch on a small island of grass can be smaller
                    // than a 10m built-up pixel. Crop, rock, ice and water still win.
                    let strip = f & (TOWN | PLANTED) == (TOWN | PLANTED);
                    if !(matches!(lc, 10 | 20 | 30 | 90)
                        || (mapped && matches!(lc, 0 | 50))
                        || (strip && lc == 50))
                    {
                        stats[2] += 1;
                        continue;
                    }
                    let r = p / self.w;
                    let c = p % self.w;
                    let slope = self.slope
                        [(r / self.stride) * self.w.div_ceil(self.stride) + c / self.stride];
                    if !slope.is_finite() || slope > 0.85 {
                        stats[3] += 1;
                        continue;
                    }
                    if slope < 0. {
                        stats[11] += 1;
                    }
                    if taken[p] & 1 != 0 {
                        stats[4] += 1;
                        continue;
                    }
                    let h = self.canopy[p];
                    let under = h >= 3.;
                    let town = f & TOWN != 0;
                    let low = pocket || road <= 36 || f & QUIET != 0;
                    let woody = lc == 10 || lc == 20 || f & WOOD != 0;
                    let near = road <= 75;
                    let outer = road <= 205;
                    let wet = (f & WATER != 0 || lc == 90) && slope <= 0.38;
                    let line = f & LINE != 0;
                    if !mapped && (f & PASTURE != 0 || (unknown && !near && !wet && !strip)) {
                        stats[5] += 1;
                        continue;
                    }
                    let n = if !unknown
                        && (!under || woody)
                        && !town
                        && !mapped
                        && !pocket
                        && (woody || outer || wet || f & MARGIN != 0)
                    {
                        self.neighbours(c as isize, r as isize)
                    } else {
                        0
                    };
                    // Shared 12–45m drifts with smaller-scale noise. Mixed widths, not
                    // linear avenues on streams and unrelated open field perimeters.
                    let a = i.div_euclid(if fine { 8 } else { 4 });
                    let b = j.div_euclid(if fine { 8 } else { 4 });
                    let patch = 0.48 * mix(a, b, 780)
                        + 0.32 * mix(a.div_euclid(3), b.div_euclid(3), 781)
                        + 0.20 * rand(5);
                    // role, acceptance probability, allowable young-tree fraction
                    let (role, prob, trees) = if pocket {
                        // The coarse slope spans the road and the adjoining cliff. A
                        // short shrub may still fit a cut shelf after the final height
                        // arrives. Only stock low plants, no trunks or exposed stone.
                        (LOW, 0.50 + 0.39 * patch, 0.)
                    } else if f & HEDGE != 0 {
                        (BOCAGE, 0.92, if town { 0. } else { 0.048 })
                    } else if f & SCRUB != 0 {
                        let narrow = [(-2, 0), (2, 0), (0, -2), (0, 2)].iter().any(|(dx, dy)| {
                            self.idx(c as isize + dx, r as isize + dy)
                                .is_some_and(|q| self.flags[q] & SCRUB == 0)
                        });
                        (
                            THICKET,
                            if narrow { 0.76 } else { 0.10 + 0.64 * patch },
                            if town { 0. } else { 0.035 },
                        )
                    } else if town {
                        if f & PLANTED == 0 || !(near || woody || h >= 1.) {
                            stats[5] += 1;
                            continue;
                        }
                        (STRIP, 0.14 + 0.24 * patch, 0.)
                    } else if line && (f & MARGIN != 0 || woody || n > 0) {
                        // The mapped line already has a body, add only an occasional
                        // irregular emergent behind it if there is space for a crown.
                        (BOCAGE, 0.105, 1.)
                    } else if wet {
                        (
                            RIVER,
                            0.02 + 0.70 * patch * patch,
                            if woody || n > 0 { 0.12 } else { 0.035 },
                        )
                    } else if near {
                        (if low { LOW } else { BANK }, 0.22 + 0.57 * patch, 0.)
                    } else if outer && (woody || n >= 1 || slope >= 0.10) {
                        (
                            BANK,
                            0.04 + 0.53 * patch * patch,
                            if woody || n >= 2 { 0.13 } else { 0.02 },
                        )
                    } else if f & MARGIN != 0 {
                        if woody || n >= 2 {
                            (BOCAGE, 0.21 + 0.55 * patch, 0.10)
                        } else {
                            (MEADOW, 0.018 + 0.105 * patch, 0.)
                        }
                    } else if !under && n >= 5 && (lc == 10 || f & WOOD != 0) {
                        (GAP, 0.26 + 0.42 * patch, 0.35)
                    } else if lc == 20 || f & HEATH != 0 {
                        (
                            DRY,
                            0.012 + 0.40 * patch * patch,
                            if n > 0 { 0.048 } else { 0.006 },
                        )
                    } else if woody && (1..=6).contains(&n) {
                        (
                            EDGE,
                            0.024 + 0.57 * patch * patch,
                            if n >= 2 { 0.12 } else { 0.02 },
                        )
                    } else {
                        stats[5] += 1;
                        continue;
                    };
                    // Do not invent a stand in a data void. Keep a light version of
                    // independently evidenced low layers without a height/slope source.
                    let cautious = unknown || slope < 0. || lc == 0;
                    let thin = if cautious {
                        0.65
                    } else if !pocket && slope > 0.63 {
                        0.46
                    } else {
                        1.
                    };
                    let shade = if under && !pocket {
                        if mapped {
                            0.36
                        } else {
                            0.60
                        }
                    } else {
                        1.
                    };
                    if rand(2) >= prob * thin * shade {
                        stats[6] += 1;
                        continue;
                    }
                    let tree = rand(3) < trees
                        && taken[p] & 2 == 0
                        && !cautious
                        && !low
                        && h < 1.5
                        && !town
                        && road > 80
                        && slope < 0.52;
                    if line && !mapped && !tree {
                        stats[7] += 1;
                        continue;
                    }
                    let size = rand(4);
                    let (style, height) = if pocket {
                        (
                            SOIL,
                            if road <= 20 {
                                0.38 + 0.31 * size
                            } else {
                                0.50 + 0.63 * size
                            },
                        )
                    } else if tree {
                        match role {
                            RIVER if rand(9) < 0.65 => (POPLAR, 6. + 6. * size),
                            BOCAGE => (SAPLING, 4.5 + 5.5 * size),
                            _ => (SAPLING, 2.6 + 2.9 * size),
                        }
                    } else if low || cautious || role == MEADOW || slope > 0.63 {
                        let style = if !cautious
                            && road <= 75
                            && !wet
                            && !mapped
                            && !town
                            && slope < 0.63
                        {
                            SOIL
                        } else {
                            SHRUB
                        };
                        (
                            style,
                            0.32 + if road <= 20 || f & QUIET != 0 {
                                0.37 * size
                            } else {
                                0.71 * size
                            },
                        )
                    } else {
                        let height = match role {
                            BOCAGE if !town => 1.25 + 1.5 * size,
                            STRIP => 0.48 + 0.75 * size,
                            THICKET if town => 0.68 + 0.77 * size,
                            _ => 0.65 + 1.94 * size,
                        };
                        (SHRUB, height)
                    };
                    // A mapped root at a raster boundary belongs to the pixel centre
                    // tested by mask_polys. Never let jitter move it into an inner hole.
                    let boundary = mapped
                        && (-1..=1).any(|dy| {
                            (-1..=1).any(|dx| {
                                self.idx(c as isize + dx, r as isize + dy).is_none_or(|q| {
                                    self.flags[q] & (SCRUB | HEDGE | BLOCK) != f & (SCRUB | HEDGE)
                                })
                            })
                        });
                    let (x, y) = if boundary {
                        (
                            self.grid[0] + (c as f64 + 0.5) * self.grid[2],
                            self.grid[1] - (r as f64 + 0.5) * self.grid[2],
                        )
                    } else {
                        (x, y)
                    };
                    if x < west || x >= east || y < south || y >= north {
                        stats[8] += 1;
                        continue;
                    }
                    let rank = if mapped || role == BOCAGE {
                        0.04 + 0.67 * rand(6)
                    } else if near || tree {
                        0.09 + 0.79 * rand(6)
                    } else {
                        0.17 + 0.83 * rand(6)
                    };
                    out.extend_from_slice(&[
                        x,
                        y,
                        height,
                        rank,
                        role as f64,
                        style as f64,
                        under as u8 as f64,
                        lc as f64,
                    ]);
                    stats[9] += 1;
                    let (near_radius, far_radius) = if tree {
                        (1.30, 4.3)
                    } else if mapped || pocket {
                        (1.02, 1.40)
                    } else {
                        (1.28, 1.50)
                    };
                    self.stamp(&mut taken, p, near_radius, far_radius);
                }
            }
        }
        (out, stats)
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn landscape_cover<'py>(
    py: Python<'py>,
    masks: PyReadonlyArray2<'py, u16>,
    roads: PyReadonlyArray2<'py, u8>,
    canopy: PyReadonlyArray2<'py, f32>,
    cover: PyReadonlyArray2<'py, u8>,
    slopes: PyReadonlyArray2<'py, f32>,
    stride: usize,
    reserved: PyReadonlyArray2<'py, f64>,
    grid: [f64; 3],
    bounds: [f64; 4],
    pixel: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<usize>)> {
    let (h, w) = (masks.shape()[0], masks.shape()[1]);
    if w == 0
        || h == 0
        || stride == 0
        || roads.shape() != [h, w]
        || canopy.shape() != [h, w]
        || cover.shape() != [h, w]
        || slopes.shape() != [h.div_ceil(stride), w.div_ceil(stride)]
        || reserved.shape()[1] != 4
        || !(0.1..=8.0).contains(&pixel)
        || !(0.1..=12.).contains(&grid[2])
        || !grid.iter().chain(bounds.iter()).all(|v| v.is_finite())
        || bounds[2] - bounds[0] > 8192.
        || bounds[3] - bounds[1] > 8192.
    {
        return Err(PyValueError::new_err(
            "incompatible landscape grid, slope or reservations",
        ));
    }
    let cell = Cell {
        flags: masks.as_slice()?,
        road: roads.as_slice()?,
        canopy: canopy.as_slice()?,
        cover: cover.as_slice()?,
        slope: slopes.as_slice()?,
        stride,
        w,
        h,
        pixel,
        grid,
        bounds,
    };
    let reserved = reserved.as_slice()?;
    let (out, stats) = py.detach(|| cell.generate(reserved));
    Ok((
        Array2::from_shape_vec((out.len() / 8, 8), out)
            .unwrap()
            .into_pyarray(py),
        stats,
    ))
}
