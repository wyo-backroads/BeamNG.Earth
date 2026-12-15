//! Local, scale-aware evidence for independent ribs too small for cliff_select.
//! No component-wide admission. Each emitted cell needs its own compatible run.
use crate::cliffselect::{grow, neighbours, sample};
use crate::dm::Dm;
use numpy::{
    ndarray::Array2, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::{BTreeMap, VecDeque};

#[derive(Default, Clone, Copy)]
struct Profile {
    normal: [f64; 2],
    grade: f64,
    level: f64,
    relief: f64,
    core: bool,
    bare: bool,
    guarded: bool,
    canopy: bool,
}

fn slope(angle: f64) -> f64 {
    angle.to_radians().dtan()
}

impl Profile {
    // Reject a drainage, a change of facing or a vegetation break. A
    // plausible grade alone cannot connect two different steps in a fold.
    fn matches(self, other: Self, x: f64, y: f64) -> bool {
        let [u, v] = self.normal;
        let [a, b] = other.normal;
        let rise = 0.5 * ((u * x + v * y) * self.grade + (a * x + b * y) * other.grade);
        self.canopy == other.canopy
            && u * a + v * b >= 0.84
            && self.relief.min(other.relief) >= 0.4 * self.relief.max(other.relief)
            && (other.level - self.level - rise).abs() <= 1.6 + 0.18 * (x.abs() + y.abs())
    }
}

struct Grid<'a> {
    source: &'a [f64],
    drawn: &'a [f64],
    mid: &'a [f64],
    cover: &'a [u8],
    blocked: &'a [bool],
    mapped: Option<&'a [bool]>,
    w: usize,
    h: usize,
    dx: f64,
    dy: f64,
}

impl Grid<'_> {
    // Return a reason for every cell even if it never reaches the run test.
    // 1 clearance, 2 cover, 3 town, 4 missing/grading, 5 slope/aspect,
    // 6 profile, 7 no run, 8 confirmed. No water-labelled cell is eligible.
    fn profile(
        &self,
        i: usize,
        city: &[bool],
        inner: &[bool],
        precise: bool,
        attached: bool,
    ) -> Result<Profile, u8> {
        let (w, dx, dy) = (self.w, self.dx, self.dy);
        let (x, y) = (i % w, i / w);
        let v = y * (w + 1) + x;
        let corners = [v, v + 1, v + w + 1, v + w + 2];
        let c = self.cover;
        if self.blocked[i] {
            return Err(1);
        }
        if !corners
            .iter()
            .all(|&j| matches!(c[j], 10 | 20 | 30 | 60 | 100))
        {
            return Err(2);
        }
        let town = corners.iter().any(|&j| city[j]);
        if town && (!precise || corners.iter().any(|&j| inner[j])) {
            return Err(3);
        }
        let (z, d) = (self.source, self.drawn);
        if !corners.iter().all(|&j| (z[j] - d[j]).abs() <= 2.0) {
            return Err(4);
        }
        let gradient = |a: &[f64]| {
            [
                ((a[v + 1] - a[v]) + (a[v + w + 2] - a[v + w + 1])) / (2.0 * dx),
                ((a[v + w + 1] - a[v]) + (a[v + w + 2] - a[v + 1])) / (2.0 * dy),
            ]
        };
        let [gx, gy] = gradient(z);
        let grade = gx.dhypot(gy);
        let [ax, ay] = gradient(d);
        let actual = ax.dhypot(ay);
        if grade < slope(43.) || actual < slope(42.) || gx * ax + gy * ay < 0.9 * grade * actual {
            return Err(5);
        }
        let (u, t) = (gx / grade, gy / grade);
        let mapped = self.mapped.is_some_and(|mask| mask[i]);
        let bare = mapped || corners.iter().all(|&j| c[j] == 60);
        let canopy = corners.iter().any(|&j| c[j] == 10);
        let guarded = town || (!mapped && canopy);
        let mid = self.mid[i];
        let at = |r: f64| {
            sample(
                z,
                w + 1,
                self.h + 1,
                x as f64 + 0.5 + u * r / dx,
                y as f64 + 0.5 + t * r / dy,
            )
        };
        // The additional midpoint is sampled from the original DEM, never
        // from the tessellated skin. Both halves must rise in the same sense.
        let (lo, hi) = (at(-4.), at(4.));
        if !mid.is_finite()
            || !(mid - lo >= 1.0 && hi - mid >= 1.0)
            || (mid - at(0.)).abs() > 2.5 + grade
        {
            return Err(6);
        }
        let relief = hi - lo;
        let drop = if guarded {
            10.
        } else if bare {
            4.
        } else {
            6.
        };
        if relief < drop {
            return Err(6);
        }
        // Seek a break on each side within 16 m. Allow the rounded foot of
        // a taller wall, but reject a second riser, a spike or an open plane.
        let shoulder = |sign: f64, mut prev: f64| {
            for r in [8., 12., 16.] {
                let next = at(sign * r);
                let rise = sign * (next - prev);
                if !rise.is_finite() || rise < -1.25 {
                    return false;
                }
                if rise <= 4. * (0.46 * grade).min(0.85) {
                    return true;
                }
                prev = next;
            }
            false
        };
        // The shoulders bound independent ribs. A member of a taller wall
        // instead needs explicit connectivity to the already selected rock.
        if !attached && (!shoulder(-1., lo) || !shoulder(1., hi)) {
            return Err(6);
        }
        let core = grade.min(actual)
            >= slope(if guarded {
                61.
            } else if bare {
                50.
            } else {
                55.
            });
        Ok(Profile {
            normal: [u, t],
            grade,
            // The independent midpoint verifies the two half profiles.
            // Compare adjacent grades at their own measurement scale. A
            // subcell ledge can otherwise look like a jump between two
            // coarse cells even though the shared edges agree.
            level: if attached { at(0.) } else { mid },
            relief,
            core,
            bare,
            guarded,
            canopy,
        })
    }

    // Trace a short tangent in each direction. The dominant axis advances
    // strictly, so this cannot double back or jump over a missing cell.
    fn run(&self, i: usize, profiles: &[Profile]) -> bool {
        let p = profiles[i];
        let [u, t] = p.normal;
        let vertical = u.abs() * self.dy >= t.abs() * self.dx;
        let step = if vertical {
            self.dy * u.abs()
        } else {
            self.dx * t.abs()
        };
        let mut length = step;
        let mut cores = usize::from(p.core);
        let mut count = 1;
        let mut bare = p.bare;
        let mut guarded = p.guarded;
        for sign in [-1., 1.] {
            let mut k = i;
            for _ in 0..8 {
                let mut best = None;
                let mut error = f64::INFINITY;
                for offset in [0, 1, -1] {
                    let (a, b) = if vertical {
                        (offset, (sign * u).signum() as isize)
                    } else {
                        ((-sign * t).signum() as isize, offset)
                    };
                    let x = (k % self.w) as isize + a;
                    let y = (k / self.w) as isize + b;
                    if x < 0 || y < 0 || x >= self.w as isize || y >= self.h as isize {
                        continue;
                    }
                    let j = y as usize * self.w + x as usize;
                    let q = profiles[j];
                    if q.relief == 0.
                        || q.normal[0] * u + q.normal[1] * t < 0.90
                        || q.relief.min(p.relief) < 0.5 * q.relief.max(p.relief)
                    {
                        continue;
                    }
                    // Don't join across diagonally touching exclusions.
                    if offset != 0
                        && (self.blocked[y as usize * self.w + k % self.w]
                            || self.blocked[k / self.w * self.w + x as usize])
                    {
                        continue;
                    }
                    let delta = u * a as f64 * self.dx + t * b as f64 * self.dy;
                    let along = sign * (u * b as f64 * self.dy - t * a as f64 * self.dx);
                    if along < 0.5 * step
                        || delta.abs() > 2.8
                        || (q.level - profiles[k].level).abs() > 2.4 + 1.5 * delta.abs()
                    {
                        continue;
                    }
                    if delta.abs() < error {
                        best = Some((j, along));
                        error = delta.abs();
                    }
                }
                let Some((j, along)) = best else { break };
                k = j;
                length += along;
                count += 1;
                cores += usize::from(profiles[k].core);
                bare &= profiles[k].bare;
                guarded |= profiles[k].guarded;
                if length >= 24. {
                    break;
                }
            }
        }
        let required = if guarded {
            18.
        } else if bare {
            10.
        } else {
            14.
        };
        length >= required
            && count >= 3
            && cores >= 3
            && cores * 2 >= count
            && length * p.relief >= if guarded { 180. } else { 60. }
    }
    fn settlement_masks(&self) -> (Vec<bool>, Vec<bool>) {
        let built: Vec<_> = self.cover.iter().map(|&c| c == 50).collect();
        let mask = |radius: f64| {
            grow(
                &built,
                self.w + 1,
                self.h + 1,
                (radius / self.dx.min(self.dy)).ceil() as usize,
            )
        };
        (mask(64.), mask(8.))
    }

    fn classify(&self, precise: bool) -> Vec<u8> {
        let (city, inner) = self.settlement_masks();
        let mut reasons = vec![7; self.w * self.h];
        let mut profiles = vec![Profile::default(); reasons.len()];
        for (i, p) in profiles.iter_mut().enumerate() {
            match self.profile(i, &city, &inner, precise, false) {
                Ok(value) => *p = value,
                Err(reason) => reasons[i] = reason,
            }
        }
        for (i, r) in reasons.iter_mut().enumerate() {
            if *r == 7 && self.run(i, &profiles) {
                *r = 8
            }
        }
        reasons
    }

    fn offset(&self, i: usize, j: usize) -> (f64, f64) {
        (
            ((j % self.w) as f64 - (i % self.w) as f64) * self.dx,
            ((j / self.w) as f64 - (i / self.w) as f64) * self.dy,
        )
    }

    // Test the local width of a slot, irrespective of its length or whether
    // it is closed at the ends. Both sides must be original rock. Shared
    // edges only, so even a one-cell exclusion interrupts the connection.
    fn bridge_slots(&self, i: usize, profiles: &[Profile], keep: &[bool], result: &mut [bool]) {
        const WIDTH_M: f64 = 24.;
        for (stride, pitch, limit) in [
            (1, self.dx, self.w - i % self.w),
            (self.w, self.dy, self.h - i / self.w),
        ] {
            let [u, v] = profiles[i].normal;
            let mut k = i;
            for step in 1..limit {
                if step as f64 * pitch > WIDTH_M {
                    break;
                }
                let j = k + stride;
                let (x, y) = self.offset(k, j);
                let q = profiles[j];
                if !profiles[k].matches(q, x, y) || u * q.normal[0] + v * q.normal[1] < 0.80 {
                    break;
                }
                if keep[j] {
                    if profiles[i].core || q.core {
                        for m in (i + stride..j).step_by(stride) {
                            result[m] = true;
                        }
                    }
                    break;
                }
                k = j;
            }
        }
    }

    // A tangent walk cannot descend from a high crest. Follow the measured
    // fall line of a confirmed core, bounded in metres including turns.
    // The two tests are independent: neither can reseed the other.
    fn recover(&self, keep: &[bool], precise: bool) -> Vec<bool> {
        const DESCENT_M: f64 = 16.;
        let (city, inner) = self.settlement_masks();
        let mut profiles = vec![Profile::default(); keep.len()];
        let mut queue = VecDeque::new();
        let mut distance = vec![f64::INFINITY; keep.len()];
        let adjacent = |i| neighbours(i, self.w, self.h);
        let floor = slope(50.);
        let supported = |p: Profile| p.grade >= floor && (!p.guarded || p.grade >= 10. / 8.);
        for (i, p) in profiles.iter_mut().enumerate() {
            if !self.mid[i].is_finite() || (keep[i] && adjacent(i).all(|j| keep[j])) {
                continue;
            }
            if let Ok(q) = self.profile(i, &city, &inner, precise, true) {
                *p = q;
                // The last measured section may be rounded. Look one
                // shared edge inside the original face for its core. An
                // attached section can never supply another core.
                if keep[i] && !q.core && supported(q) {
                    p.core = adjacent(i).any(|j| {
                        let (x, y) = self.offset(i, j);
                        keep[j]
                            && self
                                .profile(j, &city, &inner, precise, true)
                                .is_ok_and(|r| r.core && q.matches(r, x, y))
                    });
                }
                if keep[i] && p.core {
                    distance[i] = 0.;
                    queue.push_back(i);
                }
            }
        }
        if queue.is_empty() {
            return keep.to_vec();
        }
        let mut result = keep.to_vec();
        for (i, p) in profiles.iter().enumerate() {
            if keep[i] && p.relief > 0. {
                self.bridge_slots(i, &profiles, keep, &mut result);
            }
        }
        while let Some(i) = queue.pop_front() {
            let p = profiles[i];
            for j in adjacent(i) {
                let q = profiles[j];
                if keep[j] || !supported(q) {
                    continue;
                }
                let (x, y) = self.offset(i, j);
                let step = x.abs() + y.abs();
                let next = distance[i] + step;
                if next > DESCENT_M
                    || next >= distance[j]
                    || q.level > p.level - 0.5 * step
                    || x * p.normal[0] + y * p.normal[1] > -0.45 * step
                    || x * q.normal[0] + y * q.normal[1] > -0.45 * step
                    || !p.matches(q, x, y)
                {
                    continue;
                }
                // Check the neighbouring section before walking on.
                // Filtering afterwards could strand the bottom of a run.
                let sustained = adjacent(j).any(|k| {
                    let (a, b) = self.offset(j, k);
                    (a * q.normal[1] - b * q.normal[0]).abs() >= 0.55 * (a.abs() + b.abs())
                        && q.matches(profiles[k], a, b)
                });
                if sustained {
                    result[j] = true;
                    distance[j] = next;
                    queue.push_back(j);
                }
            }
        }
        result
    }
}

#[pyfunction]
pub fn cliff_scarps<'py>(
    py: Python<'py>,
    source: PyReadonlyArray2<'py, f64>,
    drawn: PyReadonlyArray2<'py, f64>,
    mid: PyReadonlyArray2<'py, f64>,
    cover: PyReadonlyArray2<'py, u8>,
    blocked: PyReadonlyArray2<'py, bool>,
    mapped: PyReadonlyArray2<'py, bool>,
    dx: f64,
    dy: f64,
    precise: bool,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let (h, w) = (blocked.shape()[0], blocked.shape()[1]);
    if h == 0
        || w == 0
        || source.shape() != [h + 1, w + 1]
        || source.shape() != drawn.shape()
        || cover.shape() != drawn.shape()
        || mid.shape() != blocked.shape()
        || mapped.shape() != blocked.shape()
        || ![dx, dy].iter().all(|d| d.is_finite() && *d > 0.)
    {
        return Err(PyValueError::new_err("invalid source scarp grids"));
    }
    let (z, d, m, c, b) = (
        source.as_slice()?,
        drawn.as_slice()?,
        mid.as_slice()?,
        cover.as_slice()?,
        blocked.as_slice()?,
    );
    let evidence = mapped.as_slice()?;
    let out = py.detach(|| {
        Grid {
            source: z,
            drawn: d,
            mid: m,
            cover: c,
            blocked: b,
            mapped: Some(evidence),
            w,
            h,
            dx,
            dy,
        }
        .classify(precise)
    });
    Ok(Array2::from_shape_vec((h, w), out)
        .unwrap()
        .into_pyarray(py))
}

/// Complete measured faces only. The caller masks unbacked source vertices
/// with NaN and supplies an independent DEM midpoint for every candidate.
#[pyfunction]
pub fn cliff_supported_face<'py>(
    py: Python<'py>,
    keep: PyReadonlyArray2<'py, bool>,
    source: PyReadonlyArray2<'py, f64>,
    drawn: PyReadonlyArray2<'py, f64>,
    mid: PyReadonlyArray2<'py, f64>,
    cover: PyReadonlyArray2<'py, u8>,
    blocked: PyReadonlyArray2<'py, bool>,
    dx: f64,
    dy: f64,
    precise: bool,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let (h, w) = (keep.shape()[0], keep.shape()[1]);
    if h == 0
        || w == 0
        || source.shape() != [h + 1, w + 1]
        || drawn.shape() != source.shape()
        || cover.shape() != source.shape()
        || mid.shape() != keep.shape()
        || blocked.shape() != keep.shape()
        || ![dx, dy].iter().all(|d| d.is_finite() && *d > 0.)
    {
        return Err(PyValueError::new_err("invalid supported cliff grids"));
    }
    let grid = Grid {
        source: source.as_slice()?,
        drawn: drawn.as_slice()?,
        mid: mid.as_slice()?,
        cover: cover.as_slice()?,
        blocked: blocked.as_slice()?,
        mapped: None,
        w,
        h,
        dx,
        dy,
    };
    let seed = keep.as_slice()?;
    let out = py.detach(|| grid.recover(seed, precise));
    Ok(Array2::from_shape_vec((h, w), out)
        .unwrap()
        .into_pyarray(py))
}

// Index existing footprint rings locally. An all-height setback protects
// basements, access and overhangs even with uncertain foundation elevations.
#[pyfunction]
pub fn cliff_foundations<'py>(
    py: Python<'py>,
    rings: Vec<PyReadonlyArray2<'py, f64>>,
    points: PyReadonlyArray2<'py, f64>,
    gap: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    if points.shape()[1] != 2 || !(0.0..=32.0).contains(&gap) {
        return Err(PyValueError::new_err("invalid footprint clearance"));
    }
    let bin = |x: f64| (x / 32.).floor() as i32;
    let mut bins: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    for (i, p) in points.as_array().rows().into_iter().enumerate() {
        bins.entry((bin(p[0]), bin(p[1]))).or_default().push(i);
    }
    let pts = points.as_array();
    let mut out = vec![false; pts.nrows()];
    for ring in rings {
        let a = ring.as_array();
        if a.ncols() < 2 || a.nrows() < 3 {
            continue;
        }
        let (xs, ys) = (a.column(0).to_vec(), a.column(1).to_vec());
        let bounds = |v: &[f64]| {
            (
                bin(v.iter().copied().fold(f64::INFINITY, f64::min) - gap),
                bin(v.iter().copied().fold(f64::NEG_INFINITY, f64::max) + gap),
            )
        };
        let ((x0, x1), (y0, y1)) = (bounds(&xs), bounds(&ys));
        if x1 < x0 || y1 < y0 {
            continue;
        }
        for (&(_, by), indices) in bins.range((x0, i32::MIN)..=(x1, i32::MAX)) {
            if by < y0 || by > y1 {
                continue;
            }
            for &i in indices {
                if out[i] {
                    continue;
                }
                let (x, y) = (pts[[i, 0]], pts[[i, 1]]);
                out[i] = crate::inside(&xs, &ys, x, y)
                    || (0..xs.len()).any(|j| {
                        let k = (j + 1) % xs.len();
                        crate::seg_dist(xs[j], ys[j], xs[k], ys[k], x, y) <= gap
                    });
            }
        }
    }
    Ok(out.into_pyarray(py))
}

// Only the downhill (right) side of a directed mapped crest may be
// corroborated. A reversed, distant or perpendicular line grants nothing.
#[pyfunction]
pub fn cliff_crest_support<'py>(
    py: Python<'py>,
    lines: Vec<PyReadonlyArray2<'py, f64>>,
    points: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    if points.shape()[1] != 4 {
        return Err(PyValueError::new_err("expected x,y,gx,gy"));
    }
    let mut bins: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    let bin = |x: f64| (x / 24.).floor() as i32;
    let pts = points.as_array();
    let mut out = vec![false; pts.nrows()];
    for (i, p) in pts.rows().into_iter().enumerate() {
        bins.entry((bin(p[0]), bin(p[1]))).or_default().push(i);
    }
    for line in lines {
        let a = line.as_array();
        if a.ncols() < 2 {
            continue;
        }
        for k in 1..a.nrows() {
            let (x, y, ex, ey) = (a[[k - 1, 0]], a[[k - 1, 1]], a[[k, 0]], a[[k, 1]]);
            let (dx, dy) = (ex - x, ey - y);
            let n = dx.dhypot(dy);
            if !n.is_finite() || n < 0.25 {
                continue;
            }
            for (&(_, by), indices) in
                bins.range((bin(x.min(ex) - 14.), i32::MIN)..=(bin(x.max(ex) + 14.), i32::MAX))
            {
                if by < bin(y.min(ey) - 14.) || by > bin(y.max(ey) + 14.) {
                    continue;
                }
                for &i in indices {
                    let p = pts.row(i);
                    let (u, v) = (p[0] - x, p[1] - y);
                    let along = (u * dx + v * dy) / n;
                    let across = (u * dy - v * dx) / n;
                    out[i] |= along >= -1.
                        && along <= n + 1.
                        && (-1.0..=14.0).contains(&across)
                        && dx * p[3] - dy * p[2] >= 0.85 * n * p[2].dhypot(p[3]);
                }
            }
        }
    }
    Ok(out.into_pyarray(py))
}

// Recover only the dry part of steep shore-labelled cells. A local, flat
// water patch supplies a conservative waterline. Use the higher datum near
// disconnected channels or a dam. NaN denotes no reliable datum.
#[pyfunction]
pub fn cliff_bank_levels<'py>(
    py: Python<'py>,
    heights: PyReadonlyArray2<'py, f64>,
    cover: PyReadonlyArray2<'py, u8>,
    dx: f64,
    dy: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (vh, vw) = (heights.shape()[0], heights.shape()[1]);
    if vh < 2
        || vw < 2
        || cover.shape() != heights.shape()
        || ![dx, dy].iter().all(|v| v.is_finite() && *v > 0.)
    {
        return Err(PyValueError::new_err("invalid bank grid"));
    }
    let (w, h) = (vw - 1, vh - 1);
    let mut levels = vec![f64::NAN; w * h];
    let (z, c) = (heights.as_slice()?, cover.as_slice()?);
    let corners = |i: usize| {
        let j = i / w * vw + i % w;
        [j, j + 1, j + vw, j + vw + 1]
    };
    for i in 0..w * h {
        let q = corners(i);
        if !q
            .iter()
            .all(|&j| c[j] == 80 && z[j].is_finite() && z[j] > 3.)
        {
            continue;
        }
        let top = q.iter().map(|&j| z[j]).fold(f64::NEG_INFINITY, f64::max);
        if !q.iter().all(|&j| top - z[j] <= 0.45) {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let rx = (12. / dx).min(12.) as usize;
        let ry = (12. / dy).min(12.) as usize;
        for yy in y.saturating_sub(ry)..=(y + ry).min(h - 1) {
            for xx in x.saturating_sub(rx)..=(x + rx).min(w - 1) {
                let j = yy * w + xx;
                if (x.abs_diff(xx) as f64 * dx).dhypot(y.abs_diff(yy) as f64 * dy) <= 12.
                    && corners(j).iter().any(|&k| c[k] == 80)
                {
                    levels[j] = levels[j].max(top);
                }
            }
        }
    }
    Ok(Array2::from_shape_vec((h, w), levels)
        .unwrap()
        .into_pyarray(py))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_run_needs_independent_supported_sections() {
        let (w, h) = (24, 18);
        let source: Vec<_> = (0..(w + 1) * (h + 1))
            .map(|i| if i % (w + 1) > 10 { 7. } else { 0. })
            .collect();
        let cover = vec![30; source.len()];
        let mid = vec![3.5; w * h];
        let mapped = vec![false; w * h];
        let mut blocked = vec![true; w * h];
        let classify = |block: &[bool], drawn: &[f64]| {
            Grid {
                source: &source,
                drawn,
                mid: &mid,
                cover: &cover,
                blocked: block,
                mapped: Some(&mapped),
                w,
                h,
                dx: 3.,
                dy: 4.,
            }
            .classify(false)
            .into_iter()
            .filter(|&r| r == 8)
            .count()
        };
        for y in 6..11 {
            blocked[y * w + 10] = false;
        }
        assert_eq!(classify(&blocked, &source), 5);
        assert_eq!(classify(&blocked, &vec![0.; source.len()]), 0);
        blocked[8 * w + 10] = true;
        assert_eq!(classify(&blocked, &source), 0);
    }
}
