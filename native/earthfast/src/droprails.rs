//! Terrain-exposed verges. Work on the *outside edge's* arc length so that a
//! hairpin gets enough modules on the outside without stacking them inside.
//! The same station lattice drives the beam, end fittings and solid parapet.
use crate::dm::Dm;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use std::{
    collections::HashMap,
    ops::{Add, Mul, Sub},
};

#[derive(Copy, Clone)]
struct P(f64, f64);
impl Add for P {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        P(self.0 + b.0, self.1 + b.1)
    }
}
impl Sub for P {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        P(self.0 - b.0, self.1 - b.1)
    }
}
impl Mul<f64> for P {
    type Output = Self;
    fn mul(self, k: f64) -> Self {
        P(self.0 * k, self.1 * k)
    }
}
impl P {
    fn dot(self, q: P) -> f64 {
        self.0 * q.0 + self.1 * q.1
    }
    fn norm(self) -> f64 {
        self.0.dhypot(self.1)
    }
    fn unit(self) -> Self {
        self * (1. / self.norm().max(1e-9))
    }
    fn left(self) -> Self {
        P(-self.1, self.0)
    }
    fn key(self) -> (i32, i32) {
        (self.0.floor() as i32, self.1.floor() as i32)
    }
}
fn invalid(s: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(s.to_string())
}
const OFF: f64 = 0.63;
type Ends = HashMap<(i32, i32), Vec<(usize, P, f64, P)>>;

fn miter(ids: &Ends, i: usize, c: P, z: f64, t: P) -> P {
    let (x, y) = c.key();
    let mut other = None;
    for ix in x - 1..=x + 1 {
        for iy in y - 1..=y + 1 {
            if let Some(peers) = ids.get(&(ix, iy)) {
                for &(j, q, h, d) in peers {
                    if i != j && (q - c).norm() < 0.15 && (h - z).abs() < 0.5 && t.dot(d) < -0.72 {
                        if other.is_some() {
                            return t.left();
                        }
                        other = Some(d);
                    }
                }
            }
        }
    }
    let d = other.unwrap_or(t * (-1.));
    (t - d).left() * (1. / (1. - t.dot(d)))
}

/// Input columns: path index (contiguous), centre xyz, half-width, may build stone.
/// Output: index, station, beam ends xy, centreline xy, post xy, outward XY,
/// masonry permission and source side. Travel is always along the road on the
/// right of the beam. Never redistribute spacing because of a tile boundary.
#[pyfunction]
pub fn fr_drop_stations<'py>(
    py: Python<'py>,
    lines: PyReadonlyArray2<'py, f64>,
    bounds: (f64, f64, f64, f64),
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let l = lines.as_array();
    if l.ncols() != 6 || !l.iter().all(|x| x.is_finite() && x.abs() < 1e8) {
        return Err(invalid("expected finite drop paths"));
    }
    let mut ends = Ends::new();
    let mut paths = vec![];
    let p = |i: usize| P(l[[i, 1]], l[[i, 2]]);
    let mut a = 0;
    while a < l.nrows() {
        let mut b = a + 1;
        while b < l.nrows() && l[[b, 0]] == l[[a, 0]] {
            b += 1;
        }
        if b > a + 1 {
            paths.push((a, b));
            for (i, j) in [(a, a + 1), (b - 1, b - 2)] {
                ends.entry(p(i).key()).or_default().push((
                    i,
                    p(i),
                    l[[i, 3]],
                    (p(j) - p(i)).unit(),
                ));
            }
        }
        a = b;
    }
    let mut out = Vec::new();
    let (x0, y0, x1, y1) = bounds;
    for (a, b) in paths {
        let w = l[[a, 4]] + OFF;
        for side in [1., -1.] {
            let at = |n: usize| if side > 0. { a + n } else { b - 1 - n };
            let mut path: Vec<P> = vec![];
            let mut arc = vec![0.];
            for k in 0..b - a {
                let i = at(k);
                let v = if k == 0 {
                    miter(&ends, i, p(i), l[[i, 3]], (p(at(1)) - p(i)).unit())
                } else if k + 1 == b - a {
                    miter(&ends, i, p(i), l[[i, 3]], (p(at(k - 1)) - p(i)).unit()) * (-1.)
                } else {
                    let s = (p(i) - p(at(k - 1))).unit();
                    let t = (p(at(k + 1)) - p(i)).unit();
                    (s + t).left() * (1. / (1. + s.dot(t)).max(1.45))
                };
                let q = p(i) + v * w;
                if k > 0 {
                    arc.push(arc[k - 1] + (q - path[k - 1]).norm());
                }
                path.push(q);
            }
            let length = *arc.last().unwrap();
            if length < 1.9 {
                continue;
            }
            let count = if length < 3.0 {
                1
            } else {
                (length / 2.85).ceil() as usize
            };
            let step = length / count as f64;
            let point = |s: f64| {
                let k = arc.partition_point(|v| *v < s).clamp(1, arc.len() - 1);
                let u = ((s - arc[k - 1]) / (arc[k] - arc[k - 1]).max(1e-9)).clamp(0., 1.);
                path[k - 1] + (path[k] - path[k - 1]) * u
            };
            // Clip long rural ways to a short halo before generating probes.
            let mut next: usize = 0;
            for k in 1..path.len() {
                let (r, t) = (path[k - 1], path[k]);
                if r.0.min(t.0) > x1 + 50.
                    || r.0.max(t.0) < x0 - 50.
                    || r.1.min(t.1) > y1 + 50.
                    || r.1.max(t.1) < y0 - 50.
                {
                    continue;
                }
                let start = next.max((arc[k - 1] / step).floor() as usize);
                let end = count.min((arc[k] / step).ceil() as usize);
                next = end;
                for j in start..end {
                    let d = j as f64 * step;
                    let (r, t) = (point(d), point(d + step));
                    let q = (r + t) * 0.5;
                    if q.0 < x0 - 42.
                        || q.0 > x1 + 42.
                        || q.1 < y0 - 42.
                        || q.1 > y1 + 42.
                        || (t - r).norm() < 1.3
                    {
                        continue;
                    }
                    let n = (t - r).unit().left();
                    let c = q - n * w;
                    out.extend_from_slice(&[
                        l[[a, 0]],
                        j as f64,
                        r.0,
                        r.1,
                        t.0,
                        t.1,
                        c.0,
                        c.1,
                        q.0,
                        q.1,
                        n.0,
                        n.1,
                        l[[a, 5]],
                        side,
                    ]);
                }
            }
        }
    }
    let result = numpy::ndarray::Array2::from_shape_vec((out.len() / 14, 14), out).unwrap();
    Ok(result.into_pyarray(py))
}

#[derive(Copy, Clone)]
struct Obstacle {
    a: P,
    d: P,
    len: f64,
    half: f64,
    k: i32,
    za: f64,
    zb: f64,
    ta: f64,
    tb: f64,
}
impl Obstacle {
    fn blocks(self, q: P, t: P, z: f64) -> i32 {
        let u = (q - self.a).dot(self.d).clamp(0., self.len);
        let space = (q - self.a - self.d * u).norm() - self.half;
        if space > 1.6 {
            return 0;
        }
        let f = u / self.len;
        let base = self.za + f * (self.zb - self.za);
        let top = self.ta + f * (self.tb - self.ta);
        if self.k <= 2 {
            if space < 0.31 && (base - z).abs() < 2.3 {
                return 1;
            }
        } else if self.k == 5 {
            if space < 0.31 {
                return 2;
            }
        } else if base < z + 0.8 && top > z + 0.12 {
            let aligned = self.d.dot(t).abs() > 0.82;
            // A perpendicular wall can physically obstruct us but cannot protect a
            // separate edge. Retaining walls completely below the shoulder do neither.
            if space < 0.22 || (aligned && top > z + 0.40 && space < 1.30) {
                return self.k;
            }
        }
        0
    }
}

/// Heights: pavement, shoulder, post, slot ends, four outward probes,
/// masonry back (ends & middle), start/end anchor posts (four), France.
/// Obstacles: endpoints xy, half width, bottom and top at a/b, kind
/// (1 road, 2 deck, 3 mapped beam, 4 solid wall, 5 driveway).
/// Returns part (1 steel, 2 stone, 3/4 taper), post z, grade, drop m,
/// warranted run, rejection reason (1 road/deck, 2 access, 3 existing
/// rail, 4 solid, 5 poor footing, 6 border), neighbour indices, and
/// the uncovered longitudinal fraction and face offsets at existing returns.
#[pyfunction]
pub fn fr_drop_profiles<'py>(
    py: Python<'py>,
    stations: PyReadonlyArray2<'py, f64>,
    heights: PyReadonlyArray2<'py, f64>,
    obstacles: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (s, h, o) = (
        stations.as_array(),
        heights.as_array(),
        obstacles.as_array(),
    );
    let n = s.nrows();
    if s.ncols() != 14
        || h.nrows() != n
        || h.ncols() != 17
        || o.ncols() != 10
        || !s
            .iter()
            .chain(h.iter())
            .chain(o.iter())
            .all(|v| v.is_finite() && v.abs() < 1e8)
    {
        return Err(invalid("invalid verge profile input"));
    }
    let mut out = numpy::ndarray::Array2::<f64>::zeros((n, 12));
    let pt = |i: usize, k: usize| P(s[[i, k]], s[[i, k + 1]]);
    let mut starts = HashMap::<(i32, i32), Vec<usize>>::new();
    let mut link = vec![[None; 2]; n];
    let mut danger = vec![false; n];
    for i in 0..n {
        starts.entry(pt(i, 2).key()).or_default().push(i);
        let drop = (5..8)
            .map(|k| h[[i, 0]].min(h[[i, 1]] + 0.3) - h[[i, k]])
            .fold(f64::NEG_INFINITY, f64::max);
        // A wide batter can flatten the first 8 m. Look beyond its toe only
        // if already descending and still steepening. This does not turn a
        // flat shelf in front of a distant valley into a barrier warrant.
        let far = h[[i, 0]].min(h[[i, 1]] + 0.3) - h[[i, 8]];
        let shelf = far >= 4. && h[[i, 1]] - h[[i, 7]] >= 0.45 && h[[i, 7]] - h[[i, 8]] >= 1.5;
        danger[i] = (drop >= 3. || shelf) && h[[i, 1]] - h[[i, 5]] > -0.35;
        out[[i, 3]] = drop;
    }
    for i in 0..n {
        let e = pt(i, 4);
        let (x, y) = e.key();
        let mut best = None;
        let mut score = 0.45;
        for ix in x - 1..=x + 1 {
            for iy in y - 1..=y + 1 {
                let Some(indices) = starts.get(&(ix, iy)) else {
                    continue;
                };
                for &j in indices {
                    let same = s[[i, 0]] == s[[j, 0]];
                    if (same && (s[[i, 13]] != s[[j, 13]] || s[[i, 1]] + 1. != s[[j, 1]]))
                        || link[j][0].is_some()
                    {
                        continue;
                    }
                    let angle = pt(i, 10).dot(pt(j, 10));
                    let d =
                        (e - pt(j, 2)).norm() + (h[[i, 4]] - h[[j, 3]]).abs() + 0.5 * (1. - angle);
                    if angle > 0.70 && d < score {
                        best = Some(j);
                        score = d;
                    }
                }
            }
        }
        if let Some(j) = best {
            link[i][1] = Some(j);
            link[j][0] = Some(i);
        }
    }
    // Local walks over actual connections only. Closing a short low-drop
    // interval never overrides a junction, driveway or rejected footing.
    let run = |active: &[bool], threshold: usize| {
        (0..n)
            .map(|i| {
                if !active[i] {
                    return false;
                }
                let mut count = 1;
                for side in 0..2 {
                    let mut k = i;
                    for _ in 1..threshold {
                        let Some(j) = link[k][side] else { break };
                        if !active[j] || j == i {
                            break;
                        }
                        count += 1;
                        k = j;
                    }
                }
                count >= threshold
            })
            .collect::<Vec<_>>()
    };
    let mut filled = danger.clone();
    for i in 0..n {
        if !danger[i] {
            continue;
        }
        let mut j = i;
        for _ in 0..3 {
            let Some(k) = link[j][1] else { break };
            if danger[k] {
                while j != i {
                    filled[j] = true;
                    j = link[j][0].unwrap();
                }
                break;
            }
            j = k;
        }
    }
    let valid = run(&filled, 4);
    let mut active = valid.clone();
    for i in 0..n {
        if valid[i] {
            for side in 0..2 {
                let mut k = i;
                for _ in 0..2 {
                    let Some(j) = link[k][side] else { break };
                    active[j] = true;
                    k = j;
                }
            }
        }
    }
    let mut obs = vec![];
    for r in o.rows() {
        let (a, b) = (P(r[0], r[1]), P(r[2], r[3]));
        let len = (b - a).norm();
        if len < 1e-6 {
            continue;
        }
        obs.push(Obstacle {
            a,
            d: (b - a).unit(),
            len,
            half: r[4],
            za: r[5],
            zb: r[6],
            ta: r[7],
            tb: r[8],
            k: r[9] as i32,
        });
    }
    let mut masonry = vec![false; n];
    for i in 0..n {
        for d in 0..2 {
            out[[i, 6 + d]] = link[i][d].map_or(-1., |v| v as f64);
        }
        if !active[i] {
            continue;
        }
        out[[i, 4]] = if valid[i] { 1. } else { 0.5 };
        if h[[i, 16]] == 0. {
            out[[i, 5]] = 6.;
            continue;
        }
        let (q, normal) = (pt(i, 8), pt(i, 10));
        let t = normal.left() * -1.;
        let span = (pt(i, 4) - pt(i, 2)).norm().max(1.);
        let grade = ((h[[i, 4]] - h[[i, 3]]) / span).clamp(-0.24, 0.24);
        let z = h[[i, 2]];
        out[[i, 9]] = 1.;
        let mut reason = 0;
        // A short infill may have insufficient purchase for a steel post
        // but still seat a masonry foundation. Test the whole section,
        // including the two downhill corners and midpoint.
        let foundation = (h[[i, 1]] - h[[i, 0]]).abs() < 0.85
            && (2..=4)
                .chain(9..12)
                .all(|k| h[[i, k]] >= h[[i, 0]] - 1.65 && h[[i, k]] <= h[[i, 0]] + 0.60);
        let mut back_clear = true;
        let mut protected = Vec::new();
        let mut stone = s[[i, 12]] > 0. && out[[i, 3]] >= 3.;
        for &r in &obs {
            let v = q - r.a;
            let u = v.dot(r.d).clamp(0., r.len);
            let delta = v - r.d * u;
            if delta.dot(delta) > (r.half + 3.6) * (r.half + 3.6) {
                continue;
            }
            let mut hit = 0;
            for m in -3..=3 {
                let d = m as f64 * 0.5;
                let p = q + t * d;
                let h0 = z + grade * d;
                hit = hit.max(r.blocks(p, t, h0));
                if (r.k <= 2 || r.k == 5) && r.blocks(p + normal * 0.45, t, h0) != 0 {
                    back_clear = false;
                    stone = false;
                }
            }
            if hit == 0 {
                continue;
            }
            if (hit == 4 || hit == 3) && r.d.dot(t).abs() > 0.82 && s[[i, 12]] > 0. {
                // End-on distance used to discard a whole 3 m module plus
                // the proximity margin at *each* end of a sound parapet.
                // Keep that parapet. Close only the actual space between
                // its end planes using an anchored masonry return.
                let a = r.a - q;
                let b = a + r.d * r.len;
                let project = |v: P| (v.dot(t), (v.dot(normal) - 0.22).clamp(-0.19, 0.16));
                let (l, r) = if a.dot(t) < b.dot(t) {
                    (project(a), project(b))
                } else {
                    (project(b), project(a))
                };
                if r.0 > -span * 0.5 && l.0 < span * 0.5 {
                    protected.push((l.0, r.0, l.1, r.1));
                }
            } else {
                reason = reason.max(hit);
            }
        }
        if reason == 0 && !protected.is_empty() {
            protected.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let edge = span * 0.5;
            let mut gap = (0., 0., 0., 0.);
            let (mut left, mut offset) = (-edge, 0.);
            for (lo, hi, face_a, face_b) in protected {
                if lo - left > gap.1 - gap.0 {
                    gap = (left, lo, offset, face_a);
                }
                if hi > left {
                    left = hi;
                    offset = face_b;
                }
            }
            if edge - left > gap.1 - gap.0 {
                gap = (left, edge, offset, 0.);
            }
            let (a, b, da, db) = gap;
            if b - a < 0.14 {
                reason = 4;
            } else {
                let safe = obs.iter().filter(|r| r.k <= 2 || r.k == 5).all(|r| {
                    [a, b]
                        .iter()
                        .all(|d| r.blocks(q + t * *d + normal * da.min(db), t, z + grade * *d) == 0)
                });
                if safe && back_clear && foundation {
                    out[[i, 0]] = 2.;
                    out[[i, 8]] = 0.5 + a / span;
                    out[[i, 9]] = 0.5 + b / span;
                    out[[i, 10]] = da;
                    out[[i, 11]] = db;
                } else {
                    out[[i, 5]] = 5.;
                }
                continue;
            }
        }
        if reason != 0 {
            out[[i, 5]] = reason as f64;
            continue;
        }
        // Steel's post sits 80 mm outboard of the beam. Use the measured foot
        // there, not the height of a long source chord or a different road leg.
        let residual = (h[[i, 3]] + h[[i, 4]]) * 0.5 - z;
        let supported = (h[[i, 0]] - z).abs() < 0.95
            && (h[[i, 1]] - z).abs() < 0.52
            && residual.abs() < 0.21
            && (h[[i, 3]] - h[[i, 4]]).abs() < 0.74;
        if foundation && back_clear && s[[i, 12]] > 0. && (!supported || residual.abs() > 0.12) {
            out[[i, 0]] = 2.;
        } else if supported {
            out[[i, 0]] = 1.;
            out[[i, 1]] = z + residual.clamp(-0.055, 0.055);
            out[[i, 2]] = grade;
        } else {
            out[[i, 5]] = 5.;
        }
        masonry[i] = stone
            && (h[[i, 0]] - h[[i, 1]]).abs() < 0.58
            && (3..=4)
                .chain(9..12)
                .all(|k| h[[i, k]] >= h[[i, 0]] - 1.20 && h[[i, k]] <= h[[i, 0]] + 0.44);
    }
    for (i, ok) in run(&masonry, 4).into_iter().enumerate() {
        if ok {
            out[[i, 0]] = 2.;
            out[[i, 5]] = 0.;
        }
    }
    // Tapers replace an approach module, never append a loose cap beyond the
    // checked footprint, across an opening, or against other protection.
    for i in 0..n {
        if out[[i, 0]] != 1. || valid[i] {
            continue;
        }
        for d in 0..2 {
            if link[i][d].is_some_and(|j| active[j]) {
                continue;
            }
            let Some(j) = link[i][1 - d] else { continue };
            if out[[j, 0]] != 1. {
                continue;
            }
            let sign = if d == 0 { 1. } else { -1. };
            if [0.94, -0.43].iter().enumerate().all(|(k, x)| {
                let dz = out[[i, 1]] + sign * x * out[[i, 2]] - h[[i, 12 + d * 2 + k]];
                (-0.10..0.13).contains(&dz)
            }) {
                out[[i, 0]] = 3. + d as f64;
            }
        }
    }
    Ok(out.into_pyarray(py))
}
