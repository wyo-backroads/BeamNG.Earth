//! Ground-level mapped property edges. The source, stationing and dimensions stay
//! separate from the physical envelope. One set of sections drives near, far and
//! collision meshes so that short spans never shrink a tall fence or gate pier.
use crate::dm::Dm;
use numpy::{ndarray::Array2, IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

type V = [f64; 2];
type P = [f64; 3];
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1]]
}
fn mul(a: V, b: f64) -> V {
    [a[0] * b, a[1] * b]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn norm(a: V) -> f64 {
    a[0].dhypot(a[1])
}
fn left(a: V) -> V {
    [-a[1], a[0]]
}
fn flat(a: P) -> V {
    [a[0], a[1]]
}

/// Only an unambiguous single measurement is usable. In particular, don't
/// interpret a range, list or unknown unit as metres.
#[pyfunction]
fn boundary_metres(value: &str, minimum: f64, maximum: f64) -> Option<f64> {
    let raw = value
        .trim()
        .to_ascii_lowercase()
        .replace(',', ".")
        .replace('′', "'")
        .replace('″', "\"");
    let number = |s: &str| s.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.);
    let h = if let Some((feet, inches)) = raw.split_once('\'') {
        let inches = inches.trim();
        let part = if inches.is_empty() {
            0.
        } else {
            number(inches.strip_suffix('"')?)?
        };
        if part >= 12. {
            return None;
        }
        number(feet)? * 0.3048 + part * 0.0254
    } else {
        let end = raw.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(raw.len());
        let factor = match raw[end..].trim() {
            "" | "m" | "metre" | "metres" | "meter" | "meters" | "mètre" | "mètres" => 1.,
            "cm" => 0.01,
            "mm" => 0.001,
            "ft" | "feet" | "foot" => 0.3048,
            "in" | "inches" | "\"" => 0.0254,
            _ => return None,
        };
        number(&raw[..end])? * factor
    };
    (minimum..=maximum).contains(&h).then_some(h)
}

// Entry type: 0 hard exclusion, 1 signed/visibility clearance, 2 suburban
// street or walk (also a hard exclusion), 3 gate, 4 building, 5 hedge-only.
type Obstacle = (V, V, f64, u8);
type Cell = (i32, i32);
const GRID: f64 = 24.;
fn bucket(xy: V) -> Cell {
    ((xy[0] / GRID).floor() as i32, (xy[1] / GRID).floor() as i32)
}
fn extent(a: V, b: V, w: f64) -> (V, V) {
    (
        [a[0].min(b[0]) - w, a[1].min(b[1]) - w],
        [a[0].max(b[0]) + w, a[1].max(b[1]) + w],
    )
}

struct Index {
    blocks: Vec<Obstacle>,
    cells: BTreeMap<Cell, Vec<usize>>,
}
impl Index {
    fn new(blocks: Vec<Obstacle>, rect: [f64; 4]) -> Self {
        let mut cells: BTreeMap<Cell, Vec<usize>> = BTreeMap::new();
        let (x, y) = bucket([rect[0] - 32., rect[1] - 32.]);
        let (u, v) = bucket([rect[2] + 32., rect[3] + 32.]);
        for (i, &(a, b, w, _)) in blocks.iter().enumerate() {
            if !a.into_iter().chain(b).all(f64::is_finite) || !w.is_finite() || w < 0. {
                continue;
            }
            let (lo, hi) = extent(a, b, w);
            let ((lx, ly), (hx, hy)) = (bucket(lo), bucket(hi));
            for j in x.max(lx)..=u.min(hx) {
                for k in y.max(ly)..=v.min(hy) {
                    cells.entry((j, k)).or_default().push(i);
                }
            }
        }
        Self { blocks, cells }
    }
    fn nearby(&self, p: V, r: f64) -> Vec<usize> {
        let (lo, hi) = extent(p, p, r);
        let ((lx, ly), (hx, hy)) = (bucket(lo), bucket(hi));
        let mut out = Vec::new();
        for x in lx..=hx {
            for y in ly..=hy {
                if let Some(idx) = self.cells.get(&(x, y)) {
                    for &i in idx {
                        let (a, b, w, _) = self.blocks[i];
                        let ab = sub(b, a);
                        let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-16)).clamp(0., 1.);
                        if norm(sub(p, add(a, mul(ab, t)))) <= r + w {
                            out.push(i);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

// Project a buffered line segment onto a boundary axis. The capsule is the
// union of its two end circles and the rectangle between them; clip exactly,
// including an oblique crossing and a gate straddling two short source edges.
fn blocked(origin: V, axis: V, ob: Obstacle, half: f64) -> Option<V> {
    let (a, b, w, kind) = ob;
    let r = w + if kind == 3 { 0. } else { half };
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in [a, b] {
        let d = sub(p, origin);
        let q = r.sq() - dot(d, left(axis)).sq();
        if q > 0. {
            let x = dot(d, axis);
            lo = lo.min(x - q.sqrt());
            hi = hi.max(x + q.sqrt());
        }
    }
    let length = norm(sub(b, a));
    if length > 1e-8 {
        let t = mul(sub(b, a), 1. / length);
        let (mut l, mut h) = (f64::NEG_INFINITY, f64::INFINITY);
        for (dir, min, max) in [(t, 0., length), (left(t), -r, r)] {
            let (k, s) = (dot(axis, dir), dot(sub(origin, a), dir));
            if k.abs() < 1e-10 {
                if s < min || s > max {
                    h = f64::NEG_INFINITY;
                    break;
                }
            } else {
                let (p, q) = ((min - s) / k, (max - s) / k);
                l = l.max(p.min(q));
                h = h.min(p.max(q));
            }
        }
        if l < h {
            lo = lo.min(l);
            hi = hi.max(h);
        }
    }
    (lo < hi).then_some([lo, hi])
}

fn gaps(len: f64, intervals: &mut [V]) -> Vec<V> {
    let mut out = Vec::new();
    let mut prev: f64 = 0.;
    intervals.sort_by(|a, b| a[0].total_cmp(&b[0]));
    for &[lo, hi] in intervals.iter() {
        if lo >= len {
            break;
        }
        if lo - prev >= 0.001 {
            out.push([prev, lo]);
        }
        prev = prev.max(hi);
    }
    if len - prev >= 0.001 {
        out.push([prev, len]);
    }
    out
}

fn hedge(style: &str) -> bool {
    matches!(style, "trim" | "wild")
}
fn masonry(style: &str) -> bool {
    matches!(style, "brick" | "render" | "limestone" | "dark_stone")
}
fn side_at(t: V, adjacent: Option<V>, d: f64, w: f64) -> V {
    let Some(ab) = adjacent else {
        return left(t);
    };
    let length = norm(ab);
    if length < 0.15 {
        return left(t);
    }
    let q = mul(ab, 1. / length);
    let m = mul(left(add(t, q)), 1. / (1. + dot(t, q)).max(0.01));
    if norm(m) > 1.6 || dot(t, m).abs() * w > d.min(length) * 0.85 {
        left(t)
    } else {
        m
    }
}

// style, tagged height and width (0 absent), default height, stable
// variation in [0,1], preferred environment (0 auto, 1 urban, 2 field), line
type Source = (String, f64, f64, f64, f64, u8, Vec<V>);
type Piece = (usize, String, f64, f64, V, V, V, V, f64, bool, bool);
type Samples = BTreeMap<(String, Cell), Vec<(usize, V, f64)>>;

fn measured(samples: &Samples, style: &str, centre: V) -> Option<f64> {
    let (cx, cy) = bucket(centre);
    let mut values = BTreeMap::new();
    for x in cx - 3..=cx + 3 {
        for y in cy - 3..=cy + 3 {
            if let Some(local) = samples.get(&(style.to_owned(), (x, y))) {
                for &(j, xy, h) in local {
                    if norm(sub(xy, centre)) <= 72. {
                        values.insert(j, h);
                    }
                }
            }
        }
    }
    // A single tall screen is not a representative local frontage.
    if values.len() < 2 {
        return None;
    }
    let mut h: Vec<_> = values.into_values().collect();
    h.sort_by(f64::total_cmp);
    Some((h[(h.len() - 1) / 2] + h[h.len() / 2]) * 0.5)
}

#[pyfunction]
fn boundary_fit(py: Python<'_>, sources: Vec<Source>, blocks: Vec<Obstacle>, rect: [f64; 4]) -> PyResult<Vec<Piece>> {
    if !rect.into_iter().all(f64::is_finite) || rect[2] - rect[0] > 8192. || rect[3] - rect[1] > 8192. {
        return Err(pyo3::exceptions::PyValueError::new_err("invalid boundary tile"));
    }
    Ok(py.detach(move || fit(sources, blocks, rect)))
}

fn fit(sources: Vec<Source>, blocks: Vec<Obstacle>, rect: [f64; 4]) -> Vec<Piece> {
    let index = Index::new(blocks, rect);
    let mut samples: Samples = BTreeMap::new();
    let mut dedup = BTreeSet::new();
    let mut out: Vec<Piece> = Vec::new();
    for (i, (style, h, _, _, _, _, xy)) in sources.iter().enumerate() {
        if *h > 0. {
            for &p in xy {
                samples.entry((style.clone(), bucket(p))).or_default().push((i, p, *h));
            }
        }
    }
    for (i, (style, h, width, nominal, choice, env, xy)) in sources.iter().enumerate() {
        let closed = xy.len() >= 4 && xy.first() == xy.last();
        let short = xy.windows(2).map(|p| norm(sub(p[0], p[1]))).sum::<f64>() < 28.;
        let mut local_median = None;
        let mut u = 0.;
        for (j, ab) in xy.windows(2).enumerate() {
            let (a, b) = (ab[0], ab[1]);
            let d = norm(sub(b, a));
            if !(0.15..=200000.).contains(&d) {
                continue;
            }
            let start = u;
            u += d;
            let (lo, hi) = extent(a, b, 6.);
            if lo[0] > rect[2] || lo[1] > rect[3] || hi[0] < rect[0] || hi[1] < rect[1] {
                continue;
            }
            let key = |p: V| [(p[0] * 100.).round() as i64, (p[1] * 100.).round() as i64];
            let (ka, kb) = (key(a), key(b));
            if !dedup.insert((style.clone(), ka.min(kb), ka.max(kb))) {
                continue;
            }
            let prev = if j > 0 {
                Some(xy[j - 1])
            } else if closed {
                Some(xy[xy.len() - 2])
            } else {
                None
            };
            let next = xy.get(j + 2).copied().or_else(|| closed.then(|| xy[1]));
            let t = mul(sub(b, a), 1. / d);
            let n = left(t);
            let count = (d / if masonry(style) {
                3.8
            } else if hedge(style) {
                2.15
            } else {
                2.65
            })
            .ceil() as usize;
            let len = d / count as f64;
            let first_section = out.len();
            for k in 0..count {
                let p = add(a, mul(t, k as f64 * len));
                let centre = add(p, mul(t, len / 2.));
                if centre[0] < rect[0] - 3.
                    || centre[0] > rect[2] + 3.
                    || centre[1] < rect[1] - 3.
                    || centre[1] > rect[3] + 3.
                {
                    continue;
                }
                let nearby = index.nearby(
                    centre,
                    if matches!(style.as_str(), "trim" | "mesh" | "wire" | "chain") {
                        18.
                    } else {
                        8.
                    },
                );
                let urban = *env == 1
                    || (*env != 2
                        && (short && xy.len() >= 3 || nearby.iter().any(|&idx| matches!(index.blocks[idx].3, 2 | 4))));
                let kind = if style == "trim" && !urban {
                    "wild"
                } else {
                    style.as_str()
                };
                let plant = hedge(kind);
                let rough = kind == "wild";
                let height = if *h > 0. {
                    *h
                } else {
                    let sample = *local_median
                        .get_or_insert_with(|| measured(&samples, style, mul(add(xy[0], xy[xy.len() - 1]), 0.5)));
                    sample.unwrap_or_else(|| match kind {
                        "wild" => 2.25 + choice * 0.95,
                        "trim" => 1.55 + choice * 0.30,
                        "wire" => {
                            if urban {
                                1.85 + choice * 0.15
                            } else {
                                1.04 + choice * 0.18
                            }
                        }
                        "chain" | "mesh" if urban => 1.65 + choice * 0.25,
                        _ => *nominal,
                    })
                };
                let height = if rough && *h == 0. {
                    height * (1. + 0.075 * (start + k as f64 * len + choice * 5.).dsin())
                } else {
                    height
                };
                let w = if *width > 0. {
                    *width
                } else if rough {
                    1.45 + choice * 0.85
                } else if plant {
                    0.54 + choice * 0.19
                } else if masonry(kind) {
                    0.27
                } else if kind == "wire" {
                    0.09
                } else {
                    0.15
                };
                let first = k == 0;
                let last = k + 1 == count;
                let na = if first {
                    side_at(t, prev.map(|v| sub(a, v)), len, w)
                } else {
                    n
                };
                let nb = if last {
                    side_at(t, next.map(|v| sub(v, b)), len, w)
                } else {
                    n
                };
                let mut options = vec![(w, 0.)];
                if plant {
                    // A maintained edge can be clipped from the walk side. Its
                    // source line always stays within one half-depth + 22 cm.
                    for depth in [w, w.min(0.46), w.min(0.28)] {
                        let shift = (depth * 0.5 + 0.22).min(0.65);
                        options.extend([(depth, shift), (depth, -shift)]);
                        if depth < w {
                            options.push((depth, 0.));
                        }
                    }
                }
                let mut best = Vec::new();
                let (mut best_depth, mut best_shift, mut score) = (w, 0., 0.);
                let mut cuts = Vec::new();
                for (depth, shift) in options {
                    let origin = add(p, mul(n, shift));
                    let half = 0.5 * depth * norm(na).max(norm(nb));
                    cuts.clear();
                    for &idx in &nearby {
                        let ob = index.blocks[idx];
                        if !plant && matches!(ob.3, 1 | 4 | 5) {
                            continue;
                        }
                        if ob.3 == 3 && shift != 0. {
                            // A shifted hedge must still honour the unshifted gate reveal.
                            if let Some(c) = blocked(p, t, ob, half) {
                                cuts.push(c);
                            }
                        }
                        if let Some(interval) = blocked(origin, t, ob, half) {
                            cuts.push(interval);
                        }
                    }
                    let spans = gaps(len, &mut cuts);
                    let covered = spans.iter().map(|v| v[1] - v[0]).sum::<f64>();
                    if covered > score + 1e-6 {
                        score = covered;
                        best = spans;
                        best_depth = depth;
                        best_shift = shift;
                    }
                    if score >= len - 1e-6 {
                        break;
                    }
                }
                for [l, r] in best {
                    let point = |s: f64| add(add(p, mul(t, s)), mul(n, best_shift));
                    let side = |end: bool, v: V| {
                        if end && dot(t, v).abs() * best_depth < (r - l) * 0.85 {
                            v
                        } else {
                            n
                        }
                    };
                    // Absorb a short return beside a gate into its adjoining
                    // bay. Preserve the exact reveal rather than moving the
                    // gate to a multiple of the nominal post spacing.
                    if out.len() > first_section {
                        let last = out.last_mut().unwrap();
                        let same = last.1 == kind
                            && last.2 == height
                            && last.3 == best_depth
                            && norm(sub(last.5, point(l))) < 1e-5;
                        if same && r - l < 0.15 {
                            last.5 = point(r);
                            last.7 = side(r == len, nb);
                            last.10 = true;
                            continue;
                        }
                        if same && norm(sub(last.5, last.4)) < 0.15 {
                            last.5 = point(r);
                            last.7 = side(r == len, nb);
                            last.10 = r < len;
                            continue;
                        }
                    }
                    out.push((
                        i,
                        kind.to_owned(),
                        height,
                        best_depth,
                        point(l),
                        point(r),
                        side(l == 0., na),
                        side(r == len, nb),
                        start + k as f64 * len + l,
                        l > 0. || (first && prev.is_none()),
                        r < len || (last && next.is_none()),
                    ));
                }
            }
        }
    }
    out.retain(|p| norm(sub(p.5, p.4)) >= 0.149999);
    out
}

// Draw the close, distant and solid sections as batches. Each box has independent
// world-sized UVs. Vertical faces use metres of rise, not fractional panel height.
type Panel = (String, f64, f64, P, P, V, V, f64, bool, bool, f64);
#[derive(Default)]
struct Mesh {
    xyz: Vec<f64>,
    uv: Vec<f64>,
    tri: Vec<i64>,
    tm: Vec<i64>,
    materials: Vec<String>,
}

type Batch<'a> = (
    Bound<'a, PyArray2<f64>>,
    Bound<'a, PyArray2<i64>>,
    Bound<'a, PyArray2<f64>>,
    Vec<String>,
    Bound<'a, PyArray1<i64>>,
);
impl Mesh {
    fn done(self, py: Python<'_>) -> Batch<'_> {
        (
            Array2::from_shape_vec((self.xyz.len() / 3, 3), self.xyz)
                .unwrap()
                .into_pyarray(py),
            Array2::from_shape_vec((self.tri.len() / 3, 3), self.tri)
                .unwrap()
                .into_pyarray(py),
            Array2::from_shape_vec((self.uv.len() / 2, 2), self.uv)
                .unwrap()
                .into_pyarray(py),
            self.materials,
            self.tm.into_pyarray(py),
        )
    }

    fn material(&mut self, key: &str) -> i64 {
        if let Some(i) = self.materials.iter().position(|s| s == key) {
            return i as i64;
        }
        self.materials.push(key.to_owned());
        (self.materials.len() - 1) as i64
    }

    fn quad(&mut self, m: i64, p: [P; 4], tex: [V; 4]) {
        let k = (self.xyz.len() / 3) as i64;
        for (point, uv) in p.into_iter().zip(tex) {
            self.xyz.extend(point);
            self.uv.extend(uv);
        }
        self.tri.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        self.tm.extend([m, m]);
    }

    fn solid(&mut self, key: &str, panel: &Panel, run: V, height: V, depth: V) {
        let &(_, _, _, a, b, na, nb, s, _, _, _) = panel;
        let ab = sub(flat(b), flat(a));
        let length = norm(ab);
        let side = left(mul(ab, 1. / length));
        let [l, r] = run;
        let [base, top] = height;
        let [half, cap] = mul(depth, 0.5);
        let point = |station: f64, w: f64, z: f64| {
            let n = if r - l < length - 1e-6 {
                // Narrow posts remain square, even on a mitred join.
                side
            } else if station == 0. {
                na
            } else if station == length {
                nb
            } else {
                side
            };
            let [x, y] = add(add(flat(a), mul(ab, station / length)), mul(n, w));
            [x, y, a[2] + (b[2] - a[2]) * station / length + z]
        };
        let lo = [
            point(l, -half, base),
            point(r, -half, base),
            point(r, half, base),
            point(l, half, base),
        ];
        let hi = [
            point(l, -cap, top),
            point(r, -cap, top),
            point(r, cap, top),
            point(l, cap, top),
        ];
        let mat = self.material(key);
        for j in 0..4 {
            let k = (j + 1) % 4;
            let p = [lo[j], lo[k], hi[k], hi[j]];
            let u = if j == 0 {
                [s + l, s + r]
            } else if j == 2 {
                [s + r, s + l]
            } else {
                [-half, half]
            };
            let uv = if matches!(
                key,
                "chain" | "mesh" | "wire" | "ironwork" | "pickets" | "slats" | "rails"
            ) {
                [[u[0], base], [u[1], base], [u[1], top], [u[0], top]]
            } else {
                [[u[0], p[0][2]], [u[1], p[1][2]], [u[1], p[2][2]], [u[0], p[3][2]]]
            };
            self.quad(mat, p, uv);
        }
        self.quad(mat, hi, hi.map(flat));
        self.quad(
            mat,
            [lo[3], lo[2], lo[1], lo[0]],
            [flat(lo[3]), flat(lo[2]), flat(lo[1]), flat(lo[0])],
        );
    }
}

fn panel_parts(panel: &Panel, near: &mut Mesh, far: &mut Mesh, collision: &mut Mesh) {
    let &(ref style, h, w, a, b, _, _, _, start, end, burial) = panel;
    let length = norm(sub(flat(b), flat(a)));
    let run = [0., length];
    let full = [-burial, h];
    let kind = style.as_str();
    if hedge(kind) {
        let leaf = if kind == "trim" { "hedge" } else { "thicket" };
        let shoulder = h * if kind == "trim" { 0.89 } else { 0.65 };
        near.solid(leaf, panel, run, [-burial, shoulder], [w * 0.87, w]);
        near.solid(
            leaf,
            panel,
            run,
            [shoulder, h],
            [w, if kind == "trim" { w * 0.78 } else { w * 0.43 }],
        );
        far.solid(leaf, panel, run, full, [w, w * 0.90]);
        return;
    }
    // A closed single volume for physics independent of visual openwork.
    collision.solid("render", panel, run, full, [w, w]);
    if masonry(kind) {
        let cap = h - (h * 0.12).min(0.065);
        near.solid(kind, panel, run, [-burial, cap], [w * 0.89; 2]);
        near.solid(
            if kind == "brick" { "limestone" } else { kind },
            panel,
            run,
            [cap, h],
            [w; 2],
        );
        far.solid(kind, panel, run, full, [w; 2]);
        return;
    }
    let fill = match kind {
        "iron" => "ironwork",
        "wood" => "pickets",
        _ => kind,
    };
    let base = match kind {
        "wire" | "chain" => 0.,
        "wood" => 0.08 * h,
        _ => (0.28 * h).min(0.48),
    };
    if base > 0. {
        near.solid("render", panel, run, [-burial, base], [w * 0.9; 2]);
        far.solid("render", panel, run, [-burial, base], [w; 2]);
    }
    let web = if kind == "wire" { 0.008 } else { 0.025 };
    near.solid(fill, panel, run, [base, h - 0.022], [web; 2]);
    far.solid(fill, panel, run, [base, h], [web; 2]);
    let post = match kind {
        "wood" => "wood",
        "wire" | "chain" => "zinc",
        _ => "iron",
    };
    let thick = w.min(length * 0.30).min(if kind == "wire" { 0.065 } else { 0.095 });
    let post_width = if start { thick } else { thick * 0.78 };
    near.solid(post, panel, [0., post_width], full, [w; 2]);
    if end {
        near.solid(post, panel, [length - thick, length], full, [w; 2]);
    }
    if kind != "wire" {
        near.solid(post, panel, run, [h - 0.035, h], [w.min(0.065); 2]);
    }
}

// Bound the working set even for pathological density by exporting chunks in
// source order. The renderer/physics writer splits at its own 16-bit limit.
#[pyfunction]
fn boundary_mesh<'py>(py: Python<'py>, panels: Vec<Panel>) -> PyResult<(Batch<'py>, Batch<'py>, Batch<'py>)> {
    if panels.len() > 16384
        || panels.iter().any(|(_, h, w, a, b, _, _, _, _, _, _)| {
            !(0.10..=20.).contains(h)
                || !(0.025..=8.).contains(w)
                || !(0.14..=5.).contains(&norm(sub(flat(*b), flat(*a))))
        })
    {
        return Err(pyo3::exceptions::PyValueError::new_err("invalid boundary sections"));
    }
    let (a, b, c) = py.detach(move || {
        let (mut near, mut far, mut collision) = (Mesh::default(), Mesh::default(), Mesh::default());
        for panel in &panels {
            panel_parts(panel, &mut near, &mut far, &mut collision);
        }
        (near, far, collision)
    });
    Ok((a.done(py), b.done(py), c.done(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(boundary_metres, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_fit, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_mesh, m)?)?;
    Ok(())
}
