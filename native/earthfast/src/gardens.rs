//! Local ground-level garden evidence. All decisions use world coordinates,
//! not the order in which a neighbouring house or source tile was loaded.
use crate::dm::Dm;
use pyo3::prelude::*;
use std::collections::BTreeMap;

type XY = [f64; 2];
type Line = [XY; 2];
type Quad = [XY; 4];
fn sub(a: XY, b: XY) -> XY {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: XY, b: XY) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn pos(a: XY, dir: XY, d: f64) -> XY {
    [a[0] + d * dir[0], a[1] + d * dir[1]]
}
fn length(a: XY) -> f64 {
    a[0].dhypot(a[1])
}
fn normalized(a: XY) -> XY {
    let n = length(a).max(1e-8);
    [a[0] / n, a[1] / n]
}
fn distance(point: XY, [a, b]: Line) -> f64 {
    let d = sub(b, a);
    let t = (dot(sub(point, a), d) / dot(d, d).max(1e-10)).clamp(0., 1.);
    length(sub(pos(a, d, t), point))
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Boundary,
    Plot,
    Access,
    Tree,
    Home,
}

struct Item {
    edge: Line,
    kind: Kind,
    radius: f64,
}

const CELL: f64 = 24.;
fn cell(z: f64) -> i32 {
    (z / CELL).floor() as i32
}
fn bounds([a, b]: Line, r: f64) -> [i32; 4] {
    [
        cell(a[0].min(b[0]) - r),
        cell(a[1].min(b[1]) - r),
        cell(a[0].max(b[0]) + r),
        cell(a[1].max(b[1]) + r),
    ]
}

#[pyclass(frozen)]
pub struct GardenLayout {
    items: Vec<Item>,
    cells: BTreeMap<(i32, i32), Vec<usize>>,
    long: Vec<usize>,
}
impl GardenLayout {
    fn insert(&mut self, edge: Line, kind: Kind, radius: f64) {
        if edge.iter().flatten().any(|v| !v.is_finite()) || !radius.is_finite() {
            return;
        }
        let id = self.items.len();
        self.items.push(Item { edge, kind, radius });
        let [x0, y0, x1, y1] = bounds(edge, radius);
        if x1.saturating_sub(x0) > 12 || y1.saturating_sub(y0) > 12 {
            self.long.push(id);
            return;
        }
        for x in x0..=x1 {
            for y in y0..=y1 {
                self.cells.entry((x, y)).or_default().push(id);
            }
        }
    }
    fn near(&self, edge: Line, r: f64) -> impl Iterator<Item = &Item> {
        let [x0, y0, x1, y1] = bounds(edge, r);
        let mut ids = self.long.clone();
        if x1.saturating_sub(x0) > 12 || y1.saturating_sub(y0) > 12 {
            ids = (0..self.items.len()).collect();
        } else {
            for x in x0..=x1 {
                for y in y0..=y1 {
                    if let Some(bucket) = self.cells.get(&(x, y)) {
                        ids.extend_from_slice(bucket);
                    }
                }
            }
            ids.sort_unstable();
            ids.dedup();
        }
        ids.into_iter().map(|i| &self.items[i])
    }
}

// Clip an observed segment to a narrow band about a candidate. Project
// *only* the part in the band. This matters for splayed or kinked ends.
fn projected(mut u: XY, mut v: XY, limit: f64) -> Option<(f64, f64)> {
    if u[1] > v[1] {
        std::mem::swap(&mut u, &mut v);
    }
    if u[1] > limit || v[1] < -limit {
        return None;
    }
    let d = sub(v, u);
    let a = if u[1] < -limit {
        u[0] + (-limit - u[1]) * d[0] / d[1]
    } else {
        u[0]
    };
    let b = if v[1] > limit {
        v[0] + (limit - v[1]) * d[0] / d[1]
    } else {
        v[0]
    };
    Some((a.min(b), a.max(b)))
}

#[pymethods]
impl GardenLayout {
    #[new]
    fn new(
        mapped: Vec<Line>,
        plots: Vec<Line>,
        gates: Vec<[f64; 3]>,
        trees: Vec<Line>,
        homes: Vec<XY>,
    ) -> Self {
        let mut index = Self {
            items: Vec::new(),
            cells: BTreeMap::new(),
            long: Vec::new(),
        };
        for line in mapped {
            index.insert(line, Kind::Boundary, 0.);
        }
        for line in plots {
            index.insert(line, Kind::Plot, 0.);
        }
        for [x, y, r] in gates {
            index.insert([[x, y]; 2], Kind::Access, r.max(0.));
        }
        for line in trees {
            index.insert(line, Kind::Tree, 0.6);
        }
        for p in homes {
            index.insert([p; 2], Kind::Home, 0.);
        }
        index
    }

    /// Reserve mapped stems and access independently of enclosure evidence.
    /// A gate next to this lawn also reserves a walk from the owning house.
    #[pyo3(signature=(point, radius, entry=None, lawn=None))]
    fn free(&self, point: XY, radius: f64, entry: Option<XY>, lawn: Option<Quad>) -> bool {
        let extent = if lawn.is_some() { 42. } else { radius };
        !self.near([point; 2], extent).any(|i| {
            if !matches!(i.kind, Kind::Access | Kind::Tree) {
                return false;
            }
            if distance(point, i.edge) < i.radius + radius {
                return true;
            }
            if let (Kind::Access, Some(door), Some(q)) = (i.kind, entry, lawn) {
                let gate = i.edge[0];
                return distance(point, [door, gate]) < 0.7 + radius
                    && (0..4).any(|k| distance(gate, [q[k], q[(k + 1) % 4]]) <= 2.5 + i.radius);
            }
            false
        })
    }

    /// If terrain or an outbuilding forced a compact lawn inside a larger
    /// mapped U, do not use that fallback rectangle as a second enclosure.
    /// Require parallel coverage on *each* side, always outside the lawn.
    fn enclosed(&self, lawn: Quad) -> bool {
        let [a, b, c, d] = lawn;
        let centre = pos(a, sub(c, a), 0.5);
        for (i, edge) in [[a, d], [d, c], [c, b]].into_iter().enumerate() {
            let axis = normalized(sub(edge[1], edge[0]));
            let length_m = length(sub(edge[1], edge[0]));
            let normal = [-axis[1], axis[0]];
            let sign = dot(sub(centre, edge[0]), normal).signum();
            let width = if i == 1 { 16. } else { 5.5 };
            let mut cover = Vec::new();
            for item in self.near(edge, width) {
                if item.kind != Kind::Boundary {
                    continue;
                }
                let [u, v] = item.edge.map(|p| {
                    let delta = sub(p, edge[0]);
                    [dot(delta, axis), dot(delta, normal) * sign]
                });
                let d = sub(v, u);
                if d[0].abs() < 0.94 * length(d) || u[1].max(v[1]) > 0. {
                    continue;
                }
                if let Some((l, h)) = projected(u, v, width) {
                    cover.push((l, h));
                }
            }
            cover.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut metres = 0.;
            let mut end = 0.0_f64;
            for (l, h) in cover {
                metres += (h.min(length_m) - l.max(end)).max(0.);
                end = end.max(h);
            }
            if metres < length_m * 0.68 {
                return false;
            }
        }
        true
    }

    /// Choose independently supported intervals, retaining the original gate
    /// reveal and never joining two mapped fragments across an unexplained gap.
    fn runs(&self, edge: Line, own: XY, supported: bool, party: bool) -> Vec<Line> {
        let [a, b] = edge;
        let span = length(sub(b, a));
        if !(1.1..=64.).contains(&span) {
            return vec![];
        }
        let axis = normalized(sub(b, a));
        let normal = [-axis[1], axis[0]];
        let local = |p| {
            let d = sub(p, a);
            [dot(d, axis), dot(d, normal)]
        };
        let house = local(own);
        let mut used = Vec::new();
        let mut layout = Vec::new();
        let mut observed = Vec::new();
        let mut close = 0.;
        let mut adjacent = false;
        let mut connected = [false; 2];
        for item in self.near(edge, 18.) {
            let [u, v] = item.edge.map(local);
            match item.kind {
                Kind::Access | Kind::Tree => {
                    let avoid = item.radius + 0.45;
                    if let Some((s, e)) = projected(u, v, avoid) {
                        used.push((s - avoid, e + avoid));
                    } else if item.kind == Kind::Access && u[1].abs() < 5. && u[1] * house[1] < 0. {
                        // A gate farther out on a mapped property still needs
                        // access across a shorter, inferred lawn.
                        let t = house[1] / (house[1] - u[1]);
                        let s = house[0] + t * (u[0] - house[0]);
                        used.push((s - avoid, s + avoid));
                    }
                    continue;
                }
                Kind::Home => {
                    // Opposite houses near a common bisector can both propose
                    // an inset divider. Assign it once to the western (or
                    // southern on N/S pairs) house, even across tile seams.
                    let d = sub(item.edge[0], own);
                    if party
                        && u[1] * house[1] < 0.
                        && (u[1] + house[1]).abs() <= 3.5
                        && (u[0] - house[0]).abs() <= 3.
                        && length(d) <= 44.
                    {
                        let k = if d[0].abs() >= d[1].abs() { 0 } else { 1 };
                        if d[k] < 0. {
                            return vec![];
                        }
                        adjacent = true;
                    }
                    continue;
                }
                _ => {}
            }
            let d = sub(v, u);
            if length(d) < 0.02 {
                continue;
            }
            let parallel = d[0].abs() >= 0.94 * length(d);
            if item.kind == Kind::Plot {
                if parallel {
                    if let Some(band) = projected(u, v, 1.6) {
                        layout.push(band);
                    }
                }
                continue;
            }
            if let Some((s, e)) = projected(u, v, 8.) {
                let n = e.min(span + 3.) - s.max(-3.);
                if n > 0. {
                    close += (n * 1000.).round();
                }
            }
            if let Some((s, e)) = projected(u, v, 0.55) {
                if s <= 0.8 && e >= -0.8 {
                    connected[0] = true;
                }
                if s <= span + 0.8 && e >= span - 0.8 {
                    connected[1] = true;
                }
                used.push((s - 0.42, e + 0.42));
            }
            if !parallel {
                continue;
            }
            // Larger mapped enclosures can lie beyond the conservative lawn
            // inset. Only count a farther line on the *outside* of this edge.
            let exterior = house[1] * u[1].min(v[1]) <= 0. && house[1] * u[1].max(v[1]) <= 0.;
            let band = if exterior { 3.5 } else { 1.5 };
            if let Some((s, e)) = projected(u, v, band) {
                if e > 0. && s < span {
                    observed.push((s, e));
                    used.push((s - 0.5, e + 0.5));
                }
            }
        }
        let dense = close >= 2200. * span.max(6.);
        used.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut cursor = 0.0_f64;
        let mut result = Vec::new();
        used.push((span, span));
        for (s, e) in used {
            let end = s.min(span);
            if end - cursor >= 1.1 {
                let internal = observed.iter().any(|(_, b)| *b <= cursor)
                    && observed.iter().any(|(a, _)| *a >= end);
                // The crossing wall itself already took its post clearance
                // from the free interval, including at a splayed corner.
                let joins =
                    (cursor <= 1.25 && connected[0]) || (end >= span - 1.25 && connected[1]);
                let warranted = if observed.is_empty() {
                    !dense && (supported || adjacent || connected.iter().all(|x| *x))
                } else {
                    !dense && joins && (supported || adjacent)
                };
                if !internal {
                    if warranted {
                        result.push([pos(a, axis, cursor), pos(a, axis, end)]);
                    } else if !dense {
                        // A private mapped garden edge can support just part of
                        // the missing run. Do not extrapolate outside its span.
                        layout.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        let mut start = cursor;
                        for &(l, h) in &layout {
                            let x = l.max(start);
                            let y = h.min(end);
                            if y - x >= 1.1 {
                                result.push([pos(a, axis, x), pos(a, axis, y)]);
                                start = y;
                            }
                        }
                    }
                }
            }
            cursor = cursor.max(e);
            if cursor >= span {
                break;
            }
        }
        result
    }

    /// Fit a splayed lawn between observed side lines. Each side must
    /// originate near the facade. An isolated neighbour's wall is not a lot.
    fn shapes(
        &self,
        middle: XY,
        axis: XY,
        out: XY,
        width: f64,
        planes: Vec<[f64; 3]>,
    ) -> Vec<(Quad, Quad)> {
        let local = |p| {
            let d = sub(p, middle);
            [dot(d, axis), dot(d, out)]
        };
        let mut sides: [Vec<[f64; 4]>; 2] = Default::default();
        let mut cap = 37.;
        for item in self.near([middle, pos(middle, out, 36.)], 15.) {
            if !matches!(item.kind, Kind::Boundary | Kind::Plot) {
                continue;
            }
            let [mut a, mut b] = item.edge.map(local);
            if a[1] > b[1] {
                std::mem::swap(&mut a, &mut b);
            }
            let delta = sub(b, a);
            if delta[1] <= 0.22 * delta[0].abs() && a[0] * b[0] <= 0. && a[1] > 4. {
                cap = a[1].min(cap);
            }
            if delta[1] < 1. || delta[0].abs() > 0.34 * delta[1] || a[1] > 36. || b[1] < 1. {
                continue;
            }
            let slope = delta[0] / delta[1];
            let start = a[0] - a[1] * slope;
            if start.abs() < 1.8 || start.abs() > (width * 0.5 + 4.).min(13.) {
                continue;
            }
            sides[usize::from(start > 0.)].push([a[1], b[1], start, slope]);
        }
        let mut chosen = [[0.; 3]; 2];
        for (i, lines) in sides.iter_mut().enumerate() {
            lines.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mut best = f64::INFINITY;
            for (k, &[a, b, x, s]) in lines.iter().enumerate() {
                if a > 4. {
                    break;
                }
                let mut end = b;
                for &[l, h, y, t] in &lines[k + 1..] {
                    if l > end + 1.2 {
                        break;
                    }
                    if (x - y + (s - t) * h).abs() < 0.7 && (x - y + (s - t) * l).abs() < 0.7 {
                        end = end.max(h);
                    }
                }
                let score = (x.abs() - width * 0.5).abs() - 0.08 * end.min(36.);
                if end > 4. && score < best {
                    chosen[i] = [x, s, end];
                    best = score;
                }
            }
            if !best.is_finite() {
                return vec![];
            }
        }
        let depth = (chosen[0][2].min(chosen[1][2]).min(cap) - 0.9).min(36.);
        let mut fits = Vec::new();
        for length in [depth, depth * 0.78, depth * 0.55, depth * 0.35] {
            if length < 3.5 {
                continue;
            }
            let mut lawn = [[0.; 2]; 4];
            let mut margin = lawn;
            let mut valid = true;
            for (j, y) in [0., length].into_iter().enumerate() {
                let [mut l, mut r] = chosen.map(|[x, s, _]| x + y * s);
                l += 0.96;
                r -= 0.96;
                for &[sx, sy, room] in &planes {
                    let left = room - y * sy;
                    if sx > 1e-8 {
                        r = r.min(left / sx);
                    } else if sx < -1e-8 {
                        l = l.max(left / sx);
                    } else if left < 0. {
                        valid = false;
                    }
                }
                if r - l < 3.5 || l > 0. || r < 0. {
                    valid = false;
                    break;
                }
                for (k, x) in [l, r].into_iter().enumerate() {
                    let idx = if j == 0 { k } else { 3 - k };
                    lawn[idx] = pos(pos(middle, axis, x), out, y);
                    margin[idx] = pos(
                        pos(middle, axis, x + if k == 0 { -0.42 } else { 0.42 }),
                        out,
                        y + if j == 0 { -0.4 } else { 0.4 },
                    );
                }
            }
            if valid {
                fits.push((lawn, margin));
            }
        }
        fits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_corroborated_outer_extensions() {
        let edge = [[0., 0.], [10., 0.]];
        let owner = [5., -4.];
        let half = [[0., 1.], [5., 1.]];
        let visible = |other| {
            GardenLayout::new(vec![half, other], vec![], vec![], vec![], vec![])
                .runs(edge, owner, true, false)
        };
        assert!(visible([[7., 1.], [10., 1.]]).is_empty());
        let joined = visible([[10., -5.], [10., 0.]]);
        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0][0][0], 5.5);
        assert!(joined[0][1][0] > 9. && joined[0][1][0] < 10.);
    }

    #[test]
    fn inner_enclosures_need_all_three_sides() {
        let q = [[0., 0.], [8., 0.], [8., 8.], [0., 8.]];
        let mut index = GardenLayout::new(
            vec![[[-2., 0.], [-2., 20.]], [[10., 20.], [10., 0.]]],
            vec![],
            vec![],
            vec![],
            vec![],
        );
        assert!(!index.enclosed(q));
        index.insert([[-2., 20.], [10., 20.]], Kind::Boundary, 0.);
        assert!(index.enclosed(q));
    }

    #[test]
    fn preserve_door_walk_to_side_gate() {
        let q = [[0., 0.], [8., 0.], [8., 8.], [0., 8.]];
        let index = GardenLayout::new(vec![], vec![], vec![[9., 7., 1.]], vec![], vec![]);
        assert!(index.free([6.5, 3.5], 0.7, None, None));
        assert!(!index.free([6.5, 3.5], 0.7, Some([4., 0.]), Some(q)));
    }
}
