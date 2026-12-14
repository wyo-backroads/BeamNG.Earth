//! Directed highway warning profiles. Distances are horizontal metres along
//! the same road the sign is on. Branch edges block lane drops, never supply
//! lanes themselves. Unknown elevations break a descent, not the plan graph.
use crate::dm::Dm;
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;

type P = [f64; 3];
// end offset, road family (0 branch, 1 rural, 2 divided, 3 motorway),
// verified running lanes (zero if unknown), ending side (+1 left, -1 right),
// measured taper reach and speed.
type Meta = (usize, u8, u8, i8, f64, f64);
// kind (1 lane, 2 descent, 3 curves), station, extent, value, second value
// A signed lane count uses + for left. Signed curves use + for a first left.
type Hazard = (u8, f64, f64, i32, i32);
type Plan = (Vec<usize>, Vec<Hazard>);
const STEP: f64 = 10.;
struct Edge<'a> {
    p: &'a [P],
    length: f64,
    road: u8,
    lanes: u8,
    side: i8,
    taper: f64,
    speed: f64,
}
fn distance(a: P, b: P) -> f64 {
    (a[0] - b[0]).dhypot(a[1] - b[1])
}
fn axis(a: P, b: P) -> [f64; 2] {
    let d = distance(a, b).max(1e-9);
    [(b[0] - a[0]) / d, (b[1] - a[1]) / d]
}
fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn routes(edges: &[Edge<'_>]) -> Vec<Vec<usize>> {
    let cell = |p: P| ((p[0] / 8.).floor() as i64, (p[1] / 8.).floor() as i64);
    let mut starts = BTreeMap::<_, Vec<usize>>::new();
    for (i, e) in edges.iter().enumerate() {
        starts.entry(cell(e.p[0])).or_default().push(i);
    }
    let mut next = vec![None; edges.len()];
    let mut incoming = vec![0usize; edges.len()];
    for (i, e) in edges.iter().enumerate() {
        let n = e.p.len();
        let end = e.p[n - 1];
        let u = axis(e.p[n - 2], end);
        let (x, y) = cell(end);
        let mut count = 0;
        for ix in x - 1..=x + 1 {
            for iy in y - 1..=y + 1 {
                let Some(ids) = starts.get(&(ix, iy)) else {
                    continue;
                };
                for &j in ids {
                    let q = &edges[j];
                    let gap = distance(end, q.p[0]);
                    // An auxiliary strip may shift a ramp mouth off the
                    // centre line. Treat even that displaced fork as a stop.
                    if gap > if e.road == 0 || q.road == 0 { 6. } else { 0.75 } {
                        continue;
                    }
                    let alignment = dot(u, axis(q.p[0], q.p[1]));
                    if i == j || alignment < -0.8 {
                        continue;
                    } // opposite travel on a two-way edge
                    if (end[2] - q.p[0][2]).abs() > 2. {
                        continue;
                    }
                    count += 1;
                    incoming[j] += 1;
                    if e.road == q.road && e.road != 0 && alignment > 0.80 {
                        next[i] = Some(j);
                    }
                }
            }
        }
        if count != 1 {
            next[i] = None;
        }
    }
    let mut prev = vec![false; edges.len()];
    for j in &mut next {
        if let Some(k) = *j {
            if incoming[k] == 1 {
                prev[k] = true;
            } else {
                *j = None;
            }
        }
    }
    let mut out = Vec::new();
    for (i, e) in edges.iter().enumerate() {
        if e.road == 0 || prev[i] {
            continue;
        }
        let mut ids = vec![i];
        let mut tail = i;
        while let Some(j) = next[tail] {
            ids.push(j);
            tail = j;
        }
        out.push(ids);
    }
    out
}

fn lane_events(ids: &[usize], edges: &[Edge<'_>], s: &[f64], out: &mut Vec<Hazard>) {
    for j in 1..ids.len() {
        let a = &edges[ids[j - 1]];
        let b = &edges[ids[j]];
        if a.road < 2 || b.lanes == 0 || a.lanes != b.lanes + 1 || a.side == 0 || a.taper <= 0. {
            continue;
        }
        let start = s[j] - a.taper;
        // Both counts must hold across source boundaries for a usable run.
        let mut lo = j - 1;
        while lo > 0 && edges[ids[lo - 1]].lanes == a.lanes {
            lo -= 1;
        }
        let mut hi = j + 1;
        while hi < ids.len() && edges[ids[hi]].lanes == b.lanes {
            hi += 1;
        }
        let min = if a.road == 3 { 150. } else { 85. };
        if start - s[lo] < min || s[hi] - s[j] < min || a.taper > a.length + 0.5 {
            continue;
        }
        out.push((
            1,
            start,
            a.taper,
            i32::from(a.side) * i32::from(a.lanes),
            i32::from(b.lanes),
        ));
    }
}

fn descents(p: &[P], fast: bool, out: &mut Vec<Hazard>) {
    // Filter isolated DEM defects and reject impossible grades. A grade uses
    // 80 m of centreline. Require consecutive support, a real net fall and
    // approach evidence so a window clipped mid-descent cannot start a sign.
    let mut grades = vec![f64::NAN; p.len()];
    for i in 4..p.len().saturating_sub(4) {
        let w = &p[i - 4..=i + 4];
        if w.windows(2)
            .all(|q| (q[0][2] - q[1][2]).abs() <= STEP * 0.19)
        {
            grades[i] = (w[0][2] - w[8][2]) * 100. / (8. * STEP);
        }
    }
    let core = if fast { 4.45 } else { 6.0 };
    let mut i = 4;
    while i < grades.len() {
        if !grades[i].is_finite() || grades[i] < core {
            i += 1;
            continue;
        }
        let start = i;
        while i < grades.len() && grades[i] >= core - 1. {
            i += 1;
        }
        if start < 6
            || !grades[start - 2..start]
                .iter()
                .any(|g| g.is_finite() && *g < core)
            || i - start < 15
        {
            continue;
        }
        // Undo the symmetric filter's half-window lag on a flat-to-grade
        // change. Do not invent a start beyond an observed ramp.
        let mut begin = start;
        while start - begin < 4 && grades[begin - 1] >= core * 0.5 {
            begin -= 1;
        }
        let length = (i - 1 - begin) as f64 * STEP;
        let grade = (p[begin][2] - p[i - 1][2]) * 100. / length;
        let minimum = if fast {
            if grade >= 7. {
                260.
            } else if grade >= 5.8 {
                350.
            } else {
                450.
            }
        } else if grade >= 9. {
            180.
        } else {
            270.
        };
        if length < minimum || grade < core || grade > 16. {
            continue;
        }
        // A truncated downhill may support a grade warning, but cannot
        // supply a length plaque unless its real end is also supported.
        let extent = if grades[i].is_finite() { length } else { 0. };
        out.push((2, begin as f64 * STEP, extent, grade.round() as i32, 0));
    }
}

fn curves(p: &[P], fast: bool, speed: f64, out: &mut Vec<Hazard>) {
    // Heading change over ~30 m. Radius thresholds are simulation policy,
    // separate from the signed first-turn semantics. Retain a bend only with
    // substantial *accumulated* angle. One sharp source vertex cannot qualify.
    let radius = if fast {
        (speed * speed / 37.).clamp(180., 460.)
    } else {
        (speed * speed / 54.).clamp(60., 135.)
    };
    let threshold = 3. * STEP / radius;
    let mut bends = Vec::new();
    let mut turns = vec![0.; p.len()];
    for i in 3..p.len().saturating_sub(3) {
        let u = axis(p[i - 3], p[i]);
        let v = axis(p[i], p[i + 3]);
        turns[i] = (u[0] * v[1] - u[1] * v[0]).datan2(dot(u, v));
    }
    let mut i = 3;
    while i < turns.len() {
        if turns[i].abs() < threshold {
            i += 1;
            continue;
        }
        let direction = turns[i].signum();
        let a = i;
        let mut angle = 0.;
        while i < turns.len() && direction * turns[i] >= threshold * 0.65 {
            angle += turns[i].abs() / 3.;
            i += 1;
        }
        if i - a >= if fast { 7 } else { 4 }
            && angle >= if fast { 0.38 } else { 0.57 }
            && angle < 3.1
        {
            bends.push((a, i, direction as i32));
        }
    }
    let mut j = 0;
    while j < bends.len() {
        let (a, mut end, side) = bends[j];
        let first = j;
        j += 1;
        while j < bends.len()
            && bends[j].2 != bends[j - 1].2
            && bends[j].0 - end <= if fast { 30 } else { 16 }
        {
            end = bends[j].1;
            j += 1;
        }
        if j - first >= 2 && end + 4 < p.len() {
            out.push((3, a as f64 * STEP, (end - a) as f64 * STEP, side, 0));
        }
    }
}

fn inspect(ids: Vec<usize>, edges: &[Edge<'_>]) -> Option<Plan> {
    let mut s = vec![0.];
    let mut p = Vec::new();
    let mut station = 0.;
    let mut last: Option<P> = None;
    let mut speed = f64::INFINITY;
    for &id in &ids {
        let e = &edges[id];
        speed = speed.min(e.speed);
        for &b in e.p {
            if let Some(a) = last {
                let d = distance(a, b);
                if d > 1e-8 {
                    while p.len() as f64 * STEP < station + d {
                        let t = (p.len() as f64 * STEP - station) / d;
                        p.push([
                            a[0] + (b[0] - a[0]) * t,
                            a[1] + (b[1] - a[1]) * t,
                            a[2] + (b[2] - a[2]) * t,
                        ]);
                    }
                    station += d;
                }
            }
            last = Some(b);
        }
        s.push(station);
    }
    let fast = edges[ids[0]].road == 3 || speed >= 100.;
    let mut hazards = Vec::new();
    lane_events(&ids, edges, &s, &mut hazards);
    descents(&p, fast, &mut hazards);
    curves(&p, fast, speed, &mut hazards);
    (!hazards.is_empty()).then_some((ids, hazards))
}

#[pyfunction]
pub fn road_warning_events(
    py: Python<'_>,
    xyz: PyReadonlyArray2<'_, f64>,
    meta: Vec<Meta>,
) -> PyResult<Vec<Plan>> {
    let invalid = || PyValueError::new_err("invalid directed road warning profile");
    if xyz.shape()[1] != 3 {
        return Err(invalid());
    }
    let points: Vec<P> = xyz
        .as_slice()?
        .chunks_exact(3)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    if !points.iter().all(|q| q[0].abs() < 1e7 && q[1].abs() < 1e7) {
        return Err(invalid());
    }
    let mut edges = Vec::new();
    let mut start = 0;
    let mut total = 0.;
    for (end, road, lanes, side, taper, speed) in meta {
        if end < start + 2
            || end > points.len()
            || road > 3
            || lanes > 12
            || !(-1..=1).contains(&side)
            || !taper.is_finite()
            || !speed.is_finite()
        {
            return Err(invalid());
        }
        let p = &points[start..end];
        let length = p.windows(2).map(|w| distance(w[0], w[1])).sum::<f64>();
        total += length;
        if total > 10_000_000. {
            return Err(invalid());
        }
        edges.push(Edge {
            p,
            length,
            road,
            lanes,
            side,
            taper,
            speed,
        });
        start = end;
    }
    if start != points.len() {
        return Err(invalid());
    }
    Ok(py.detach(|| {
        routes(&edges)
            .into_iter()
            .filter_map(|ids| inspect(ids, &edges))
            .collect()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slopes_are_directional_and_spikes_are_not_hills() {
        let mut p: Vec<P> = (0..171)
            .map(|i| {
                let x = i as f64 * 10.;
                [x, 0., 200. - 0.05 * (x - 600.).clamp(0., 800.)]
            })
            .collect();
        let mut events = Vec::new();
        descents(&p, true, &mut events);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].3, 5);
        assert!((events[0].1 - 600.).abs() <= 10.);
        assert!((events[0].2 - 800.).abs() <= 30.);
        events.clear();
        p.reverse();
        descents(&p, true, &mut events);
        for q in &mut p {
            q[2] = 50.;
        }
        p[80][2] = 200.;
        descents(&p, true, &mut events);
        assert!(events.is_empty());
    }

    #[test]
    fn one_to_one_and_known_counts_required() {
        let xyz = [
            [0., 0., 0.],
            [600., 0., 0.],
            [950., 0., 0.],
            [920., -50., 0.],
        ];
        let edge = |p, road, lanes| Edge {
            p,
            length: 350.,
            road,
            lanes,
            side: -1,
            taper: 50.,
            speed: 110.,
        };
        let mut edges = vec![edge(&xyz[..2], 3, 3), edge(&xyz[1..3], 3, 2)];
        assert_eq!(routes(&edges), vec![vec![0, 1]]);
        assert_eq!(
            inspect(vec![0, 1], &edges).unwrap().1,
            vec![(1, 550., 50., -3, 2)]
        );
        edges[1].lanes = 0;
        assert!(inspect(vec![0, 1], &edges).is_none());
        edges.push(edge(&xyz[1..], 0, 1));
        assert_eq!(routes(&edges), vec![vec![0], vec![1]]);
    }
}
