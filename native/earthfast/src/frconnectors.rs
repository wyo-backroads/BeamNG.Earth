//! Bounded, directed walks between a surface road and a motorway.
//! Edges retain the original part index and direction for matching labels,
//! painted lanes and stations. Never join a crossing by XY intersection.
use crate::dm::Dm;
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::{BTreeMap, BTreeSet};

type Point = [f64; 3];
// End point index (exclusive), family (0 surface, 1 link, 2 motorway),
// direction, forward source way IDs at the start/end of a merged feature.
// Final two fields carry shared source connector IDs (zero if unknown).
type Meta = (usize, u8, i8, u64, u64, u32, u32);
type Key = (usize, i8);
type Decision = (Key, Vec<Vec<Key>>);
const LINK: u8 = 1;
const MAIN: u8 = 2;
const WALK_M: f64 = 440.;
const MAX_EDGES: usize = 12;
const MAX_VISITS: usize = 80;

#[derive(Clone)]
struct Edge {
    key: Key,
    kind: u8,
    start_id: u32,
    end_id: u32,
    from: u64,
    to: u64,
    start: Point,
    end: Point,
    depart: [f64; 2],
    arrive: [f64; 2],
    length: f64,
}

fn gap(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).dhypot(a[1] - b[1])
}

fn tangent(points: &[Point], reverse: bool) -> [f64; 2] {
    let at = |i: usize| points[if reverse { points.len() - 1 - i } else { i }];
    let p = at(0);
    let mut q = p;
    for i in 1..points.len() {
        q = at(i);
        if gap(p, q) >= 7. {
            break;
        }
    }
    let distance = gap(p, q).max(0.01);
    [(q[0] - p[0]) / distance, (q[1] - p[1]) / distance]
}

fn turns(edges: &[Edge], banned: &BTreeSet<(u64, u64)>) -> Vec<Vec<usize>> {
    let cell = |p: Point| ((p[0] / 8.).floor() as i32, (p[1] / 8.).floor() as i32);
    let mut starts = BTreeMap::<_, Vec<usize>>::new();
    for (i, edge) in edges.iter().enumerate() {
        starts.entry(cell(edge.start)).or_default().push(i);
    }
    let mut next = vec![vec![]; edges.len()];
    for (i, edge) in edges.iter().enumerate() {
        let (x, y) = cell(edge.end);
        for u in x - 1..=x + 1 {
            for v in y - 1..=y + 1 {
                let Some(options) = starts.get(&(u, v)) else {
                    continue;
                };
                for &j in options {
                    let arm = &edges[j];
                    let mapped = edge.end_id != 0 && arm.start_id != 0;
                    if edge.key.0 == arm.key.0
                        || (mapped && edge.end_id != arm.start_id)
                        || gap(edge.end, arm.start) > if mapped { 5. } else { 1.8 }
                        || (edge.end[2] - arm.start[2]).abs() > 1.15
                        || (edge.to != arm.from && banned.contains(&(edge.to, arm.from)))
                    {
                        continue;
                    }
                    let dot = edge.arrive[0] * arm.depart[0] + edge.arrive[1] * arm.depart[1];
                    if dot >= -0.7986 {
                        next[i].push(j);
                    }
                }
            }
        }
        next[i].sort_unstable();
    }
    next
}

struct Search<'a> {
    edges: &'a [Edge],
    next: &'a [Vec<usize>],
    visits: usize,
    paths: Vec<Vec<Key>>,
}

impl Search<'_> {
    fn follow(&mut self, path: &mut Vec<Key>, at: usize, remaining: f64) {
        if self.visits >= MAX_VISITS || path.len() > MAX_EDGES || remaining < 0. {
            return;
        }
        self.visits += 1;
        let e = &self.edges[at];
        if path.iter().any(|p| p.0 == e.key.0) {
            return;
        }
        path.push(e.key);
        // Collapse short channelisation pieces but keep every actual fork
        // as its own candidate. A terminal label belongs to this path only.
        if e.kind == MAIN || (e.kind == 0 && e.length >= 72.) {
            self.paths.push(path[1..].to_vec());
        } else {
            for &j in &self.next[at] {
                self.follow(path, j, remaining - e.length);
            }
        }
        path.pop();
    }
}

fn resolve(edges: &[Edge], banned: &BTreeSet<(u64, u64)>) -> Vec<Decision> {
    let next = turns(edges, banned);
    let mut result = vec![];
    for (i, e) in edges.iter().enumerate() {
        if e.kind == MAIN
            || !(2..=4).contains(&next[i].len())
            || next[i].iter().any(|&j| edges[j].kind == MAIN)
            || (e.kind != LINK && !next[i].iter().any(|&j| edges[j].kind == LINK))
        {
            continue;
        }
        let mut search = Search {
            edges,
            next: &next,
            visits: 0,
            paths: vec![],
        };
        let mut path = vec![e.key];
        for &j in &next[i] {
            search.follow(&mut path, j, WALK_M);
        }
        let branches: BTreeSet<_> = search.paths.iter().map(|p| p[0]).collect();
        // A missing continuation is not permission to relabel the other
        // branch. The caller retains the highway pass for motorway-only forks.
        if search.visits < MAX_VISITS && branches.len() == next[i].len() {
            result.push((e.key, search.paths));
        }
    }
    result
}

/// Enumerate legal connector paths. Metadata offsets index a flat ENU point array.
#[pyfunction]
pub fn connector_paths(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    meta: Vec<Meta>,
    banned: Vec<(u64, u64)>,
) -> PyResult<Vec<Decision>> {
    let invalid = || PyValueError::new_err("invalid connector graph");
    if points.shape()[1] != 3 || meta.len() > 8192 || points.shape()[0] > 1_000_000 {
        return Err(invalid());
    }
    let points: Vec<Point> = points
        .as_slice()?
        .chunks_exact(3)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    let mut edges = vec![];
    let mut start = 0;
    for (i, (stop, kind, dir, a, b, u, v)) in meta.into_iter().enumerate() {
        if stop < start + 2 || stop > points.len() || kind > MAIN || !(-1..=1).contains(&dir) {
            return Err(invalid());
        }
        let line = &points[start..stop];
        start = stop;
        if !line.iter().flatten().all(|v| v.abs() < 1e7) {
            continue;
        }
        let length = line.windows(2).map(|p| gap(p[0], p[1])).sum::<f64>();
        if length < 0.2 {
            continue;
        }
        for sense in [1, -1] {
            if dir != 0 && dir != sense {
                continue;
            }
            let reverse = sense < 0;
            let last = line.len() - 1;
            let tail = tangent(line, !reverse);
            edges.push(Edge {
                key: (i, sense),
                kind,
                start_id: if reverse { v } else { u },
                end_id: if reverse { u } else { v },
                from: if reverse { b } else { a },
                to: if reverse { a } else { b },
                start: line[if reverse { last } else { 0 }],
                end: line[if reverse { 0 } else { last }],
                depart: tangent(line, reverse),
                arrive: [-tail[0], -tail[1]],
                length,
            });
        }
    }
    if start != points.len() {
        return Err(invalid());
    }
    let banned = banned.into_iter().collect();
    Ok(py.detach(|| resolve(&edges, &banned)))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn edge(id: usize, kind: u8, start: Point, end: Point) -> Edge {
        let line = [start, end];
        let d = tangent(&line, false);
        Edge {
            key: (id, 1),
            kind,
            start_id: 0,
            end_id: 0,
            from: id as u64 + 1,
            to: id as u64 + 1,
            start,
            end,
            depart: d,
            arrive: d,
            length: gap(start, end),
        }
    }
    #[test]
    fn chained_split_respects_grade_oneway_and_turns() {
        let mut edges = vec![
            edge(0, 0, [-120., 0., 0.], [0., 0., 0.]),
            edge(1, 0, [0., 0., 0.], [120., 0., 0.]),
            edge(2, 1, [0., 0., 0.], [0., -20., 0.]),
            edge(3, 1, [0., -20., 0.], [0., -40., 0.]),
            edge(4, 2, [0., -40., 0.], [0., -160., 0.]),
        ];
        let hits = resolve(&edges, &BTreeSet::new());
        assert_eq!(
            hits,
            vec![((0, 1), vec![vec![(1, 1)], vec![(2, 1), (3, 1), (4, 1)]])]
        );
        assert!(resolve(&edges, &BTreeSet::from([(1, 3)])).is_empty());
        assert!(resolve(&edges, &BTreeSet::from([(3, 4)])).is_empty());
        edges[2].end_id = 8;
        edges[3].start_id = 9;
        assert!(resolve(&edges, &BTreeSet::new()).is_empty());
        edges[3].start_id = 8;
        edges[3].start[0] = 3.;
        assert_eq!(resolve(&edges, &BTreeSet::new()).len(), 1);
        edges[3].start[2] = 4.;
        assert!(resolve(&edges, &BTreeSet::new()).is_empty());
        edges[3] = edge(3, 1, [0., -40., 0.], [0., -20., 0.]);
        assert!(resolve(&edges, &BTreeSet::new()).is_empty());
    }
}
