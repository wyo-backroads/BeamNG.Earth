//! Mapped non-motorised ground paths. Keep a small transverse influence,
//! never a profile with road priority, and no endcap across a cut span.
use crate::dm::Dm;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

const CELL: f64 = 16.;
const SHOULDER: f64 = 0.45;
type Bin = (i32, i32);

struct Segment {
    x: f64,
    y: f64,
    dx: f64,
    dy: f64,
    l2: f64,
    half: f64,
    gain: f64,
}
#[pyclass(module = "earthfast", frozen)]
struct FrPathIndex {
    lines: Vec<Segment>,
    bins: HashMap<Bin, Vec<usize>>,
}

fn bin(x: f64) -> i32 {
    (x / CELL).floor() as i32
}

fn fade(d: f64) -> f64 {
    let t = d.clamp(0., 1.);
    1. - t * t * (3. - 2. * t)
}

#[pymethods]
impl FrPathIndex {
    #[new]
    fn new(py: Python<'_>, lines: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        let a = lines.as_array();
        if a.ncols() != 6 {
            return Err(PyValueError::new_err("expected x0 y0 x1 y1 half gain"));
        }
        Ok(crate::release(py, a.nrows(), || {
            let mut index = Self {
                lines: Vec::new(),
                bins: HashMap::new(),
            };
            for row in a.rows() {
                let (x, y) = (row[0], row[1]);
                let (dx, dy) = (row[2] - x, row[3] - y);
                let l2 = dx * dx + dy * dy;
                let (half, gain) = (row[4], row[5]);
                if !(1e-8..=4e8).contains(&l2)
                    || !(0.1..=4.).contains(&half)
                    || !(0.0..=1.).contains(&gain)
                    || x.abs() > 1e7
                    || y.abs() > 1e7
                {
                    continue;
                }
                let i = index.lines.len();
                index.lines.push(Segment {
                    x,
                    y,
                    dx,
                    dy,
                    l2,
                    half,
                    gain,
                });
                // Bound the cost of an oblique line by its length, not its box area.
                let pieces = (dx.abs().max(dy.abs()) / CELL).ceil().max(1.) as usize;
                let r = half + SHOULDER;
                for j in 0..pieces {
                    let (t, u) = (j as f64 / pieces as f64, (j + 1) as f64 / pieces as f64);
                    let (x0, y0, x1, y1) = (x + t * dx, y + t * dy, x + u * dx, y + u * dy);
                    for a in bin(x0.min(x1) - r)..=bin(x0.max(x1) + r) {
                        for b in bin(y0.min(y1) - r)..=bin(y0.max(y1) + r) {
                            let ids = index.bins.entry((a, b)).or_default();
                            if ids.last() != Some(&i) {
                                ids.push(i);
                            }
                        }
                    }
                }
            }
            index
        }))
    }
}

// Winner takes one sample even where map cells repeat features. Lexical
// coordinate ties make the winning height independent of source order.
type HitArrays<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<f64>>);
#[pyfunction]
fn frpath_hits<'py>(
    py: Python<'py>,
    cells: Vec<Py<FrPathIndex>>,
    east: PyReadonlyArray1<'py, f64>,
    north: PyReadonlyArray1<'py, f64>,
) -> PyResult<HitArrays<'py>> {
    let (e, n) = (east.as_array(), north.as_array());
    if e.len() != n.len() {
        return Err(PyValueError::new_err("mismatched path coordinates"));
    }
    let indexes: Vec<_> = cells.iter().map(|c| c.get()).collect();
    let (ids, values) = crate::release(py, e.len(), || {
        let mut ids = Vec::new();
        let mut values = Vec::new();
        // Adjacent terrain samples usually share a bin. Reuse that bin
        // across one row, including an empty result on open terrain.
        let mut previous = None;
        let mut nearby = Vec::new();
        for (i, (&x, &y)) in e.iter().zip(n.iter()).enumerate() {
            let mut best = (0., 0., 0., 0.);
            let key = (bin(x), bin(y));
            if previous != Some(key) {
                previous = Some(key);
                nearby.clear();
                for idx in &indexes {
                    if let Some(lines) = idx.bins.get(&key) {
                        nearby.extend(lines.iter().map(|&k| &idx.lines[k]));
                    }
                }
            }
            for a in &nearby {
                let t = ((x - a.x) * a.dx + (y - a.y) * a.dy) / a.l2;
                if !(0.0..=1.0).contains(&t) {
                    continue;
                }
                let (px, py) = (a.x + t * a.dx, a.y + t * a.dy);
                let d = (x - px).dhypot(y - py);
                let weight = a.gain * fade((d - a.half) / SHOULDER);
                let cand = (weight, -d, px, py);
                if weight > 0. && cand > best {
                    best = cand;
                }
            }
            if best.0 > 0. {
                ids.push(i as i64);
                values.extend_from_slice(&[best.2, best.3, best.0]);
            }
        }
        (ids, values)
    });
    let data = Array2::from_shape_vec((ids.len(), 3), values).unwrap();
    Ok((ids.into_pyarray(py), data.into_pyarray(py)))
}

/// Two end corrections to the straight deck between the landings. A
/// constant pitch through the first strip (a real mesh edge) eases out
/// with zero derivative in the interior. Never extrapolate a bank slope
/// through a whole span. Side-to-side tilt eases out over the same strip.
#[pyfunction]
fn frpath_deck<'py>(
    py: Python<'py>,
    arc: PyReadonlyArray1<'py, f64>,
    ends: PyReadonlyArray2<'py, f64>,
    half: f64,
    probe: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (s, z) = (arc.as_array(), ends.as_array());
    if s.len() < 3
        || s[0] != 0.
        || s.iter()
            .zip(s.iter().skip(1))
            .any(|(&a, &b)| !(b > a && b.is_finite()))
        || z.dim() != (2, 4)
        || !z.iter().all(|v| v.is_finite())
        || !(half > 0. && probe > 0.)
    {
        return Err(PyValueError::new_err(
            "expected positive deck arc and two centre/approach/left/right heights",
        ));
    }
    let l = s[s.len() - 1];
    let grade = (z[[1, 0]] - z[[0, 0]]) / l;
    let reach = (l * 0.5).min(10.);
    let mut result = Array2::zeros((s.len(), 2));
    for (i, &d) in s.iter().enumerate() {
        result[[i, 0]] = z[[0, 0]] + grade * d;
        let (j, u, sign, step) = if d <= l / 2. {
            (0, d, 1., s[1])
        } else {
            (1, l - d, -1., l - s[s.len() - 2])
        };
        if u >= reach {
            continue;
        }
        let damp = fade((u - step) / (reach - step).max(1e-6));
        let slope = (z[[j, 0]] - z[[j, 1]]) / probe;
        // A sharply falling riverbank sampled just outside the mapped
        // landing is not a stair or a ramp. Keep the safe chord there.
        let adjust = if slope.abs() <= 0.22 {
            slope - sign * grade
        } else {
            0.
        };
        result[[i, 0]] += u * adjust * damp;
        result[[i, 1]] = 0.5 * (z[[j, 2]] - z[[j, 3]]).clamp(-0.24 * half, 0.24 * half) * damp;
    }
    result[[s.len() - 1, 0]] = z[[1, 0]];
    Ok(result.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FrPathIndex>()?;
    m.add_function(wrap_pyfunction!(frpath_hits, m)?)?;
    m.add_function(wrap_pyfunction!(frpath_deck, m)?)
}
