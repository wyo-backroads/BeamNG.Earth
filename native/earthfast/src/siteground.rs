//! Reuse the placement grid for serviced cargo bays. Boundaries and small holes
//! must clear the entire bay, even if the grid's ordinary probes miss them.
use super::{grid_core, in_rings, rect_seg, rings_of, Polys, Rect, Segs, P2};
use crate::dm::Dm;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

fn inside_yard(r: &Rect, rings: &[Vec<P2>]) -> bool {
    in_rings(rings, r.c.0, r.c.1)
        && rings.iter().all(|ring| {
            ring.iter()
                .zip(ring.iter().cycle().skip(1))
                .all(|(&a, &b)| rect_seg(r, a, b) >= 1.5)
        })
}

/// An access road alongside a terminal fence is not an entrance. Require a
/// point on a vehicle route inside the site, on the same side of its perimeter.
fn access(c: P2, roads: &[[f64; 4]], rings: &[Vec<P2>]) -> bool {
    roads.iter().any(|&[ax, ay, bx, by]| {
        let (dx, dy) = (bx - ax, by - ay);
        let u = (((c.0 - ax) * dx + (c.1 - ay) * dy) / (dx * dx + dy * dy).max(0.01)).clamp(0., 1.);
        let p = (ax + u * dx, ay + u * dy);
        (p.0 - c.0).sq() + (p.1 - c.1).sq() <= 45. * 45.
            && in_rings(rings, p.0, p.1)
            && rings.iter().all(|ring| {
                ring.iter()
                    .zip(ring.iter().cycle().skip(1))
                    .all(|(&a, &b)| !super::segs_cross(c, p, a, b))
            })
    })
}

/// Broad-phase the larger length for every slot. This reserves end access
/// regardless of the model variation. True terminals use denser paired rows.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn freight_slots<'py>(
    py: Python<'py>,
    pts: PyReadonlyArray2<'py, f64>,
    off: PyReadonlyArray1<'py, i64>,
    traffic: PyReadonlyArray2<'py, f64>,
    entrances: PyReadonlyArray2<'py, f64>,
    avoid_pts: PyReadonlyArray2<'py, f64>,
    avoid_off: PyReadonlyArray1<'py, i64>,
    bounds: [f64; 4],
    terminal: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if pts.as_array().ncols() != 2
        || avoid_pts.as_array().ncols() != 2
        || traffic.as_array().ncols() != 5
        || entrances.as_array().ncols() != 5
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected xy points and five-column road segments",
        ));
    }
    let rings = rings_of(&pts.as_array(), &off.as_array());
    let segs = Segs::new(&traffic.as_array(), 32.);
    let avoid = rings_of(&avoid_pts.as_array(), &avoid_off.as_array());
    let polys = Polys::new(avoid, 32.);
    let paved: Vec<_> = entrances
        .as_array()
        .rows()
        .into_iter()
        .filter(|v| v[4] >= 1.5)
        .map(|v| [v[0], v[1], v[2], v[3]])
        .collect();
    let out = py.detach(|| {
        let mut out = Vec::new();
        if paved.is_empty() {
            return out;
        }
        let slots = grid_core(
            &rings,
            f64::NAN,
            [12.3, 2.55],
            [17.5, 4.1],
            [2, if terminal { 3 } else { 2 }],
            [6., 8.],
            2.,
            &segs,
            &polys,
            4.,
            bounds,
        );
        for s in slots.chunks_exact(5) {
            // Test exactly the position and angle serialized in the forest.
            let c = ((s[0] * 100.).round() / 100., (s[1] * 100.).round() / 100.);
            let yaw = (s[2] * 10.).round() / 10.;
            let u = (yaw.to_radians().dcos(), yaw.to_radians().dsin());
            let r = Rect {
                c,
                u,
                ha: 6.10,
                hb: 1.22,
            };
            if inside_yard(&r, &rings) && access(c, &paved, &rings) {
                out.extend_from_slice(&[c.0, c.1, yaw, s[3], s[4]]);
            }
        }
        out
    });
    Ok(
        numpy::ndarray::Array2::from_shape_vec((out.len() / 5, 5), out)
            .unwrap()
            .into_pyarray(py),
    )
}

/// Probe every corner, then the whole perimeter and interior on a bounded
/// lattice. An empty result means the proposed support could not be checked.
#[pyfunction]
pub fn ground_probes<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    step: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r = points.as_array();
    if r.ncols() != 2 || !(0.5..=4.).contains(&step) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected xy polygon and finite sampling pitch",
        ));
    }
    let ring: Vec<P2> = r.rows().into_iter().map(|v| (v[0], v[1])).collect();
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for &(x, y) in &ring {
        lo = [x.min(lo[0]), y.min(lo[1])];
        hi = [x.max(hi[0]), y.max(hi[1])];
    }
    let mut out = Vec::new();
    if (3..=512).contains(&ring.len())
        && r.iter().all(|x| x.is_finite())
        && hi[0] - lo[0] <= 128.
        && hi[1] - lo[1] <= 128.
    {
        for (&(x, y), &(a, b)) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            let n = ((a - x).dhypot(b - y) / step).ceil() as usize;
            for i in 0..n {
                let t = i as f64 / n as f64;
                out.extend_from_slice(&[x + t * (a - x), y + t * (b - y)]);
            }
        }
        let nx = ((hi[0] - lo[0]) / step).ceil() as usize;
        let ny = ((hi[1] - lo[1]) / step).ceil() as usize;
        for i in 0..nx {
            let x = lo[0] + (hi[0] - lo[0]) * (i as f64 + 0.5) / nx as f64;
            for j in 0..ny {
                let y = lo[1] + (hi[1] - lo[1]) * (j as f64 + 0.5) / ny as f64;
                if in_rings(std::slice::from_ref(&ring), x, y) {
                    out.extend_from_slice(&[x, y]);
                }
            }
        }
    }
    Ok(
        numpy::ndarray::Array2::from_shape_vec((out.len() / 2, 2), out)
            .unwrap()
            .into_pyarray(py),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_hole_and_outside_road() {
        let mut yard = vec![vec![(-30., -30.), (30., -30.), (30., 30.), (-30., 30.)]];
        let r = Rect {
            c: (0., 0.),
            u: (1., 0.),
            ha: 6.10,
            hb: 1.22,
        };
        assert!(inside_yard(&r, &yard));
        assert!(access(r.c, &[[12., 0., 12., 16.]], &yard));
        assert!(!access(r.c, &[[31., 0., 31., 16.]], &yard));
        yard.push(vec![(1., 0.), (1., 0.1), (1.1, 0.1), (1.1, 0.)]);
        assert!(!inside_yard(&r, &yard));
    }
}
