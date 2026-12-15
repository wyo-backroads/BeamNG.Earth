//! Resolve supported steel rail continuity in a halo, before owner clipping.
//! The terrain solve supplies one rigid, cleared, 3 m span per row. Nothing
//! here extends a span, changes a post's lateral position or fills an opening.
use crate::dm::Dm;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Station {
    x: f64,
    y: f64,
    z: f64,
    dx: f64,
    dy: f64,
    grade: f64,
}

impl Station {
    fn cell(self) -> (i32, i32) {
        ((self.x / 6.).floor() as i32, (self.y / 6.).floor() as i32)
    }
}

/// Input columns x,y,z,unit east/north, local grade, may taper.
/// Result: adjusted z, east, north, grade, part (0 full, 1 start, 2 end).
/// Neighbourhood costs are bounded by the local grid. Oppositely facing
/// back-to-back rails and crossing decks cannot inherit each other's grade.
#[pyfunction]
pub fn fr_rail_profile<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = points.as_array();
    if a.ncols() != 7 {
        return Err(pyo3::exceptions::PyValueError::new_err("expected seven rail columns"));
    }
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    let mut rows = Vec::with_capacity(a.nrows());
    for (i, r) in a.rows().into_iter().enumerate() {
        if !r.iter().all(|v| v.is_finite()) || (r[3].dhypot(r[4]) - 1.).abs() > 0.001 {
            return Err(pyo3::exceptions::PyValueError::new_err("invalid rail profile"));
        }
        let p = Station { x: r[0], y: r[1], z: r[2], dx: r[3], dy: r[4], grade: r[5] };
        grid.entry(p.cell()).or_default().push(i);
        rows.push(p);
    }
    let mut out = numpy::ndarray::Array2::<f64>::zeros((rows.len(), 5));
    for (i, &p) in rows.iter().enumerate() {
        let (cx, cy) = p.cell();
        let mut joins = [None; 2];
        let mut score = [f64::INFINITY; 2];
        let mut nearby = [false; 2];
        for x in cx-1..=cx+1 {
            for y in cy-1..=cy+1 {
                let Some(indices) = grid.get(&(x, y)) else { continue };
                for &j in indices {
                    let q = rows[j];
                    let (ex, ey) = (q.x-p.x, q.y-p.y);
                    let s = ex*p.dx + ey*p.dy;
                    let side = usize::from(s > 0.);
                    if s.abs() < 1.25 || s.abs() > 5.85 {
                        continue;
                    }
                    let across = ey*p.dx - ex*p.dy;
                    let dz = q.z-p.z - 0.5*s*(p.grade + q.grade);
                    let dot = p.dx*q.dx + p.dy*q.dy;
                    if across.abs() > 0.60 || dz.abs() > 0.42 || dot < 0.96 {
                        continue;
                    }
                    nearby[side] = true;
                    // Reconcile the actual post chord, never two parallel
                    // shoulders from a different branch beside this one.
                    let drift = (ex*(p.dy+q.dy)-ey*(p.dx+q.dx)).abs()*0.5;
                    if drift > 0.34 || s.abs() > 3.14 || s.abs() < 1.7 || dz.abs() > 0.30 {
                        continue;
                    }
                    let cost = (s.abs()-2.8).abs() + drift + dz.abs();
                    if cost < score[side] {
                        score[side] = cost;
                        joins[side] = Some((q, s, across));
                    }
                }
            }
        }
        let mut grade = p.grade;
        let mut z = p.z;
        let mut angle = 0.;
        let mut part = 0.;
        match joins {
            [Some((l, ls, la)), Some((r, rs, ra))] => {
                let span = rs - ls;
                let line = (r.z-l.z)/span;
                // A bounded local regression. Even an abrupt cross-slope
                // cannot lift the post by more than 45 mm. The embedded
                // foot extends well beyond this residual.
                z += (0.5*(l.z-ls*line-p.z)).clamp(-0.045, 0.045);
                grade += (line-grade).clamp(-0.045, 0.045);
                angle = (ra-la)/span;
            }
            [Some((q,s,d)), None] | [None, Some((q,s,d))] => {
                grade += ((q.z-p.z)/s-grade).clamp(-0.04, 0.04);
                angle = d/s;
                let open = usize::from(s < 0.);
                if a[[i,6]] > 0.5 && !nearby[open] && s.abs() <= 3.0
                    && (q.z-p.z-s*grade).abs() < 0.11 && d.abs() < 0.14 {
                    part = (open+1) as f64;
                }
            }
            [None,None] => {} // no free-standing end wedges
        }
        // A maximum 5 cm tip correction stays inside the clearance
        // envelope of the checked footprint, including at fitted sites.
        let turn = angle.clamp(-0.033, 0.033);
        let scale = (1.+turn*turn).sqrt();
        out[[i,0]] = z;
        out[[i,1]] = (p.dx-turn*p.dy)/scale;
        out[[i,2]] = (p.dy+turn*p.dx)/scale;
        out[[i,3]] = grade;
        out[[i,4]] = part;
    }
    Ok(out.into_pyarray(py))
}
