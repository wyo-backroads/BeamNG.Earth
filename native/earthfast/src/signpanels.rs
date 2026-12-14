//! Stationing and panel bounds for roadside signs in any driving direction.
//! All lengths are metres. Distances use the directed plan arc, including
//! curves but excluding the lateral offset of the support.
use crate::dm::Dm;
use numpy::PyReadonlyArray2;
use pyo3::{exceptions::PyValueError, prelude::*};

/// The top register comes first. Return the envelope and the individual
/// centres relative to the nominal bottom of the lowest register.
#[pyfunction]
pub fn sign_stack(panels: Vec<(f64, f64)>, gap: f64) -> PyResult<(f64, f64, Vec<f64>)> {
    if panels.is_empty() || panels.len() > 12 || !(0.0..=1.0).contains(&gap) {
        return Err(PyValueError::new_err("invalid panel count or gap"));
    }
    let mut top = 0.0;
    let mut width = 0.0_f64;
    let mut centres = vec![0.0; panels.len()];
    for (i, &(w, h)) in panels.iter().enumerate().rev() {
        if !(0.01..=30.0).contains(&w) || !(0.01..=20.0).contains(&h) {
            return Err(PyValueError::new_err("invalid panel dimensions"));
        }
        width = width.max(w);
        centres[i] = top + h * 0.5;
        top += h;
        if i > 0 {
            top += gap;
        }
    }
    Ok((width, top, centres))
}

// Try the requested station first, then the nearest alternatives. Decline
// sharp changes of direction and shifts which would pass the signed event.
fn stations(length: f64, station: f64, travel: f64, distance: f64, extent: bool) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    if !(0.0..=length).contains(&station)
        || !travel.is_finite()
        || !distance.is_finite()
        || travel < 0.0
        || distance < 0.0
    {
        return out;
    }
    let reach = travel.min(32.0);
    for delta in [0., -4., 4., -9., 9., -16., 16., -reach, reach] {
        let s = station + delta;
        if delta.abs() > reach
            || s < 0.0
            || s > length
            || out.iter().any(|r: &[f64; 2]| (r[0] - s).abs() < 0.01)
        {
            continue;
        }
        let value = if extent || distance == 0.0 {
            distance
        } else {
            distance - delta
        };
        if distance > 0.0 && value < 1.0 {
            continue;
        }
        out.push([s, value]);
    }
    out
}

/// Output rows contain station, adjusted plaque metres, road point, travel
/// tangent, then two sight probes upstream. A 2D path uses NaN for height.
#[pyfunction]
pub fn sign_stations(
    line: PyReadonlyArray2<'_, f64>,
    station: f64,
    shift: f64,
    distance: f64,
    extent: bool,
    sight: f64,
) -> PyResult<Vec<[f64; 11]>> {
    let p = line.as_array();
    if !(2..=3).contains(&p.ncols())
        || p.nrows() < 2
        || !p.iter().all(|v| v.is_finite())
        || !(1.0..=250.0).contains(&sight)
    {
        return Err(PyValueError::new_err("invalid sign path"));
    }
    let mut arc = vec![0.0];
    for i in 1..p.nrows() {
        let len = (p[[i, 0]] - p[[i - 1, 0]]).dhypot(p[[i, 1]] - p[[i - 1, 1]]);
        arc.push(arc[i - 1] + len);
    }
    let length = arc[arc.len() - 1];
    if length < 0.5 {
        return Ok(Vec::new());
    }
    let at = |s: f64| {
        let s = s.clamp(0.0, length);
        let end = arc.partition_point(|&v| v <= s.min(length - 1e-7));
        let i = end - 1;
        let span = (arc[end] - arc[i]).max(1e-9);
        let axis = |k| (p[[end, k]] - p[[i, k]]) / span;
        let point = |k| p[[i, k]] + (s - arc[i]) * axis(k);
        [
            point(0),
            point(1),
            if p.ncols() == 3 { point(2) } else { f64::NAN },
            axis(0),
            axis(1),
        ]
    };
    let mut rows = Vec::new();
    let bearing = at(station.clamp(0., length));
    for [s, value] in stations(length, station, shift, distance, extent) {
        let [x, y, z, u, v] = at(s);
        if u * bearing[3] + v * bearing[4] < 0.90 {
            continue;
        }
        let eye = at(s - sight * 0.5);
        let far = at(s - sight);
        if (x - eye[0]) * u + (y - eye[1]) * v < -0.01 {
            continue;
        }
        rows.push([s, value, x, y, z, u, v, eye[0], eye[1], far[0], far[1]]);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stacks_use_heights() {
        let (w, top, z) = sign_stack(vec![(2., 1.), (1.8, 0.3)], 0.06).unwrap();
        assert_eq!(w, 2.);
        assert!((top - 1.36).abs() < 1e-8);
        assert!((z[0] - 0.86).abs() < 1e-8);
        assert!((z[1] - 0.15).abs() < 1e-8);
    }
    #[test]
    fn moving_a_post_changes_only_distance_to_start() {
        let a = stations(500., 120., 9., 200., false);
        let b = stations(500., 120., 9., 200., true);
        assert_eq!(a.len(), 5);
        assert_eq!(a[1], [116., 204.]);
        assert_eq!(b[1], [116., 200.]);
        assert_eq!(stations(40., 0., 0., 0., false).len(), 1);
        assert!(stations(10., 4., 9., 4., false).iter().all(|r| r[0] < 8.));
    }
}
