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

// Each prism is a horizontal segment, half-width and low/high elevation.
// A face is the degenerate (zero thickness) case. This conservative test
// clips the complete pyramid from an eye to the rectangle, not just rays
// to the centre or four corners. A narrow post can hide a single letter.
type Prism = [f64; 7];

fn blocked(eye: &[f64; 5], face: &Prism, block: &Prism) -> bool {
    let dx = face[2] - face[0];
    let dy = face[3] - face[1];
    let len = dx.dhypot(dy);
    let (u, v) = (dx / len, dy / len);
    let x0 = (face[0] - eye[0]) * u + (face[1] - eye[1]) * v;
    let y = (face[0] - eye[0]) * -v + (face[1] - eye[1]) * u;
    if y <= 0.1 {
        return true;
    }
    let z0 = face[5] - eye[2];
    let z1 = face[6] - eye[2];
    let bx = (block[2] - block[0]) * 0.5;
    let by = (block[3] - block[1]) * 0.5;
    let scale = block[4] / bx.dhypot(by).max(1e-9);
    let mx = block[0] + bx - eye[0];
    let my = block[1] + by - eye[1];
    let mz = (block[6] + block[5]) * 0.5 - eye[2];
    let hz = (block[6] - block[5]) * 0.5;
    // Reject on a separating plane of either object. No early acceptance
    // based on an unblocked sample. The extra prism axes matter on skews.
    let outside = |a: f64, b: f64, c: f64| {
        let middle = mx * a + my * b + mz * c;
        let extent = (a * bx + b * by).abs() + scale * (a * by - b * bx).abs() + hz * c.abs();
        let first = a * (face[0] - eye[0]) + b * (face[1] - eye[1]);
        let last = first + a * dx + b * dy;
        middle - extent > (first.max(last) + (z0 * c).max(z1 * c)).max(0.)
            || middle + extent < (first.min(last) + (z0 * c).min(z1 * c)).min(0.)
    };
    !(outside(-v, u, 0.)
        || outside(0., 0., 1.)
        || outside(bx, by, 0.)
        || outside(-by, bx, 0.)
        || outside(y * u + x0 * v, y * v - x0 * u, 0.)
        || outside(y * u + (x0 + len) * v, y * v - (x0 + len) * u, 0.)
        || outside(v * z0, -u * z0, y)
        || outside(v * z1, -u * z1, y))
}

/// One result per lane eye. 0 clear, 1 off-axis, 2+ index of the first
/// possible blocker. The face endpoints run from the driver's left to right.
#[pyfunction]
pub fn guide_sight(
    eyes: Vec<[f64; 5]>,
    faces: Vec<Prism>,
    solids: Vec<Prism>,
) -> PyResult<Vec<usize>> {
    if faces.is_empty()
        || faces.iter().any(|f| (f[0]-f[2]).dhypot(f[1]-f[3]) < 0.01)
        || faces.iter().chain(&solids).any(|b| b[4] < 0. || b[6] < b[5] || !b.iter().all(|x| x.is_finite()))
        || eyes.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(PyValueError::new_err("invalid visibility geometry"));
    }
    Ok(eyes.iter().map(|eye| {
        for f in &faces {
            let x = (f[0]+f[2])*0.5-eye[0];
            let y = (f[1]+f[3])*0.5-eye[1];
            let range = x.dhypot(y);
            let (a, b) = (f[2]-f[0], f[3]-f[1]);
            if x*eye[3]+y*eye[4] < 0.82*range || y*a-x*b < 0.82*range*a.dhypot(b) {
                return 1;
            }
            if let Some(i) = solids.iter().position(|s| blocked(eye, f, s)) {
                return i+2;
            }
        }
        0
    }).collect())
}

/// A sustained bend is a run of same-handed heading changes measured
/// across two 27 m chords. Return peak index, usable first and last
/// samples and the number of individual markers. One run, one warning.
#[pyfunction]
pub fn curve_runs(angles: Vec<f64>, speed_kmh: f64) -> Vec<[usize; 4]> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < angles.len() {
        if angles[i].abs() < 0.32 || !angles[i].is_finite() {
            i += 1;
            continue;
        }
        let start = i;
        let mut apex = i;
        i += 1;
        while i < angles.len() && angles[i] * angles[start].signum() >= 0.32 {
            if angles[i].abs() > angles[apex].abs() {
                apex = i;
            }
            i += 1;
        }
        let turn = angles[apex].abs();
        if turn < 0.47 {
            continue;
        }
        let arc = ((i - start - 1) * 8) as f64;
        let radius = 27. / turn;
        let speed = (speed_kmh / 3.6).clamp(10., 30.);
        let spacing = (radius * 0.56).min(speed * 1.45).clamp(16., 29.);
        let count = if turn >= 0.65 || (turn >= 0.50 && arc >= 56.) {
            2.max((arc / spacing).round() as usize + 1)
        } else {
            0
        };
        runs.push([apex, start, i-1, count]);
    }
    runs
}
