//! Saturated French vegetation tiles. Stable order independent of the requested
//! budget, with priority for surveyed positions and retained field structures.
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;

fn select(rank: &[f32], class: &[u8], x: &[f64], y: &[f64], limit: usize) -> Vec<i64> {
    let mut order = (0..rank.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| rank[a].total_cmp(&rank[b]));
    // Protect the first two representatives of each stratum per 12 m square.
    // Subsequent instances pay progressively smaller preference, preserving
    // natural density contrasts and avoiding starvation of isolated margins.
    let mut cells = BTreeMap::new();
    let mut score = vec![0f32; rank.len()];
    for &i in &order {
        let key = (
            (x[i] / 12.).floor() as i64,
            (y[i] / 12.).floor() as i64,
            class[i],
        );
        let n = cells.entry(key).or_insert(0usize);
        let bias = match class[i] {
            0 => -3.,  // measured mapped stem
            1 => -1.2, // row crops, herds and field structures
            _ if *n < 2 => -1.,
            _ => -0.08 / (*n as f32),
        };
        score[i] = rank[i] + bias;
        *n += 1;
    }
    order.sort_by(|&a, &b| score[a].total_cmp(&score[b]));
    order.truncate(limit);
    order.sort_unstable();
    order.into_iter().map(|i| i as i64).collect()
}

#[pyfunction]
pub fn cover_select<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, f32>,
    classes: PyReadonlyArray1<'py, u8>,
    east: PyReadonlyArray1<'py, f64>,
    north: PyReadonlyArray1<'py, f64>,
    limit: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (r, c, x, y) = (
        ranks.as_slice()?,
        classes.as_slice()?,
        east.as_slice()?,
        north.as_slice()?,
    );
    if [x.len(), y.len(), c.len()].iter().any(|&n| n != r.len()) {
        return Err(PyValueError::new_err("cover selection lengths"));
    }
    Ok(select(r, c, x, y, limit).into_pyarray(py))
}

// Final terrain at the stem and four cardinal contacts at 0.65 m. A discontinuity
// or depression is unsafe even if the average gradient across it is small.
fn supported(z: &[f64]) -> bool {
    if z.len() != 5 || !z.iter().all(|a| a.is_finite()) {
        return false;
    }
    let dx = z[1] - z[2];
    let dy = z[3] - z[4];
    dx * dx + dy * dy <= (1.30_f64 * 0.72) * (1.30 * 0.72)
        && (z[1] + z[2] - 2. * z[0]).abs() < 0.22
        && (z[3] + z[4] - 2. * z[0]).abs() < 0.22
        && z[1..].iter().any(|&a| a <= z[0] + 0.02)
}

#[pyfunction]
pub fn cover_roots<'py>(
    py: Python<'py>,
    levels: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let a = levels.as_array();
    if a.ncols() != 5 {
        return Err(PyValueError::new_err("five plant contact levels required"));
    }
    let mask = a
        .rows()
        .into_iter()
        .map(|r| supported(&[r[0], r[1], r[2], r[3], r[4]]) as u8)
        .collect::<Vec<_>>();
    Ok(mask.into_pyarray(py))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_and_balanced() {
        let c = [3, 3, 3, 3, 3, 0, 1, 4];
        let r = [0.01, 0.02, 0.03, 0.04, 0.75, 0.91, 0.52, 0.62];
        let x = [0., 1., 2., 3., 13., 14., 15., 1.];
        let a = select(&r, &c, &x, &x, 6);
        assert_eq!(a, vec![0, 1, 4, 5, 6, 7]);
        assert!(select(&r, &c, &x, &x, 4).iter().all(|i| a.contains(i)));
    }
    #[test]
    fn support() {
        assert!(supported(&[2., 2.2, 1.8, 2., 2.]));
        assert!(!supported(&[2., 2.1, 2.1, 2.1, 2.1]));
        assert!(!supported(&[2., 2.9, 1.1, 2., 2.]));
        assert!(!supported(&[2., 2., 2., 2., f64::NAN]));
        assert!(!supported(&[2., 2., 2., 2.7, 2.]));
    }
}
