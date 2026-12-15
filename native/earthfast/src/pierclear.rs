//! Bridge supports against swept carriageways. Work in each solid's local frame,
//! with a conservative rectangle enclosing the full taper. An end-on approach,
//! a line passing through the wall and a skew road grazing any corner all count.
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;

type Solid = (f64, f64, f64, f64, f64, f64, f64, f64);

fn touches([ax, ay, az, bx, by, bz, radius]: [f64; 7], solid: Solid, clearance: f64) -> bool {
    let (x, y, ux, uy, ht, hn, bottom, top) = solid;
    let reach = ht + hn + radius;
    if x < ax.min(bx) - reach || x > ax.max(bx) + reach ||
       y < ay.min(by) - reach || y > ay.max(by) + reach {
        return false;
    }
    // Clip to the interval where a vehicle can reach the pier vertically.
    // Unknown elevations at siting time protect the full corridor.
    let (mut a, mut b) = (0.0_f64, 1.0_f64);
    if az.is_finite() && bz.is_finite() {
        if az.max(bz) + clearance < bottom || az.min(bz) > top + 0.5 {
            return false;
        }
        if bz != az {
            let low = (bottom - clearance - az) / (bz - az);
            let high = (top + 0.5 - az) / (bz - az);
            a = a.max(low.min(high));
            b = b.min(low.max(high));
        }
    }
    let dx = (bx - ax) * ux + (by - ay) * uy;
    let dy = (by - ay) * ux - (bx - ax) * uy;
    let ox = (ax - x) * ux + (ay - y) * uy;
    let oy = (ay - y) * ux - (ax - x) * uy;
    let d2 = dx * dx + dy * dy;
    let sq = |x: f64| x * x;

    // Exact segment/rectangle distance. A minimum is at an endpoint,
    // a corner projection or where the segment enters the box.
    let near = |t: f64| {
        sq(((ox + t * dx).abs() - ht).max(0.0)) + sq(((oy + t * dy).abs() - hn).max(0.0)) <= sq(radius)
    };
    if near(a) || near(b) {
        return true;
    }
    if d2 < 1e-18 || a >= b {
        return false;
    }
    for x in [-ht, ht] {
        if dx != 0.0 && near(((x - ox) / dx).clamp(a, b)) {
            return true;
        }
        for y in [-hn, hn] {
            if near((((x - ox) * dx + (y - oy) * dy) / d2).clamp(a, b)) {
                return true;
            }
        }
    }
    dy != 0.0 && [-hn, hn].iter().any(|y| near(((*y - oy) / dy).clamp(a, b)))
}

#[pyfunction]
pub fn pier_prisms_clear(lines: PyReadonlyArray2<'_, f64>, solids: Vec<Solid>, clearance: f64) -> PyResult<bool> {
    let segments = lines.as_array();
    if segments.ncols() != 7 {
        return Err(pyo3::exceptions::PyValueError::new_err("expected xyz, xyz, protected half-width"));
    }
    for s in segments.rows() {
        let row = [s[0], s[1], s[2], s[3], s[4], s[5], s[6]];
        if solids.iter().any(|&box_| touches(row, box_, clearance)) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skew_and_stack() {
        let wall = (0., 0., 1., 0., 1., 5., 0., 7.);
        assert!(touches([-90., -90., 0., 90., 90., 0., 0.1], wall, 5.));
        assert!(!touches([-90., -90., 9., 90., 90., 9., 0.1], wall, 5.));
        assert!(!touches([-90., -90., -10., 90., 90., -10., 0.1], wall, 5.));
        assert!(touches([1.5, 5.5, 0., 8., 6., 0., 0.8], wall, 5.));
        assert!(!touches([1.5, 5.5, 0., 8., 6., 0., 0.6], wall, 5.));
    }
}
