//! Approach time and directed exit eligibility for a signed roundabout.
//! Inputs follow the order of circulation, independent of the map tile.
use pyo3::prelude::*;

/// IISR 5, article 83-4. Plan one face around six seconds before the
/// manoeuvre. Search the same uninterrupted approach in five metre steps.
/// The caller additionally checks sight lines, pavement and deck clearance.
#[pyfunction]
pub fn diagram_stations(kmh: f64, available: f64) -> Vec<f64> {
    if !kmh.is_finite() || kmh <= 0. || !available.is_finite() || available < 45. {
        return Vec::new();
    }
    let speed = kmh.clamp(25., 90.);
    let target = (speed / 3. + 0.5) as i32 * 5;
    let mut stations = Vec::new();
    let minimum = (speed * 3.5 / 3.6).max(45.);
    for delta in 0..=21 {
        for s in [target + 5 * delta, target - 5 * delta] {
            let metres = f64::from(s);
            if metres <= available.min(150.)
                && metres >= minimum
                && metres <= speed * 7.2 / 3.6
                && stations.last() != Some(&metres)
            {
                stations.push(metres);
            }
        }
        if stations.len() >= 7 {
            break;
        }
    }
    stations
}

type Node = (f64, f64, u64);

/// Suppress a destination if a via-way restriction matches its actual walk.
/// Never transfer a restriction from an unrelated incoming road.
#[pyfunction]
pub fn ring_exclusions(
    rim: Vec<Node>,
    legs: Vec<Node>,
    banned: Vec<Vec<u64>>,
) -> Vec<(usize, usize)> {
    if banned.is_empty() || rim.len() < 3 || legs.len() > 128 || rim.len() > 4096 {
        return Vec::new();
    }
    let index: Vec<_> = legs
        .iter()
        .map(|&(x, y, _)| {
            let mut best = (0, f64::INFINITY);
            for (j, &(u, v, _)) in rim.iter().enumerate() {
                let dist = (u - x) * (u - x) + (v - y) * (v - y);
                if dist < best.1 {
                    best = (j, dist);
                }
            }
            best.0
        })
        .collect();
    let mut excluded = Vec::new();
    for (i, &(_, _, from)) in legs.iter().enumerate() {
        for (j, &(_, _, to)) in legs.iter().enumerate() {
            if i == j {
                continue;
            }
            let mut ways = vec![from];
            let mut k = index[i];
            while k != index[j] {
                ways.push(rim[k].2);
                k = (k + 1) % rim.len();
            }
            ways.push(to);
            ways.dedup();
            if banned.iter().any(|r| {
                r.len() >= 2
                    && (ways.windows(r.len()).any(|seq| seq == r)
                        || (r.len() == 2 && r[0] == from && r[1] == to))
            }) {
                excluded.push((i, j));
            }
        }
    }
    excluded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_and_stations() {
        assert_eq!(diagram_stations(50., 120.)[0], 85.);
        assert_eq!(diagram_stations(80., 200.)[0], 135.);
        assert_eq!(diagram_stations(60., 88.)[0], 85.);
        assert!(diagram_stations(80., 65.).is_empty());
    }

    #[test]
    fn restrictions_follow_the_arc() {
        let rim = vec![(1., 0., 7), (0., 1., 8), (-1., 0., 9)];
        let legs = vec![(1., 0., 10), (-1., 0., 11), (0., 1., 12)];
        assert_eq!(
            ring_exclusions(rim, legs, vec![vec![10, 7, 8, 11]]),
            vec![(0, 1)]
        );
    }
}
