//! Directional evidence on consecutive OSM way ranges of an undivided road.
//! This does not change the width, road facts or AI lane count. Positive
//! direction means two lanes along the input line, independent of traffic hand.
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;

type Tags = BTreeMap<String, String>;
// length, applicable total (zero if unknown), source tags
type Interval = (f64, u8, Tags);
// status, direction, taper reach at each end, distance from the travel
// start of this interval to the start of a verified narrowing (if any)
type Allocation = (String, i8, f64, f64, Option<f64>);

fn classify(total: u8, tags: &Tags) -> (&'static str, i8) {
    let tag = |k: &str| tags.get(k).map_or("", |s| s.as_str());
    let count = |k: &str| tag(k).parse::<u8>().ok();
    if matches!(tag("lane_markings"), "no" | "none" | "false" | "0") {
        return ("unmarked", 0);
    }
    if !matches!(tag("oneway"), "" | "0" | "no" | "false")
        || matches!(tag("lanes:reversible"), "1" | "2" | "3")
        || tag("reversible") == "yes"
    {
        return ("excluded", 0);
    }
    if !matches!(tag("lanes:both_ways"), "" | "0") || !tag("turn:lanes:both_ways").is_empty() {
        return ("shared", 0);
    }
    let mut f = count("lanes:forward");
    let mut b = count("lanes:backward");
    if (!tag("lanes:forward").is_empty() && f.is_none())
        || (!tag("lanes:backward").is_empty() && b.is_none())
    {
        return ("conflict", 0);
    }
    // Direction-specific lists describe lanes in travel order. Unlike
    // placement, their lengths supply independent directional counts.
    for (suffix, n) in [("forward", &mut f), ("backward", &mut b)] {
        for prefix in ["turn:lanes:", "change:lanes:"] {
            let list = tag(&format!("{prefix}{suffix}"));
            if list.is_empty() {
                continue;
            }
            let entries = list.split('|').count();
            if entries > 12 || n.is_some_and(|v| usize::from(v) != entries) {
                return ("conflict", 0);
            }
            *n = Some(entries as u8);
        }
    }
    let turns = |v: &str| {
        v.split(['|', ';']).any(|s| {
            !matches!(
                s.trim(),
                "" | "none" | "through" | "merge_to_right" | "merge_to_left"
            )
        })
    };
    if ["turn:lanes", "turn:lanes:forward", "turn:lanes:backward"]
        .iter()
        .any(|k| turns(tag(k)))
        || tags
            .keys()
            .any(|k| k.starts_with("psv:lanes") || k.starts_with("bus:lanes"))
    {
        return ("turn", 0);
    }
    if let (Some(a), Some(b)) = (f, b) {
        if a == 0 || b == 0 || u16::from(a) + u16::from(b) != u16::from(total) {
            return ("conflict", 0);
        }
    }
    if total == 2 {
        return if f.unwrap_or(1) == 1 && b.unwrap_or(1) == 1 {
            ("two", 0)
        } else {
            ("conflict", 0)
        };
    }
    if total != 3 {
        return ("other", 0);
    }
    let dir = match (f, b) {
        (Some(2), Some(1) | None) | (None, Some(1)) => 1,
        (Some(1), Some(2) | None) | (None, Some(2)) => -1,
        (None, None) => 0,
        _ => return ("conflict", 0),
    };
    // An explicit exception is local. A prohibition without an affirmative
    // exception agrees with a continuous separator on an allocated section.
    if !matches!(tag("divider"), "" | "solid_line")
        || ["overtaking", "overtaking:forward", "overtaking:backward"]
            .iter()
            .any(|k| !matches!(tag(k), "" | "no"))
    {
        return ("mapped", dir);
    }
    if dir == 0 {
        ("unresolved", 0)
    } else {
        ("direct", dir)
    }
}

fn solve(rows: &[Interval]) -> Vec<Allocation> {
    let mut result: Vec<_> = rows
        .iter()
        .map(|(_, total, tags)| classify(*total, tags))
        .collect();
    // Interpolate only a short, continuously three-lane gap bracketed by
    // agreeing allocations. No extrapolation over a fork or a turn pocket.
    let mut k = 0;
    while k < rows.len() {
        if result[k].0 != "unresolved" {
            k += 1;
            continue;
        }
        let start = k;
        let mut length = 0.;
        while k < rows.len() && result[k].0 == "unresolved" {
            length += rows[k].0;
            k += 1;
        }
        if start > 0
            && k < rows.len()
            && length <= 180.
            && result[start - 1].0 == "direct"
            && result[k] == result[start - 1]
        {
            let dir = result[k].1;
            result[start..k].fill(("inferred", dir));
        }
    }
    let mut out: Vec<_> = result
        .iter()
        .map(|&(reason, dir)| (reason.to_owned(), dir, 0., 0., None))
        .collect();
    let active = |i: usize| matches!(result[i].0, "direct" | "inferred");
    let mut i = 0;
    while i < rows.len() {
        if !active(i) {
            i += 1;
            continue;
        }
        let start = i;
        let dir = result[start].1;
        while i < rows.len() && active(i) && result[i].1 == dir {
            i += 1;
        }
        let changes = |j: usize| result[j].0 == "two" || (active(j) && result[j].1 == -dir);
        let near = start > 0 && changes(start - 1);
        let far = i < rows.len() && changes(i);
        if near {
            out[start].2 = (rows[start].0 * 0.35).min(45.);
        }
        if far {
            out[i - 1].3 = (rows[i - 1].0 * 0.35).min(45.);
        }
        if (dir > 0 && far) || (dir < 0 && near) {
            // A warning can begin on the preceding source way. Carry the
            // distance in the driver's order without resetting at every ID.
            let mut d = if dir > 0 {
                -out[i - 1].3
            } else {
                -out[start].2
            };
            for j in 0..i - start {
                let idx = if dir > 0 { i - 1 - j } else { start + j };
                d += rows[idx].0;
                out[idx].4 = Some(d);
            }
        }
    }
    out
}

#[pyfunction]
pub fn allocated_lanes(rows: Vec<Interval>) -> PyResult<Vec<Allocation>> {
    if !rows
        .iter()
        .all(|(d, n, _)| d.is_finite() && *d >= 0. && *d <= 1.0e6 && *n <= 12)
    {
        return Err(PyValueError::new_err(
            "invalid lane section length or lane count",
        ));
    }
    Ok(solve(&rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(n: u8, len: f64, dir: &str) -> Interval {
        let mut t = Tags::new();
        if !dir.is_empty() {
            t.insert("lanes:forward".into(), dir.into());
        }
        (len, n, t)
    }

    #[test]
    fn agreeing_flanks_only() {
        let parts = [row(3, 80., "1"), row(3, 70., ""), row(3, 60., "1")];
        assert_eq!(solve(&parts)[1].1, -1);
        let mut mixed = parts;
        mixed[2] = row(3, 60., "2");
        assert_eq!(solve(&mixed)[1].0, "unresolved");
        mixed[1]
            .2
            .insert("turn:lanes:both_ways".into(), "left".into());
        assert_eq!(solve(&mixed)[1].0, "shared");
    }

    #[test]
    fn alternate_without_resetting_at_plain_splits() {
        let p = solve(&[
            row(2, 100., ""),
            row(3, 150., "1"),
            row(3, 90., "1"),
            row(3, 70., "2"),
            row(3, 200., "2"),
            row(2, 90., ""),
        ]);
        assert_eq!(p[1].2, 45.);
        assert_eq!(p[2].4, Some(195.));
        assert_eq!(p[3].4, Some(225.));
        assert_eq!(p[4].3, 45.);
        assert!(p[2].3 > 0. && p[3].2 > 0.);
    }
}
