use rayon::prelude::*;
use wireframes_core::tolerance::{canonical, check_finite};
use wireframes_core::{Column, Error, Mesh, Polylines, Result};

use crate::geom::{add, centroid, cross, dot, face_normal, norm, normalize, scale, sub};
use crate::polygon::triangulate_region;

#[derive(Clone, Debug)]
pub struct LoftOptions {
    pub cap_ends: bool,
}

impl Default for LoftOptions {
    fn default() -> LoftOptions {
        LoftOptions { cap_ends: true }
    }
}

/// Positive power-of-two factor scaling a max coordinate magnitude `m` to O(1).
fn pow2_scale_max(m: f64) -> f64 {
    if m > 0.0 && m.is_finite() {
        2.0f64.powi((-(m.log2().floor() as i32)).clamp(-1022, 1022))
    } else {
        1.0
    }
}

fn pow2_scale(pts: &[[f64; 3]]) -> f64 {
    let m = pts
        .iter()
        .flatten()
        .fold(0.0f64, |acc, &x| acc.max(x.abs()));
    pow2_scale_max(m)
}

fn pow2_scale_pair(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let m = a
        .iter()
        .chain(b)
        .flatten()
        .fold(0.0f64, |acc, &x| acc.max(x.abs()));
    pow2_scale_max(m)
}

fn safe_normalize(a: [f64; 3]) -> [f64; 3] {
    let s = pow2_scale(&[a]);
    normalize(scale(a, s))
}

fn scaled_newell(ring: &[[f64; 3]]) -> [f64; 3] {
    let o = ring[0];
    let m = ring.iter().fold(0.0f64, |acc, &p| {
        let d = sub(p, o);
        acc.max(d[0].abs()).max(d[1].abs()).max(d[2].abs())
    });
    let s = pow2_scale_max(m);
    let len = ring.len();
    let mut n = [0.0; 3];
    for i in 0..len {
        let a = scale(sub(ring[i], o), s);
        let b = scale(sub(ring[(i + 1) % len], o), s);
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    n
}

fn scaled_newell_with(ring: &[[f64; 3]], s: f64) -> [f64; 3] {
    let o = scale(ring[0], s);
    let len = ring.len();
    let mut n = [0.0; 3];
    for i in 0..len {
        let a = sub(scale(ring[i], s), o);
        let b = sub(scale(ring[(i + 1) % len], s), o);
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    n
}

fn tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    norm(face_normal([a, b, c])) / 2.0
}

/// Area centroid of a planar ring, or its vertex average when the ring has no area.
fn ring_centre(ring: &[[f64; 3]]) -> [f64; 3] {
    let c = centroid(ring);
    let m = ring.iter().fold(0.0f64, |acc, &p| {
        let d = sub(p, c);
        acc.max(d[0].abs()).max(d[1].abs()).max(d[2].abs())
    });
    let s = pow2_scale_max(m);
    let len = ring.len();
    let ds0 = scale(sub(ring[0], c), s);
    let mut n = [0.0; 3];
    for i in 0..len {
        let a = sub(scale(sub(ring[i], c), s), ds0);
        let b = sub(scale(sub(ring[(i + 1) % len], c), s), ds0);
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let (mut sum, mut w) = ([0.0; 3], 0.0);
    for i in 0..len {
        let p = scale(sub(ring[i], c), s);
        let q = scale(sub(ring[(i + 1) % len], c), s);
        let a = dot(cross(p, q), n);
        sum = add(sum, scale(add(p, q), a / 3.0));
        w += a;
    }
    if w > 0.0 && w.is_finite() {
        add(c, scale(scale(sum, 1.0 / w), 1.0 / s))
    } else {
        c
    }
}

/// Places a ring in the frame of a band: centred on its own centre, with the
/// component along the band axis removed, so the band length does not enter the
/// linking cost.
fn overlay(ring: &[[f64; 3]], centre: [f64; 3], axis: [f64; 3]) -> Vec<[f64; 3]> {
    ring.iter()
        .map(|&p| {
            let d = sub(p, centre);
            sub(d, scale(axis, dot(d, axis)))
        })
        .collect()
}

#[inline]
fn cmp_canonical_pt(a: &[f64; 3], b: &[f64; 3]) -> std::cmp::Ordering {
    canonical(a[0])
        .total_cmp(&canonical(b[0]))
        .then_with(|| canonical(a[1]).total_cmp(&canonical(b[1])))
        .then_with(|| canonical(a[2]).total_cmp(&canonical(b[2])))
}

/// Start of the lexicographically smallest rotation of a ring in O(N) time and
/// O(1) space (two-pointer minimal rotation), so the result does not depend on
/// where the ring was digitized from.
fn canonical_start(ring: &[[f64; 3]]) -> usize {
    let n = ring.len();
    if n <= 1 {
        return 0;
    }
    let (mut i, mut j, mut k) = (0usize, 1usize, 0usize);
    while i < n && j < n && k < n {
        match cmp_canonical_pt(&ring[(i + k) % n], &ring[(j + k) % n]) {
            std::cmp::Ordering::Equal => k += 1,
            std::cmp::Ordering::Greater => {
                i += k + 1;
                if i == j {
                    i += 1;
                }
                k = 0;
            }
            std::cmp::Ordering::Less => {
                j += k + 1;
                if i == j {
                    j += 1;
                }
                k = 0;
            }
        }
    }
    i.min(j)
}

/// Band between rings `a` and `b` (overlay coordinates), both starting at their
/// aligned vertex and running the same way, that minimizes the total overlay
/// triangle area. Returns local corner indices: `(false, i)` is `a[i % m]`,
/// `(true, j)` is `b[j % n]`. A ring of one vertex adds no triangles of its own.
fn link(a: &[[f64; 3]], b: &[[f64; 3]]) -> Vec<[(bool, usize); 3]> {
    let s = pow2_scale_pair(a, b);
    let a: Vec<[f64; 3]> = a.iter().map(|&p| scale(p, s)).collect();
    let b: Vec<[f64; 3]> = b.iter().map(|&p| scale(p, s)).collect();
    let (m, n) = (a.len(), b.len());
    let pa = |i: usize| a[i % m];
    let pb = |j: usize| b[j % n];
    let w = n + 1;
    let mut cost = vec![f64::INFINITY; (m + 1) * w];
    let mut from_a = vec![false; (m + 1) * w];
    cost[0] = 0.0;
    for i in 0..=m {
        for j in 0..=n {
            let here = cost[i * w + j];
            if i < m {
                let t = if m == 1 {
                    0.0
                } else {
                    tri_area(pa(i), pa(i + 1), pb(j))
                };
                let k = (i + 1) * w + j;
                if here + t < cost[k] {
                    cost[k] = here + t;
                    from_a[k] = true;
                }
            }
            if j < n {
                let t = if n == 1 {
                    0.0
                } else {
                    tri_area(pa(i), pb(j + 1), pb(j))
                };
                let k = i * w + j + 1;
                if here + t < cost[k] {
                    cost[k] = here + t;
                    from_a[k] = false;
                }
            }
        }
    }
    let (mut i, mut j) = (m, n);
    let mut out = vec![];
    while i > 0 || j > 0 {
        let step_a = if i == 0 {
            false
        } else if j == 0 {
            true
        } else {
            from_a[i * w + j]
        };
        if step_a {
            i -= 1;
            if m > 1 {
                out.push([(false, i % m), (false, (i + 1) % m), (true, j % n)]);
            }
        } else {
            j -= 1;
            if n > 1 {
                out.push([(false, i % m), (true, (j + 1) % n), (true, j % n)]);
            }
        }
    }
    out.reverse();
    out
}

pub fn loft(sections: &Polylines, opts: &LoftOptions) -> Result<Mesh> {
    check_finite(sections.vertices(), "sections")?;
    if sections.len() < 2 {
        return Err(Error::invalid(format!(
            "sections must hold at least 2 features, got {}",
            sections.len()
        )));
    }
    let k = sections.len();
    let mut rings: Vec<Vec<[f64; 3]>> = vec![];
    let mut closed = vec![];
    for f in 0..k {
        let parts = sections.feature_parts(f);
        if parts.len() != 1 {
            return Err(Error::Unsupported(format!(
                "loft links one ring per section; section {f} has {} parts",
                parts.len()
            )));
        }
        let pts = sections.part(parts.start);
        let is_closed = sections.closed()[parts.start];
        if !is_closed && f != 0 && f != k - 1 {
            return Err(Error::invalid(format!(
                "section {f} must be a closed ring; only the first and last sections may be an open line or a point"
            )));
        }
        if is_closed || pts.len() < 3 {
            rings.push(pts.to_vec());
        } else {
            let back = pts[1..pts.len() - 1].iter().rev();
            rings.push(pts.iter().chain(back).copied().collect());
        }
        closed.push(is_closed);
    }
    let mut centres: Vec<[f64; 3]> = (0..k)
        .map(|s| {
            if closed[s] {
                ring_centre(&rings[s])
            } else {
                centroid(sections.part(sections.feature_parts(s).start))
            }
        })
        .collect();
    for s in 0..k - 1 {
        if centres[s] == centres[s + 1] {
            return Err(Error::invalid(format!(
                "sections {s} and {} have the same centre",
                s + 1
            )));
        }
    }
    for s in 0..k {
        if !closed[s] {
            continue;
        }
        let dir = safe_normalize(if s + 1 < k {
            sub(centres[s + 1], centres[s])
        } else {
            sub(centres[s], centres[s - 1])
        });
        let along = dot(scaled_newell(&rings[s]), dir);
        if along == 0.0 {
            return Err(Error::invalid(format!(
                "section {s} lies parallel to the direction of the next section"
            )));
        }
        if along < 0.0 {
            rings[s].reverse();
        }
        let start = canonical_start(&rings[s]);
        rings[s].rotate_left(start);
        centres[s] = ring_centre(&rings[s]);
    }
    let mut verts = vec![];
    let mut ids: Vec<Vec<u32>> = vec![];
    for (s, r) in rings.iter().enumerate() {
        let base = verts.len() as u32;
        let n = if closed[s] {
            r.len()
        } else {
            sections.part(sections.feature_parts(s).start).len()
        };
        ids.push(
            (0..r.len())
                .map(|i| base + if i < n { i } else { 2 * (n - 1) - i } as u32)
                .collect(),
        );
        verts.extend(r[..n].iter().copied());
    }
    let build_band = |s: usize| -> Vec<[u32; 3]> {
        let axis = safe_normalize(sub(centres[s + 1], centres[s]));
        let mut a = overlay(&rings[s], centres[s], axis);
        let mut b = overlay(&rings[s + 1], centres[s + 1], axis);
        let sa = pow2_scale(&a);
        let sb = pow2_scale(&b);
        let area_a = norm(scaled_newell_with(&a, sa));
        let area_b = norm(scaled_newell_with(&b, sb));
        if area_a > 0.0 && area_b > 0.0 {
            let k = (area_a / area_b).sqrt();
            a.iter_mut().for_each(|p| *p = scale(*p, sa));
            b.iter_mut().for_each(|p| *p = scale(scale(*p, sb), k));
        } else {
            let sab = pow2_scale_pair(&a, &b);
            a.iter_mut().for_each(|p| *p = scale(*p, sab));
            b.iter_mut().for_each(|p| *p = scale(*p, sab));
        }
        let (mut best, mut bi, mut bj) = (f64::INFINITY, 0, 0);
        for (i, &p) in a.iter().enumerate() {
            for (j, &q) in b.iter().enumerate() {
                let d = sub(p, q);
                let d2 = dot(d, d);
                if d2 < best {
                    (best, bi, bj) = (d2, i, j);
                }
            }
        }
        let (m, n) = (a.len(), b.len());
        a.rotate_left(bi);
        b.rotate_left(bj);
        link(&a, &b)
            .into_iter()
            .map(|t| {
                t.map(|(on_b, i)| {
                    if on_b {
                        ids[s + 1][(i + bj) % n]
                    } else {
                        ids[s][(i + bi) % m]
                    }
                })
            })
            .collect()
    };
    let bands: Vec<Vec<[u32; 3]>> = if k > 2 {
        (0..k - 1).into_par_iter().map(build_band).collect()
    } else {
        (0..k - 1).map(build_band).collect()
    };
    let total_band_tris: usize = bands.iter().map(Vec::len).sum();
    let mut tris = Vec::with_capacity(total_band_tris);
    let mut section = Vec::with_capacity(total_band_tris);
    for (s, band) in bands.into_iter().enumerate() {
        section.extend(std::iter::repeat_n(s as i64, band.len()));
        tris.extend(band);
    }
    if opts.cap_ends {
        for (s, label) in [(0, -1i64), (k - 1, -2)] {
            if !closed[s] {
                continue;
            }
            let (cap_v, cap_t) = triangulate_region(std::slice::from_ref(&rings[s]))?;
            if cap_v.len() != rings[s].len() {
                return Err(Error::invalid(format!("section {s} ring crosses itself")));
            }
            for t in cap_t {
                let t = t.map(|i| ids[s][i as usize]);
                tris.push(if s == 0 { [t[0], t[2], t[1]] } else { t });
                section.push(label);
            }
        }
    }
    let mesh = Mesh::new(verts, tris)?.with_face_column("section", Column::i64(section))?;
    if opts.cap_ends {
        let report = mesh.validate(0.0)?;
        if !report.summary.is_solid() {
            return Err(Error::invalid(format!(
                "linked sections do not form a solid: {:?}",
                report.summary.to_pairs()
            )));
        }
    }
    Ok(mesh.with_meta(&sections.crs, &sections.length_unit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn square(a: f64, z: f64, ccw: bool) -> Vec<[f64; 3]> {
        let mut r = vec![[0.0, 0.0, z], [a, 0.0, z], [a, a, z], [0.0, a, z]];
        if !ccw {
            r.reverse();
        }
        r
    }

    proptest! {
        #[test]
        fn two_squares_make_a_box(a in 0.5f64..50.0, h in 0.5f64..50.0, ccw0: bool, ccw1: bool) {
            let p = Polylines::from_parts(vec![square(a, 10.0, ccw0), square(a, 10.0 + h, ccw1)], vec![true, true], None).unwrap();
            let m = loft(&p, &LoftOptions::default()).unwrap();
            let want = a * a * h;
            let got = wireframes_ops::volume(&m).unwrap();
            prop_assert!((got - want).abs() <= 1e-9 * want.max(1.0), "{} vs {}", got, want);
        }
    }

    #[test]
    fn rings_of_different_sizes_link_into_a_solid() {
        let circle = |n: usize, r: f64, z: f64| -> Vec<[f64; 3]> {
            (0..n)
                .map(|k| {
                    let t = std::f64::consts::TAU * k as f64 / n as f64;
                    [r * t.cos(), r * t.sin(), z]
                })
                .collect()
        };
        let p = Polylines::from_parts(
            vec![
                circle(7, 3.0, 0.0),
                circle(12, 4.0, 5.0),
                circle(5, 2.0, 9.0),
            ],
            vec![true; 3],
            None,
        )
        .unwrap();
        let m = loft(&p, &LoftOptions::default()).unwrap();
        assert!(wireframes_ops::volume(&m).unwrap() > 0.0);
        let open = loft(&p, &LoftOptions { cap_ends: false }).unwrap();
        assert!(!open.is_closed());
    }

    fn ring(n: usize, r: f64, at: impl Fn(f64, f64) -> [f64; 3]) -> Vec<[f64; 3]> {
        (0..n)
            .map(|k| {
                let t = std::f64::consts::TAU * k as f64 / n as f64;
                at(r * t.cos(), r * t.sin())
            })
            .collect()
    }

    fn polygon_area(n: usize, r: f64) -> f64 {
        0.5 * n as f64 * r * r * (std::f64::consts::TAU / n as f64).sin()
    }

    #[test]
    fn long_band_to_an_oblique_section_is_a_truncated_prism() {
        for n in [4, 8, 11, 16] {
            for (len, slope) in [(5.0, 0.5), (40.0, 0.05), (40.0, 0.125)] {
                let a = ring(n, 2.5, |y, z| [0.0, y, z]);
                let b = ring(n, 2.5, |y, z| [len + slope * y, y, z]);
                let p = Polylines::from_parts(vec![a, b], vec![true; 2], None).unwrap();
                let m = loft(&p, &LoftOptions::default()).unwrap();
                let want = polygon_area(n, 2.5) * len;
                let got = wireframes_ops::volume(&m).unwrap();
                assert!(
                    (got - want).abs() <= 1e-9 * want,
                    "n {n} len {len}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn mitred_rings_at_a_bend_make_the_swept_prisms() {
        let (n, r, len) = (16, 2.5, 40.0);
        for bend in [0.1f64, 0.3, 0.6] {
            let (c, s, h) = (bend.cos(), bend.sin(), (bend / 2.0).tan());
            let a = ring(n, r, |y, z| [0.0, y, z]);
            let b = ring(n, r, |y, z| [len - h * y, y, z]);
            let d = ring(n, r, |y, z| [len + c * len - s * y, s * len + c * y, z]);
            let p = Polylines::from_parts(vec![a, b, d], vec![true; 3], None).unwrap();
            let m = loft(&p, &LoftOptions::default()).unwrap();
            let want = polygon_area(n, r) * 2.0 * len;
            let got = wireframes_ops::volume(&m).unwrap();
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "bend {bend}: {got} vs {want}"
            );
        }
    }

    fn rect() -> Vec<[f64; 3]> {
        vec![
            [0.0, -5.0, -2.0],
            [0.0, 5.0, -2.0],
            [0.0, 5.0, 2.0],
            [0.0, -5.0, 2.0],
        ]
    }

    fn pinch(end: Vec<[f64; 3]>, first: bool) -> Result<Mesh> {
        let (parts, closed) = if first {
            (vec![end, rect()], vec![false, true])
        } else {
            (vec![rect(), end], vec![true, false])
        };
        loft(
            &Polylines::from_parts(parts, closed, None)?,
            &LoftOptions::default(),
        )
    }

    #[test]
    fn section_pinching_out_to_a_line_or_point_is_a_wedge_or_pyramid() {
        let cases = [
            (vec![[30.0, -5.0, 0.0], [30.0, 5.0, 0.0]], 600.0),
            (
                vec![[30.0, -5.0, 0.0], [30.0, 0.0, 0.0], [30.0, 5.0, 0.0]],
                600.0,
            ),
            (vec![[30.0, 0.0, 0.0]], 400.0),
        ];
        for (end, want) in cases {
            for first in [false, true] {
                let m = pinch(end.clone(), first).unwrap();
                let got = wireframes_ops::volume(&m).unwrap();
                assert!(
                    (got - want).abs() <= 1e-9 * want,
                    "{end:?}: {got} vs {want}"
                );
                let col = m.face_attributes().column("section").unwrap();
                let wireframes_core::ColumnData::Int64(sec) = &col.data else {
                    panic!("section is Int64")
                };
                assert_eq!(sec.iter().filter(|&&s| s < 0).count(), 2);
            }
        }
    }

    #[test]
    fn similar_non_convex_sections_link_vertex_to_vertex_into_a_frustum() {
        let l = [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 2.0],
            [2.0, 2.0],
            [2.0, 10.0],
            [0.0, 10.0],
        ];
        for k in [0.5, 0.25, 2.0] {
            let at = |x: f64, s: f64| -> Vec<[f64; 3]> {
                l.iter()
                    .map(|p| [x, s * (p[0] - 4.0), s * (p[1] - 4.0)])
                    .collect()
            };
            let p = Polylines::from_parts(vec![at(0.0, 1.0), at(10.0, k)], vec![true; 2], None)
                .unwrap();
            let m = loft(&p, &LoftOptions::default()).unwrap();
            let (a, b) = (36.0, 36.0 * k * k);
            let want = 10.0 / 3.0 * (a + b + f64::sqrt(a * b));
            let got = wireframes_ops::volume(&m).unwrap();
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "scale {k}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn result_does_not_depend_on_start_vertex_or_direction_of_a_ring() {
        let ellipse = |x: f64, n: usize, phase: f64| -> Vec<[f64; 3]> {
            (0..n)
                .map(|k| {
                    let t = std::f64::consts::TAU * k as f64 / n as f64 + phase;
                    [x, 40.0 * t.cos(), 10.0 * t.sin()]
                })
                .collect()
        };
        let (a, b) = (ellipse(0.0, 8, 0.0), ellipse(25.0, 11, 0.37));
        let run = |a: Vec<[f64; 3]>, b: Vec<[f64; 3]>| {
            let p = Polylines::from_parts(vec![a, b], vec![true; 2], None).unwrap();
            loft(&p, &LoftOptions::default()).unwrap()
        };
        let want = run(a.clone(), b.clone());
        for shift in 0..11 {
            for reverse in [false, true] {
                let mut r = b.clone();
                r.rotate_left(shift);
                if reverse {
                    r.reverse();
                }
                let mut q = a.clone();
                q.rotate_left(shift % 8);
                let got = run(q, r);
                assert_eq!(
                    got.vertices(),
                    want.vertices(),
                    "shift {shift} reverse {reverse}"
                );
                assert_eq!(
                    got.triangles(),
                    want.triangles(),
                    "shift {shift} reverse {reverse}"
                );
            }
        }
    }

    #[test]
    fn only_end_sections_may_be_open() {
        let p = Polylines::from_parts(
            vec![
                rect(),
                vec![[30.0, 0.0, 0.0]],
                rect().iter().map(|p| [p[0] + 60.0, p[1], p[2]]).collect(),
            ],
            vec![true, false, true],
            None,
        )
        .unwrap();
        assert!(matches!(
            loft(&p, &LoftOptions::default()),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn multipart_section_is_unsupported() {
        let p = Polylines::from_parts(
            vec![
                square(1.0, 0.0, true),
                square(1.0, 1.0, true),
                square(1.0, 2.0, true),
            ],
            vec![true; 3],
            Some(vec![0, 1, 1]),
        )
        .unwrap();
        assert!(matches!(
            loft(&p, &LoftOptions::default()),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn canonical_start_matches_bruteforce() {
        let brute = |ring: &[[f64; 3]]| -> usize {
            let n = ring.len();
            (1..n).fold(0, |best, s| {
                let ord = (0..n)
                    .map(|i| cmp_canonical_pt(&ring[(s + i) % n], &ring[(best + i) % n]))
                    .find(|o| o.is_ne());
                if ord == Some(std::cmp::Ordering::Less) {
                    s
                } else {
                    best
                }
            })
        };
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [2.0, 0.0, 0.0];
        for r in [
            vec![a],
            vec![a, a, a],
            vec![b, a, b, a],
            vec![a, b, a, b],
            vec![c, b, a, c, b, a],
            vec![a, b, a, a, b, a],
            vec![b, a, a, b, a, a],
            vec![[-0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ] {
            assert_eq!(canonical_start(&r), brute(&r), "ring={r:?}");
        }
    }
}
