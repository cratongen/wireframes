//! Exact triangle-triangle and segment-triangle intersection tests. Triangles
//! must be non-degenerate (corners not collinear).

use crate::exact::ImplicitPoint;
use crate::predicates::{Sign, orient2d_axis, orient3d, projection_axis, side_of_plane};
use crate::vec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriTri {
    Disjoint,
    /// The closed triangles meet only where both boundaries meet.
    Touch,
    /// Some common point lies in the relative interior of one of them.
    Cross,
    /// Coplanar with an overlap of positive area.
    CoplanarOverlap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegTri {
    Miss,
    /// The segment meets the triangle's plane once, inside the open triangle.
    Interior,
    /// ... on the open edge from corner `e` to corner `(e + 1) % 3`.
    Edge(u8),
    /// ... at corner `v`.
    Vertex(u8),
    /// The segment lies in the triangle's plane and meets the closed triangle.
    Coplanar,
}

fn sgn(x: f64) -> Sign {
    Sign::of(x)
}

/// Classifies a point's signed positions against the three edges of a
/// non-degenerate triangle with orientation `want`: `None` outside, else
/// `Interior`, `Edge(e)`, or `Vertex(v)`.
pub fn classify_tri_signs(signs: [Sign; 3], want: Sign) -> Option<SegTri> {
    let opp = want.flip();
    let mut zeros = [0u8; 3];
    let mut n = 0usize;
    for (i, &x) in signs.iter().enumerate() {
        if x == opp {
            return None;
        }
        if x == Sign::Zero {
            zeros[n] = i as u8;
            n += 1;
        }
    }
    Some(match n {
        0 => SegTri::Interior,
        1 => SegTri::Edge(zeros[0]),
        2 => SegTri::Vertex(if zeros[1] == zeros[0] + 1 {
            zeros[1]
        } else {
            0
        }),
        _ => unreachable!("non-degenerate triangle cannot have three zero edge signs"),
    })
}

/// Position of `p`, coplanar with `t`, in the closed triangle `t` projected
/// by dropping `axis`: `None` outside, else the `SegTri` location.
fn locate_2d(p: [f64; 3], t: [[f64; 3]; 3], axis: usize) -> Option<SegTri> {
    let s = sgn(orient2d_axis(t[0], t[1], t[2], axis));
    let o = [0, 1, 2].map(|i| sgn(orient2d_axis(t[i], t[(i + 1) % 3], p, axis)));
    classify_tri_signs(o, s)
}

/// Closed point-in-triangle; `p` must be coplanar with `t`, else false.
pub fn point_in_triangle(p: [f64; 3], t: [[f64; 3]; 3]) -> bool {
    if side_of_plane(p, t[0], t[1], t[2]) != Sign::Zero {
        return false;
    }
    projection_axis(t).is_some_and(|axis| locate_2d(p, t, axis).is_some())
}

/// Whether `p` lies on the closed segment `ab` in the projection dropping `axis`.
pub fn on_segment_2d(p: [f64; 3], a: [f64; 3], b: [f64; 3], axis: usize) -> bool {
    let (i, j) = crate::predicates::kept_axes(axis);
    orient2d_axis(a, b, p, axis) == 0.0
        && [i, j]
            .into_iter()
            .all(|k| p[k] >= a[k].min(b[k]) && p[k] <= a[k].max(b[k]))
}

/// Closed segments `ab` and `cd` meet in the projection dropping `axis`.
pub(crate) fn segments_meet_2d(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
    axis: usize,
) -> bool {
    let o1 = sgn(orient2d_axis(a, b, c, axis));
    let o2 = sgn(orient2d_axis(a, b, d, axis));
    let o3 = sgn(orient2d_axis(c, d, a, axis));
    let o4 = sgn(orient2d_axis(c, d, b, axis));
    let proper = o1 == o2.flip() && o1 != Sign::Zero && o3 == o4.flip() && o3 != Sign::Zero;
    proper
        || on_segment_2d(c, a, b, axis)
        || on_segment_2d(d, a, b, axis)
        || on_segment_2d(a, c, d, axis)
        || on_segment_2d(b, c, d, axis)
}

/// Where the closed segment `pq` meets the closed triangle `t`, and the point
/// when it is a single one (explicit when it is an endpoint or a corner).
pub fn seg_tri(p: [f64; 3], q: [f64; 3], t: [[f64; 3]; 3]) -> (SegTri, Option<ImplicitPoint>) {
    let sp = side_of_plane(p, t[0], t[1], t[2]);
    let sq = side_of_plane(q, t[0], t[1], t[2]);
    if sp == sq && sp != Sign::Zero {
        return (SegTri::Miss, None);
    }
    if sp == Sign::Zero || sq == Sign::Zero {
        let axis = projection_axis(t).expect("triangle must be non-degenerate");
        if sp == Sign::Zero && sq == Sign::Zero {
            let hit = locate_2d(p, t, axis).is_some()
                || locate_2d(q, t, axis).is_some()
                || (0..3).any(|e| segments_meet_2d(p, q, t[e], t[(e + 1) % 3], axis));
            return if hit {
                (SegTri::Coplanar, None)
            } else {
                (SegTri::Miss, None)
            };
        }
        let x = if sp == Sign::Zero { p } else { q };
        return match locate_2d(x, t, axis) {
            None => (SegTri::Miss, None),
            Some(SegTri::Vertex(v)) => (
                SegTri::Vertex(v),
                Some(ImplicitPoint::Explicit(t[v as usize])),
            ),
            Some(k) => (k, Some(ImplicitPoint::Explicit(x))),
        };
    }
    // `orient3d(p, t[0], t[1], t[2]) == -orient3d(t[0], t[1], t[2], p)` (3 swaps),
    // so `side_of_plane(t[2], p, t[0], t[1]) == sp.flip()`.
    let o = sp.flip();
    let s = [0, 1, 2].map(|i| side_of_plane(q, p, t[i], t[(i + 1) % 3]));
    match classify_tri_signs(s, o) {
        None => (SegTri::Miss, None),
        Some(SegTri::Vertex(v)) => (
            SegTri::Vertex(v),
            Some(ImplicitPoint::Explicit(t[v as usize])),
        ),
        Some(kind @ (SegTri::Interior | SegTri::Edge(_))) => (
            kind,
            Some(ImplicitPoint::Lpi {
                p,
                q,
                r: t[0],
                s: t[1],
                t: t[2],
            }),
        ),
        Some(SegTri::Miss | SegTri::Coplanar) => unreachable!(),
    }
}

enum TriSection {
    /// Only corner `p0` lies on the other triangle's plane; the other two
    /// corners lie strictly on the same side.
    SingleVertex([f64; 3]),
    /// Cyclically rotated triangle with corner 0 strictly off the other plane
    /// (on the positive side after optionally flipping the other triangle).
    Segment {
        tri: [[f64; 3]; 3],
        flip_other: bool,
        straddles: bool,
    },
}

#[inline]
fn classify_section(t: [[f64; 3]; 3], s: [Sign; 3]) -> TriSection {
    let mut n_pos = 0u8;
    let mut n_neg = 0u8;
    let mut i_pos = 0usize;
    let mut i_neg = 0usize;
    let mut i_zero = 0usize;
    for k in 0..3 {
        match s[k] {
            Sign::Positive => {
                n_pos += 1;
                i_pos = k;
            }
            Sign::Negative => {
                n_neg += 1;
                i_neg = k;
            }
            Sign::Zero => {
                i_zero = k;
            }
        }
    }
    let n_zero = 3 - n_pos - n_neg;
    if n_zero == 1 && (n_pos == 2 || n_neg == 2) {
        return TriSection::SingleVertex(t[i_zero]);
    }
    let (lone, flip_other, straddles) = if n_pos == 1 {
        (i_pos, false, n_neg > 0)
    } else {
        // Either (n_pos == 2, n_neg == 1) or (n_pos == 0, n_neg == 1, n_zero == 2).
        (i_neg, true, n_pos > 0)
    };
    let tri = [t[lone], t[(lone + 1) % 3], t[(lone + 2) % 3]];
    TriSection::Segment {
        tri,
        flip_other,
        straddles,
    }
}

/// Exact Guigue–Devillers (2003) predicate-only triangle-triangle intersection
/// given precomputed `sb = b.map(|p| side_of_plane(p, a[0], a[1], a[2]))`.
pub fn tri_tri_with_signs(a: [[f64; 3]; 3], b: [[f64; 3]; 3], sb: [Sign; 3]) -> TriTri {
    if sb[0] != Sign::Zero && sb[1] == sb[0] && sb[2] == sb[0] {
        return TriTri::Disjoint;
    }
    if sb[0] == Sign::Zero && sb[1] == Sign::Zero && sb[2] == Sign::Zero {
        return coplanar(a, b);
    }
    let sa = a.map(|p| side_of_plane(p, b[0], b[1], b[2]));
    if sa[0] != Sign::Zero && sa[1] == sa[0] && sa[2] == sa[0] {
        return TriTri::Disjoint;
    }

    match (classify_section(a, sa), classify_section(b, sb)) {
        (TriSection::SingleVertex(p0), TriSection::SingleVertex(q0)) => {
            if p0 == q0 {
                TriTri::Touch
            } else {
                TriTri::Disjoint
            }
        }
        (TriSection::SingleVertex(p0), _) => {
            let axis = projection_axis(b).expect("triangle must be non-degenerate");
            match locate_2d(p0, b, axis) {
                None => TriTri::Disjoint,
                Some(SegTri::Interior) => TriTri::Cross,
                Some(_) => TriTri::Touch,
            }
        }
        (_, TriSection::SingleVertex(q0)) => {
            let axis = projection_axis(a).expect("triangle must be non-degenerate");
            match locate_2d(q0, a, axis) {
                None => TriTri::Disjoint,
                Some(SegTri::Interior) => TriTri::Cross,
                Some(_) => TriTri::Touch,
            }
        }
        (
            TriSection::Segment {
                tri: mut p,
                flip_other: flip_q,
                straddles: p_straddles,
            },
            TriSection::Segment {
                tri: mut q,
                flip_other: flip_p,
                straddles: q_straddles,
            },
        ) => {
            if flip_q {
                q.swap(1, 2);
            }
            if flip_p {
                p.swap(1, 2);
            }
            // Along L = n_q x n_p: P meets L in [i1, i2] (i1 < i2), Q meets L in [j2, j1] (j2 < j1).
            // sign(orient3d(p0, p1, q0, q1)) == sign(j1 - i1)
            // sign(orient3d(p0, p2, q0, q2)) == sign(j2 - i2)
            let s1 = Sign::of(orient3d(p[0], p[1], q[0], q[1]));
            if s1 == Sign::Negative {
                return TriTri::Disjoint;
            }
            let s2 = Sign::of(orient3d(p[0], p[2], q[0], q[2]));
            if s2 == Sign::Positive {
                return TriTri::Disjoint;
            }
            if s1 == Sign::Positive && s2 == Sign::Negative {
                if p_straddles || q_straddles {
                    TriTri::Cross
                } else {
                    TriTri::Touch
                }
            } else {
                TriTri::Touch
            }
        }
    }
}

/// Classifies the intersection of two closed, non-degenerate triangles exactly.
pub fn tri_tri(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> TriTri {
    let sb = b.map(|p| side_of_plane(p, a[0], a[1], a[2]));
    tri_tri_with_signs(a, b, sb)
}

fn coplanar(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> TriTri {
    let axis = projection_axis(a).expect("triangle must be non-degenerate");
    let mut weak = false;
    for (t, u) in [(a, b), (b, a)] {
        let s = sgn(orient2d_axis(t[0], t[1], t[2], axis));
        for i in 0..3 {
            let o = u.map(|p| sgn(orient2d_axis(t[i], t[(i + 1) % 3], p, axis)));
            if o.iter().all(|&x| x == s.flip()) {
                return TriTri::Disjoint;
            }
            weak |= o.iter().all(|&x| x != s);
        }
    }
    if weak {
        TriTri::Touch
    } else {
        TriTri::CoplanarOverlap
    }
}

/// Closest point of segment `ab` to the origin.
fn closest_on_segment_origin(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let ab = vec3::sub(b, a);
    let l2 = vec3::dot(ab, ab);
    if l2 == 0.0 {
        return a;
    }
    vec3::add(a, vec3::scale(ab, (-vec3::dot(a, ab) / l2).clamp(0.0, 1.0)))
}

fn closest_on_edges_origin(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    [
        closest_on_segment_origin(a, b),
        closest_on_segment_origin(b, c),
        closest_on_segment_origin(c, a),
    ]
    .into_iter()
    .min_by(|x, y| vec3::norm2(*x).total_cmp(&vec3::norm2(*y)))
    .expect("three edges")
}

fn scale_pow2(mut x: f64, mut e: i32) -> f64 {
    while e > 1000 {
        x *= 2f64.powi(1000);
        e -= 1000;
    }
    while e < -1000 {
        x *= 2f64.powi(-1000);
        e += 1000;
    }
    x * 2f64.powi(e)
}

fn closest_on_triangle_origin_scaled(t: [[f64; 3]; 3], degenerate: bool) -> [f64; 3] {
    let [a, b, c] = t;
    if degenerate {
        return closest_on_edges_origin(a, b, c);
    }
    let (ab, ac) = (vec3::sub(b, a), vec3::sub(c, a));
    let neg = |v: [f64; 3]| v.map(|x| -x);
    let (d1, d2) = (vec3::dot(ab, neg(a)), vec3::dot(ac, neg(a)));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let (d3, d4) = (vec3::dot(ab, neg(b)), vec3::dot(ac, neg(b)));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return vec3::add(a, vec3::scale(ab, d1 / (d1 - d3)));
    }
    let (d5, d6) = (vec3::dot(ab, neg(c)), vec3::dot(ac, neg(c)));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return vec3::add(a, vec3::scale(ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return vec3::add(
            b,
            vec3::scale(vec3::sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))),
        );
    }
    let sum = va + vb + vc;
    if sum == 0.0 {
        return closest_on_edges_origin(a, b, c);
    }
    let denom = 1.0 / sum;
    let (v, w) = (vb * denom, vc * denom);
    [0, 1, 2].map(|k| a[k] + ab[k] * v + ac[k] * w)
}

/// Closest point of triangle `t` to the origin (Ericson, Real-Time Collision
/// Detection, 5.1.5). Degenerate triangles use their three edges.
pub fn closest_on_triangle_origin(t: [[f64; 3]; 3], degenerate: bool) -> [f64; 3] {
    let max_c = t
        .as_flattened()
        .iter()
        .map(|x| x.abs())
        .fold(0.0f64, f64::max);
    if max_c == 0.0 {
        return [0.0; 3];
    }
    if max_c.is_finite() && !(1e-60..=1e60).contains(&max_c) {
        let e = max_c.log2().floor() as i32;
        let scaled = t.map(|p| p.map(|x| scale_pow2(x, -e)));
        return closest_on_triangle_origin_scaled(scaled, degenerate).map(|x| scale_pow2(x, e));
    }
    closest_on_triangle_origin_scaled(t, degenerate)
}

/// Closest point of triangle `t` to `p` (Ericson, Real-Time Collision
/// Detection, 5.1.5). Degenerate triangles use their three edges.
pub fn closest_on_triangle(p: [f64; 3], t: [[f64; 3]; 3], degenerate: bool) -> [f64; 3] {
    vec3::add(
        p,
        closest_on_triangle_origin(t.map(|v| vec3::sub(v, p)), degenerate),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const T: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    fn shift(t: [[f64; 3]; 3], d: [f64; 3]) -> [[f64; 3]; 3] {
        t.map(|p| [p[0] + d[0], p[1] + d[1], p[2] + d[2]])
    }

    #[test]
    fn crossing_touching_and_disjoint() {
        let vertical = [[0.2, 0.2, -1.0], [0.2, 0.2, 1.0], [0.6, 0.2, 0.5]];
        assert_eq!(tri_tri(T, vertical), TriTri::Cross);
        assert_eq!(tri_tri(T, shift(T, [0.0, 0.0, 1.0])), TriTri::Disjoint);
        let corner_on_face = [[0.2, 0.2, 0.0], [0.2, 0.2, 1.0], [0.6, 0.2, 1.0]];
        assert_eq!(tri_tri(T, corner_on_face), TriTri::Cross);
        let shared_edge = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(tri_tri(T, shared_edge), TriTri::Touch);
        let shared_vertex = [[1.0, 0.0, 0.0], [2.0, 0.0, 1.0], [2.0, 1.0, 1.0]];
        assert_eq!(tri_tri(T, shared_vertex), TriTri::Touch);
        let edge_on_edge = [[0.5, 0.5, 0.0], [0.5, 0.5, 1.0], [1.0, 1.0, 1.0]];
        assert_eq!(tri_tri(T, edge_on_edge), TriTri::Touch);
    }

    #[test]
    fn interiors_crossing_between_boundary_points_is_cross() {
        let a = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 2.0, 0.0]];
        let b = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 2.0]];
        assert_eq!(tri_tri(a, b), TriTri::Touch);
        let b = [[1.0, -1.0, -1.0], [1.0, 3.0, 1.0], [1.0, 3.0, -1.0]];
        assert_eq!(tri_tri(a, b), TriTri::Cross);
    }

    #[test]
    fn coplanar_cases() {
        assert_eq!(
            tri_tri(T, shift(T, [0.25, 0.25, 0.0])),
            TriTri::CoplanarOverlap
        );
        assert_eq!(tri_tri(T, shift(T, [1.0, 0.0, 0.0])), TriTri::Touch);
        assert_eq!(tri_tri(T, shift(T, [2.0, 0.0, 0.0])), TriTri::Disjoint);
        let mirrored = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        assert_eq!(tri_tri(T, mirrored), TriTri::Touch);
        assert_eq!(tri_tri(T, T), TriTri::CoplanarOverlap);
    }

    #[test]
    fn seg_tri_locations() {
        let up = |x: f64, y: f64| ([x, y, -1.0], [x, y, 1.0]);
        let (p, q) = up(0.25, 0.25);
        let (k, pt) = seg_tri(p, q, T);
        assert_eq!(k, SegTri::Interior);
        assert_eq!(pt.unwrap().to_f64(), [0.25, 0.25, 0.0]);
        let (p, q) = up(0.5, 0.0);
        assert_eq!(seg_tri(p, q, T).0, SegTri::Edge(0));
        let (p, q) = up(0.0, 1.0);
        assert_eq!(seg_tri(p, q, T).0, SegTri::Vertex(2));
        let (p, q) = up(0.0, 0.0);
        assert_eq!(seg_tri(p, q, T).0, SegTri::Vertex(0));
        let (p, q) = up(1.0, 1.0);
        assert_eq!(seg_tri(p, q, T).0, SegTri::Miss);
        assert_eq!(
            seg_tri([0.2, 0.2, 0.0], [0.2, 0.2, 1.0], T).0,
            SegTri::Interior
        );
        assert_eq!(seg_tri([0.2, 0.2, 0.5], [0.2, 0.2, 1.0], T).0, SegTri::Miss);
        assert_eq!(
            seg_tri([-1.0, 0.5, 0.0], [2.0, 0.5, 0.0], T).0,
            SegTri::Coplanar
        );
        assert_eq!(
            seg_tri([-1.0, 2.0, 0.0], [2.0, 2.0, 0.0], T).0,
            SegTri::Miss
        );
        assert!(point_in_triangle([0.5, 0.5, 0.0], T));
        assert!(!point_in_triangle([0.5, 0.5, 1e-300], T));
    }

    fn tri_tri_reference(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> TriTri {
        use crate::exact::cmp_lex;
        use std::cmp::Ordering;
        let sb = b.map(|p| side_of_plane(p, a[0], a[1], a[2]));
        if sb[0] != Sign::Zero && sb.iter().all(|&s| s == sb[0]) {
            return TriTri::Disjoint;
        }
        let sa = a.map(|p| side_of_plane(p, b[0], b[1], b[2]));
        if sa[0] != Sign::Zero && sa.iter().all(|&s| s == sa[0]) {
            return TriTri::Disjoint;
        }
        if sb.iter().all(|&s| s == Sign::Zero) {
            return coplanar(a, b);
        }
        let section = |x: [[f64; 3]; 3], y: [[f64; 3]; 3], sx: [Sign; 3]| {
            let mut pts = vec![];
            for i in 0..3 {
                let j = (i + 1) % 3;
                if sx[i] == Sign::Zero {
                    pts.push(ImplicitPoint::Explicit(x[i]));
                }
                if sx[i] != Sign::Zero && sx[j] == sx[i].flip() {
                    pts.push(ImplicitPoint::Lpi {
                        p: x[i],
                        q: x[j],
                        r: y[0],
                        s: y[1],
                        t: y[2],
                    });
                }
            }
            let lo = pts.iter().min_by(|u, v| cmp_lex(u, v)).unwrap().clone();
            let hi = pts.iter().max_by(|u, v| cmp_lex(u, v)).unwrap().clone();
            (lo, hi)
        };
        let a_straddles = sa.contains(&Sign::Positive) && sa.contains(&Sign::Negative);
        let b_straddles = sb.contains(&Sign::Positive) && sb.contains(&Sign::Negative);
        let (a0, a1) = section(a, b, sa);
        let (b0, b1) = section(b, a, sb);
        let lo = if cmp_lex(&a0, &b0) == Ordering::Less {
            &b0
        } else {
            &a0
        };
        let hi = if cmp_lex(&a1, &b1) == Ordering::Less {
            &a1
        } else {
            &b1
        };
        match cmp_lex(lo, hi) {
            Ordering::Greater => TriTri::Disjoint,
            Ordering::Less if a_straddles || b_straddles => TriTri::Cross,
            Ordering::Less => TriTri::Touch,
            Ordering::Equal => {
                let inside = |p: &ImplicitPoint, x0: &ImplicitPoint, x1: &ImplicitPoint| {
                    cmp_lex(x0, p) == Ordering::Less && cmp_lex(p, x1) == Ordering::Less
                };
                if (a_straddles && inside(lo, &a0, &a1)) || (b_straddles && inside(lo, &b0, &b1)) {
                    TriTri::Cross
                } else {
                    TriTri::Touch
                }
            }
        }
    }

    fn tri() -> impl Strategy<Value = [[f64; 3]; 3]> {
        proptest::array::uniform3(proptest::array::uniform3(-2i8..=2))
            .prop_map(|t| t.map(|p| p.map(|x| x as f64 * 0.5)))
            .prop_filter("non-degenerate", |t| projection_axis(*t).is_some())
    }

    proptest! {
        #[test]
        fn tri_tri_matches_reference(a in tri(), b in tri()) {
            prop_assert_eq!(tri_tri(a, b), tri_tri_reference(a, b));
        }

        #[test]
        fn tri_tri_is_symmetric_and_rotation_invariant(a in tri(), b in tri(), r in 0usize..3, flip in proptest::bool::ANY) {
            let k = tri_tri(a, b);
            prop_assert_eq!(tri_tri(b, a), k);
            let mut rb = [b[r], b[(r + 1) % 3], b[(r + 2) % 3]];
            if flip {
                rb.swap(1, 2);
            }
            prop_assert_eq!(tri_tri(a, rb), k);
        }

        #[test]
        fn disjoint_iff_no_edge_meets_the_other(a in tri(), b in tri()) {
            let hits = (0..3).any(|e| seg_tri(a[e], a[(e + 1) % 3], b).0 != SegTri::Miss)
                || (0..3).any(|e| seg_tri(b[e], b[(e + 1) % 3], a).0 != SegTri::Miss);
            prop_assert_eq!(tri_tri(a, b) == TriTri::Disjoint, !hits);
        }
    }
}
