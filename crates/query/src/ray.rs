use std::cmp::Ordering;

use wireframes_core::exact::{self, Expansion, ImplicitPoint, V3, cross, dot, dot_f, sub_f};
use wireframes_core::intersect::{SegTri, classify_tri_signs};
use wireframes_core::predicates::{
    Sign, kept_axes, orient2d_axis, orient3d, orient3d_robust, point_in_robust_range,
    projection_axis, side_of_plane,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitKind {
    Interior,
    Edge,
    Vertex,
    Coplanar,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: f64,
    pub face: u32,
    pub point: [f64; 3],
    pub kind: HitKind,
    /// `Some` for closed meshes, except for `Coplanar` hits, which neither enter nor leave.
    pub entering: Option<bool>,
}

/// A ray `origin + t * dir`, `t >= 0`, or a segment `p + t * (q - p)`, `0 <= t <= 1`.
/// Every decision uses the exact direction (`dir`, or `q - p` as an expansion).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Line {
    Ray([f64; 3], [f64; 3]),
    Segment([f64; 3], [f64; 3]),
}

/// Rigorous `f64` filter for the sign of `((a - c) x (b - c)) . d`.
/// All four points must satisfy [`point_in_robust_range`] so no intermediate
/// overflows or underflows.
#[inline]
fn det_diff_dir_filtered(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> Option<Sign> {
    let u = [a[0] - c[0], a[1] - c[1], a[2] - c[2]];
    let v = [b[0] - c[0], b[1] - c[1], b[2] - c[2]];
    let p01 = u[1] * v[2];
    let p02 = u[2] * v[1];
    let p11 = u[2] * v[0];
    let p12 = u[0] * v[2];
    let p21 = u[0] * v[1];
    let p22 = u[1] * v[0];
    let det = (p01 - p02) * d[0] + (p11 - p12) * d[1] + (p21 - p22) * d[2];
    let perm = (p01.abs() + p02.abs()) * d[0].abs()
        + (p11.abs() + p12.abs()) * d[1].abs()
        + (p21.abs() + p22.abs()) * d[2].abs();
    let err = 8.0 * f64::EPSILON * perm;
    if det > err {
        Some(Sign::Positive)
    } else if det < -err {
        Some(Sign::Negative)
    } else {
        None
    }
}

#[inline]
fn side_of_plane_fast(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    use_robust: bool,
) -> Sign {
    if use_robust {
        Sign::of(orient3d_robust(a, b, c, p)).flip()
    } else {
        side_of_plane(p, a, b, c)
    }
}

impl Line {
    pub(crate) fn origin(&self) -> [f64; 3] {
        match *self {
            Line::Ray(p, _) | Line::Segment(p, _) => p,
        }
    }

    #[inline]
    pub(crate) fn in_robust_range(&self) -> bool {
        match *self {
            Line::Ray(p, d) | Line::Segment(p, d) => {
                point_in_robust_range(p) && point_in_robust_range(d)
            }
        }
    }

    fn dir(&self) -> V3 {
        match *self {
            Line::Ray(_, d) => exact::ex(d),
            Line::Segment(p, q) => sub_f(q, p),
        }
    }

    /// Sign of `det[u - p, v - p, D]`.
    #[inline]
    fn triple(&self, u: [f64; 3], v: [f64; 3], use_robust: bool) -> Sign {
        match *self {
            Line::Segment(p, q) => {
                if use_robust {
                    Sign::of(orient3d_robust(u, v, q, p))
                } else {
                    Sign::of(orient3d(u, v, q, p))
                }
            }
            Line::Ray(p, d) => {
                if use_robust && let Some(s) = det_diff_dir_filtered(u, v, p, d) {
                    return s;
                }
                dot_f(&cross(&sub_f(u, p), &sub_f(v, p)), d).sign()
            }
        }
    }

    /// Homogeneous coordinates `(X, W)`, `W > 0`, of the exact point at `t`.
    pub(crate) fn point_h(&self, t: &Param) -> (V3, Expansion) {
        let (p, d) = (self.origin(), self.dir());
        let x = [0, 1, 2].map(|k| t.den.scale(p[k]).sum(&t.num.product(&d[k])));
        (x, t.den.clone())
    }

    pub(crate) fn at(&self, t: f64) -> [f64; 3] {
        match *self {
            Line::Ray(p, d) => [0, 1, 2].map(|k| p[k] + t * d[k]),
            Line::Segment(p, q) => [0, 1, 2].map(|k| p[k] + t * (q[k] - p[k])),
        }
    }
}

fn expansion_bounds(e: &Expansion) -> Option<(f64, f64)> {
    let v = e.components()?;
    if v.is_empty() {
        return Some((0.0, 0.0));
    }
    if v.len() == 1 {
        return Some((v[0], v[0]));
    }
    let mut sum = 0.0;
    let mut abs_sum = 0.0;
    for &c in v {
        sum += c;
        abs_sum += c.abs();
    }
    let err = (v.len() as f64 * f64::EPSILON) * abs_sum + f64::MIN_POSITIVE;
    let lo = sum - err;
    let hi = sum + err;
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

fn param_bounds(num: &Expansion, den: &Expansion) -> (f64, f64) {
    let (Some((n_lo, n_hi)), Some((d_lo, d_hi))) = (expansion_bounds(num), expansion_bounds(den))
    else {
        return (f64::NEG_INFINITY, f64::INFINITY);
    };
    if !(d_lo > 0.0 && d_hi.is_finite()) {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let q_lo = if n_lo >= 0.0 {
        n_lo / d_hi
    } else {
        n_lo / d_lo
    };
    let q_hi = if n_hi >= 0.0 {
        n_hi / d_lo
    } else {
        n_hi / d_hi
    };
    let lo = q_lo - (q_lo.abs() * (2.0 * f64::EPSILON) + f64::MIN_POSITIVE);
    let hi = q_hi + (q_hi.abs() * (2.0 * f64::EPSILON) + f64::MIN_POSITIVE);
    if lo.is_finite() && hi.is_finite() && lo <= hi {
        (lo, hi)
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
}

/// Exact line parameter `num / den` with `den > 0`, plus a rigorous enclosing
/// `[lo, hi]` interval so disjoint comparisons resolve in floating point.
#[derive(Clone, Debug)]
pub(crate) struct Param {
    num: Expansion,
    den: Expansion,
    lo: f64,
    hi: f64,
}

impl Param {
    fn new(num: Expansion, den: Expansion) -> Param {
        let (num, den) = if den.sign() == Sign::Negative {
            (num.neg(), den.neg())
        } else {
            (num, den)
        };
        let (lo, hi) = param_bounds(&num, &den);
        Param { num, den, lo, hi }
    }

    pub(crate) fn zero() -> Param {
        Param {
            num: Expansion::zero(),
            den: Expansion::from_f64(1.0),
            lo: 0.0,
            hi: 0.0,
        }
    }

    pub(crate) fn one() -> Param {
        Param {
            num: Expansion::from_f64(1.0),
            den: Expansion::from_f64(1.0),
            lo: 1.0,
            hi: 1.0,
        }
    }

    #[inline]
    pub(crate) fn cmp(&self, o: &Param) -> Ordering {
        if self.lo > o.hi {
            return Ordering::Greater;
        }
        if self.hi < o.lo {
            return Ordering::Less;
        }
        if self.lo == self.hi && o.lo == o.hi && self.lo == o.lo {
            return Ordering::Equal;
        }
        self.num
            .product(&o.den)
            .diff(&o.num.product(&self.den))
            .sign()
            .to_ordering()
    }

    pub(crate) fn mid(&self, o: &Param) -> Param {
        Param::new(
            self.num.product(&o.den).sum(&o.num.product(&self.den)),
            self.den.product(&o.den).scale(2.0),
        )
    }

    pub(crate) fn value(&self) -> f64 {
        exact::quotient_estimate(&self.num, &self.den)
    }
}

/// Where a line meets one closed triangle: the parameter range `[lo, hi]` (a
/// single parameter unless coplanar) and the sign of `D . normal`.
#[derive(Clone, Debug)]
pub(crate) struct RawHit {
    pub lo: Param,
    pub hi: Param,
    pub face: u32,
    pub kind: HitKind,
    pub crossing: Sign,
    pub corner: Option<u8>,
}

/// Exact intersection of `line` with the closed, non-degenerate triangle `t`.
/// `use_robust` may be `true` only when all vertices of `t` and both vectors of
/// `line` satisfy [`point_in_robust_range`].
pub(crate) fn face_hit(
    t: &[[f64; 3]; 3],
    face: u32,
    line: &Line,
    use_robust: bool,
) -> Option<RawHit> {
    let p = line.origin();
    let sp = side_of_plane_fast(p, t[0], t[1], t[2], use_robust);
    let mut at_end = false;
    let mut cached_normal: Option<V3> = None;
    let sw = match *line {
        Line::Segment(_, q) => {
            let sq = side_of_plane_fast(q, t[0], t[1], t[2], use_robust);
            if sp == sq && sp != Sign::Zero {
                return None;
            }
            at_end = sq == Sign::Zero && sp != Sign::Zero;
            if sq != Sign::Zero { sq } else { sp.flip() }
        }
        Line::Ray(_, d) => {
            let sw = if use_robust {
                det_diff_dir_filtered(t[1], t[2], t[0], d)
            } else {
                None
            }
            .unwrap_or_else(|| {
                let n = exact::normal(t[0], t[1], t[2]);
                let s = dot_f(&n, d).sign();
                cached_normal = Some(n);
                s
            });
            if sw != Sign::Zero && sp == sw {
                return None;
            }
            if sw == Sign::Zero && sp != Sign::Zero {
                return None;
            }
            sw
        }
    };
    if sw == Sign::Zero {
        return coplanar_hit(t, face, line);
    }
    let opp = sw.flip();
    let mut s = [Sign::Zero; 3];
    for i in 0..3 {
        let si = line.triple(t[i], t[(i + 1) % 3], use_robust);
        if si == opp {
            return None;
        }
        s[i] = si;
    }
    let (kind, corner) = match classify_tri_signs(s, sw)? {
        SegTri::Interior => (HitKind::Interior, None),
        SegTri::Edge(_) => (HitKind::Edge, None),
        SegTri::Vertex(v) => (HitKind::Vertex, Some(v)),
        SegTri::Miss | SegTri::Coplanar => unreachable!(),
    };
    let param = if sp == Sign::Zero {
        Param::zero()
    } else if at_end {
        Param::one()
    } else {
        let n = cached_normal.unwrap_or_else(|| exact::normal(t[0], t[1], t[2]));
        let den = match *line {
            Line::Ray(_, d) => dot_f(&n, d),
            Line::Segment(a, b) => dot(&n, &sub_f(b, a)),
        };
        Param::new(dot(&n, &sub_f(t[0], p)), den)
    };
    Some(RawHit {
        lo: param.clone(),
        hi: param,
        face,
        kind,
        crossing: sw,
        corner,
    })
}

/// The line lies in the plane of `t`: the parameters where it is in the closed
/// triangle are `s * (a_e + t * b_e) >= 0` for each edge `e`.
fn coplanar_hit(t: &[[f64; 3]; 3], face: u32, line: &Line) -> Option<RawHit> {
    let axis = projection_axis(*t)?;
    let (i, j) = kept_axes(axis);
    let s = Sign::of(orient2d_axis(t[0], t[1], t[2], axis));
    let (p, d) = (line.origin(), line.dir());
    let cross2 = |u: &V3, v: &V3| u[i].product(&v[j]).diff(&u[j].product(&v[i]));
    let mut lo = Param::zero();
    let mut hi = matches!(line, Line::Segment(..)).then(Param::one);
    for e in 0..3 {
        let (u, v) = (t[e], t[(e + 1) % 3]);
        let uv = sub_f(v, u);
        let a = cross2(&uv, &sub_f(p, u));
        let b = cross2(&uv, &d);
        let (sa, sb) = (a.sign().times(s), b.sign().times(s));
        if sb == Sign::Zero {
            if sa == Sign::Negative {
                return None;
            }
            continue;
        }
        let bound = Param::new(a.neg(), b);
        if sb == Sign::Positive {
            if bound.cmp(&lo).is_gt() {
                lo = bound;
            }
        } else if hi.as_ref().is_none_or(|h| bound.cmp(h).is_lt()) {
            hi = Some(bound);
        }
    }
    let hi = hi.unwrap_or_else(|| lo.clone());
    if lo.cmp(&hi).is_gt() {
        return None;
    }
    Some(RawHit {
        lo,
        hi,
        face,
        kind: HitKind::Coplanar,
        crossing: Sign::Zero,
        corner: None,
    })
}

/// The `f64` point of a hit: a corner, the origin, the exactly rounded
/// segment-plane point, or `origin + t * dir` rounded in floating point.
pub(crate) fn hit_point(t: &[[f64; 3]; 3], line: &Line, h: &RawHit) -> [f64; 3] {
    if h.lo.num.sign() == Sign::Zero {
        return line.origin();
    }
    if let Some(v) = h.corner {
        return t[v as usize];
    }
    match (h.kind, line) {
        (HitKind::Interior | HitKind::Edge, Line::Segment(p, q)) => ImplicitPoint::Lpi {
            p: *p,
            q: *q,
            r: t[0],
            s: t[1],
            t: t[2],
        }
        .to_f64(),
        _ => line.at(h.lo.value()),
    }
}

/// Sorts hits by exact parameter then face, and keeps one hit per distinct point.
pub(crate) fn sort_and_collapse(hits: &mut Vec<RawHit>) {
    hits.sort_by(|a, b| a.lo.cmp(&b.lo).then(a.face.cmp(&b.face)));
    hits.dedup_by(|b, a| a.lo.cmp(&b.lo).is_eq());
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    fn kind(line: Line) -> Option<HitKind> {
        face_hit(&T, 0, &line, line.in_robust_range()).map(|h| h.kind)
    }

    #[test]
    fn rays_classify_interior_edge_vertex_and_miss() {
        let down = [0.0, 0.0, -1.0];
        assert_eq!(
            kind(Line::Ray([0.25, 0.25, 1.0], down)),
            Some(HitKind::Interior)
        );
        assert_eq!(kind(Line::Ray([0.5, 0.0, 1.0], down)), Some(HitKind::Edge));
        assert_eq!(kind(Line::Ray([0.5, 0.5, 1.0], down)), Some(HitKind::Edge));
        assert_eq!(
            kind(Line::Ray([1.0, 0.0, 1.0], down)),
            Some(HitKind::Vertex)
        );
        assert_eq!(kind(Line::Ray([0.6, 0.6, 1.0], down)), None);
        assert_eq!(kind(Line::Ray([0.25, 0.25, 1.0], [0.0, 0.0, 1.0])), None);
        let line = Line::Ray([0.25, 0.25, 2.0], [0.0, 0.0, -0.5]);
        let h = face_hit(&T, 0, &line, line.in_robust_range()).unwrap();
        assert_eq!(h.lo.value(), 4.0);
        assert_eq!(h.crossing, Sign::Negative);
    }

    #[test]
    fn segments_stop_at_their_ends() {
        let s = |a, b| {
            let line = Line::Segment(a, b);
            face_hit(&T, 0, &line, line.in_robust_range())
        };
        assert!(s([0.2, 0.2, 1.0], [0.2, 0.2, 0.5]).is_none());
        let h = s([0.2, 0.2, 1.0], [0.2, 0.2, 0.0]).unwrap();
        assert!(h.lo.cmp(&Param::one()).is_eq());
        let h = s([0.2, 0.2, 0.0], [0.2, 0.2, -1.0]).unwrap();
        assert!(h.lo.cmp(&Param::zero()).is_eq());
        assert_eq!(h.kind, HitKind::Interior);
    }

    #[test]
    fn coplanar_lines_report_their_range() {
        let run = |line: Line| face_hit(&T, 0, &line, line.in_robust_range());
        let h = run(Line::Ray([-1.0, 0.25, 0.0], [1.0, 0.0, 0.0])).unwrap();
        assert_eq!(h.kind, HitKind::Coplanar);
        assert_eq!((h.lo.value(), h.hi.value()), (1.0, 1.75));
        let h = run(Line::Segment([-1.0, 0.25, 0.0], [3.0, 0.25, 0.0])).unwrap();
        assert_eq!((h.lo.value(), h.hi.value()), (0.25, 0.4375));
        assert!(run(Line::Ray([-1.0, 2.0, 0.0], [1.0, 0.0, 0.0])).is_none());
        assert!(run(Line::Ray([2.0, 0.25, 0.0], [1.0, 0.0, 0.0])).is_none());
    }
}
