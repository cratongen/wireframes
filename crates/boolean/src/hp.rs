//! Exact points for the arrangement: explicit `f64` points and homogeneous
//! points `(X, Y, Z) / W` whose coordinates are compressed floating-point
//! expansions (Shewchuk 1997), with `W > 0`. Every predicate here returns the
//! exact sign; nothing is decided on rounded values.

use std::cmp::Ordering;
use std::sync::{Arc, OnceLock};

use wireframes_core::exact::{
    Expansion, V3, cross, dot, dot_f, normal, quotient_estimate, round_quotient, split_f64, sub_f,
};
use wireframes_core::predicates::{
    Sign, kept_axes, orient2d_axis, point_in_robust_range, side_of_plane,
};

#[derive(Debug)]
pub(crate) struct Hp {
    x: V3,
    w: Expansion,
    approx: [f64; 3],
    err: [f64; 3],
    rounded: OnceLock<[f64; 3]>,
}

#[derive(Clone, Debug)]
pub(crate) enum Pt {
    E([f64; 3]),
    H(Arc<Hp>),
}

/// The plane through three explicit points with its exact normal
/// `(b - a) x (c - a)` and offset `n . a`.
#[derive(Clone, Debug)]
pub(crate) struct Plane {
    pub c: [[f64; 3]; 3],
    n: V3,
    d: Expansion,
    pub(crate) n_f64: [f64; 3],
    pub(crate) n_err: [f64; 3],
}

/// `(val, err)` such that the exact value of `e` provably lies in
/// `[val - err, val + err]` when `err.is_finite()`, or `err = f64::INFINITY`
/// when outside the fast expansion range.
#[inline]
fn exp_approx_err(e: &Expansion) -> (f64, f64) {
    let Some(v) = e.components() else {
        return (e.estimate(), f64::INFINITY);
    };
    let m = v.len();
    if m == 0 {
        return (0.0, 0.0);
    }
    if m == 1 {
        return (v[0], 0.0);
    }
    if m > 1024 {
        return (e.estimate(), f64::INFINITY);
    }
    let mut s = 0.0f64;
    let mut abs_sum = 0.0f64;
    for &c in v {
        s += c;
        abs_sum += c.abs();
    }
    if !s.is_finite() || !abs_sum.is_finite() {
        return (s, f64::INFINITY);
    }
    let err = ((m as f64) * f64::EPSILON * abs_sum + f64::MIN_POSITIVE).next_up();
    (s, err)
}

impl Plane {
    pub(crate) fn new(c: [[f64; 3]; 3]) -> Plane {
        let n = normal(c[0], c[1], c[2]);
        let d = dot_f(&n, c[0]);
        let mut n_f64 = [0.0; 3];
        let mut n_err = [f64::INFINITY; 3];
        for k in 0..3 {
            let (v, e) = exp_approx_err(&n[k]);
            n_f64[k] = v;
            n_err[k] = e;
        }
        Plane {
            c,
            n,
            d,
            n_f64,
            n_err,
        }
    }

    /// Sign of the exact normal's component `k`.
    #[cfg(test)]
    pub(crate) fn normal_sign(&self, k: usize) -> Sign {
        self.n[k].sign()
    }

    pub(crate) fn normal_exp(&self) -> &V3 {
        &self.n
    }

    pub(crate) fn normal_f64(&self) -> [f64; 3] {
        self.n_f64
    }
}

/// Fast `f64` outward normal `(c[1] - c[0]) x (c[2] - c[0])` matching
/// `Plane::new(c).normal_f64()`'s exact sign and accuracy, falling back to
/// exact `Expansion` only on heavy cancellation or extreme scales.
#[inline]
pub(crate) fn face_normal_f64(c: [[f64; 3]; 3]) -> [f64; 3] {
    let [a, b, e] = c;
    if point_in_robust_range(a) & point_in_robust_range(b) & point_in_robust_range(e) {
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [e[0] - a[0], e[1] - a[1], e[2] - a[2]];
        let p = [
            (u[1] * v[2], u[2] * v[1]),
            (u[2] * v[0], u[0] * v[2]),
            (u[0] * v[1], u[1] * v[0]),
        ];
        let n = [p[0].0 - p[0].1, p[1].0 - p[1].1, p[2].0 - p[2].1];
        let ok = (0..3).all(|k| {
            let mag = p[k].0.abs() + p[k].1.abs();
            mag == 0.0
                || n[k].abs() > 1e-11 * mag
                || (n[k] == 0.0 && orient2d_axis(a, b, e, k) == 0.0)
        });
        if ok {
            return n;
        }
    }
    normal(a, b, e).map(|comp| comp.estimate())
}

impl Hp {
    fn point(mut x: V3, mut w: Expansion) -> Pt {
        match w.sign() {
            Sign::Zero => panic!("homogeneous point with zero weight"),
            Sign::Negative => {
                w = w.neg();
                x = x.map(|c| c.neg());
            }
            Sign::Positive => {}
        }
        let (dw, ew) = exp_approx_err(&w);
        let w_lo = if dw.is_finite() && ew.is_finite() && dw > ew {
            (dw - ew).next_down()
        } else {
            0.0
        };
        let mut approx = [0.0; 3];
        let mut err = [f64::INFINITY; 3];
        for k in 0..3 {
            let (nx, ex) = exp_approx_err(&x[k]);
            if w_lo > 0.0 && nx.is_finite() && ex.is_finite() {
                let q = nx / dw;
                if q.is_finite() {
                    approx[k] = q;
                    let qa = q.abs();
                    let q_err = qa.next_up() - qa;
                    let q_abs_hi = (qa + q_err).next_up();
                    let num = (ex + (q_abs_hi * ew).next_up()).next_up();
                    let quot_err = (num / w_lo).next_up();
                    let total = (q_err + quot_err).next_up();
                    if total.is_finite() {
                        err[k] = total;
                    }
                    continue;
                }
            }
            approx[k] = quotient_estimate(&x[k], &w);
            err[k] = f64::INFINITY;
        }
        Pt::H(Arc::new(Hp {
            x,
            w,
            approx,
            err,
            rounded: OnceLock::new(),
        }))
    }
}

impl Pt {
    fn num(&self, k: usize) -> Expansion {
        match self {
            Pt::E(p) => Expansion::from_f64(p[k]),
            Pt::H(h) => h.x[k].clone(),
        }
    }

    fn den(&self) -> Expansion {
        match self {
            Pt::E(_) => Expansion::from_f64(1.0),
            Pt::H(h) => h.w.clone(),
        }
    }

    #[inline]
    fn approx_err(&self, k: usize) -> (f64, f64) {
        match self {
            Pt::E(p) => (p[k], 0.0),
            Pt::H(h) => (h.approx[k], h.err[k]),
        }
    }

    pub(crate) fn approx(&self) -> [f64; 3] {
        match self {
            Pt::E(p) => *p,
            Pt::H(h) => h.approx,
        }
    }

    pub(crate) fn explicit(&self) -> Option<[f64; 3]> {
        match self {
            Pt::E(p) => Some(*p),
            Pt::H(_) => None,
        }
    }

    /// Each coordinate rounded to the nearest `f64`.
    pub(crate) fn to_f64(&self) -> [f64; 3] {
        match self {
            Pt::E(p) => *p,
            Pt::H(h) => *h
                .rounded
                .get_or_init(|| [0, 1, 2].map(|k| round_quotient(&h.x[k], &h.w))),
        }
    }

    /// The point `p + (n / d) (q - p)`, `d != 0`.
    pub(crate) fn on_line(p: [f64; 3], q: [f64; 3], n: &Expansion, d: &Expansion) -> Pt {
        let x = [0, 1, 2].map(|k| {
            d.scale(p[k])
                .sum(&Expansion::diff_f64(q[k], p[k]).product(n))
        });
        Hp::point(x, d.clone())
    }

    /// Line through `p, q` meets `plane`; the line must not be parallel to it.
    pub(crate) fn lpi(p: [f64; 3], q: [f64; 3], plane: &Plane) -> Pt {
        Pt::on_line(
            p,
            q,
            &dot(&plane.n, &sub_f(plane.c[0], p)),
            &dot(&plane.n, &sub_f(q, p)),
        )
    }

    /// Proper crossing of coplanar segments `a0 a1` and `b0 b1`, decided in the
    /// projection dropping `drop`.
    pub(crate) fn cross2d(
        a0: [f64; 3],
        a1: [f64; 3],
        b0: [f64; 3],
        b1: [f64; 3],
        drop: usize,
    ) -> Pt {
        let (i, j) = kept_axes(drop);
        let o = |p: [f64; 3]| {
            Expansion::diff_f64(b1[i], b0[i])
                .product(&Expansion::diff_f64(p[j], b0[j]))
                .diff(&Expansion::diff_f64(b1[j], b0[j]).product(&Expansion::diff_f64(p[i], b0[i])))
        };
        let (o0, o1) = (o(a0), o(a1));
        Pt::on_line(a0, a1, &o0, &o0.diff(&o1))
    }

    /// The point of `plane` whose coordinates on the kept axes of `drop` are
    /// `(u, v)`; the normal's component `drop` must be nonzero.
    pub(crate) fn on_plane(plane: &Plane, drop: usize, u: f64, v: f64) -> Pt {
        let (i, j) = kept_axes(drop);
        let n = &plane.n;
        let mut x = [Expansion::zero(), Expansion::zero(), Expansion::zero()];
        x[i] = n[drop].scale(u);
        x[j] = n[drop].scale(v);
        x[drop] = plane.d.diff(&n[i].scale(u)).diff(&n[j].scale(v));
        Hp::point(x, n[drop].clone())
    }

    /// Segment `a b` meets the plane `(p - origin) . normal = 0`; `a` and `b`
    /// must lie strictly on opposite sides.
    pub(crate) fn plane_cross(a: [f64; 3], b: [f64; 3], origin: [f64; 3], normal: [f64; 3]) -> Pt {
        Pt::on_line(
            a,
            b,
            &dot_f(&sub_f(origin, a), normal),
            &dot_f(&sub_f(b, a), normal),
        )
    }
}

/// Sign of the projected orientation of `a, b, c` dropping axis `drop`: the
/// sign of component `drop` of `(b - a) x (c - a)`.
pub(crate) fn orient2d(a: &Pt, b: &Pt, c: &Pt, drop: usize) -> Sign {
    if let (Pt::E(a), Pt::E(b), Pt::E(c)) = (a, b, c) {
        return Sign::of(orient2d_axis(*a, *b, *c, drop));
    }
    let (i, j) = kept_axes(drop);
    let (ax, eax) = a.approx_err(i);
    let (ay, eay) = a.approx_err(j);
    let (bx, ebx) = b.approx_err(i);
    let (by, eby) = b.approx_err(j);
    let (cx, ecx) = c.approx_err(i);
    let (cy, ecy) = c.approx_err(j);

    let ux = bx - ax;
    let uy = by - ay;
    let vx = cx - ax;
    let vy = cy - ay;
    let p1 = ux * vy;
    let p2 = uy * vx;
    let det = p1 - p2;

    let eux = (eax + ebx) + f64::EPSILON * ux.abs();
    let euy = (eay + eby) + f64::EPSILON * uy.abs();
    let evx = (eax + ecx) + f64::EPSILON * vx.abs();
    let evy = (eay + ecy) + f64::EPSILON * vy.abs();

    let err1 = ux.abs() * evy + vy.abs() * eux + eux * evy;
    let err2 = uy.abs() * evx + vx.abs() * euy + euy * evx;
    let bound = ((err1 + err2) + f64::EPSILON * (p1.abs() + p2.abs() + det.abs()))
        * (1.0 + 32.0 * f64::EPSILON)
        + 16.0 * f64::MIN_POSITIVE;
    if bound.is_finite() && det.abs() > bound {
        return Sign::of(det);
    }

    let r = [a, b, c].map(|p| [p.num(i), p.num(j), p.den()]);
    let m = |p: usize, q: usize, s: usize, t: usize| {
        r[1][p].product(&r[2][q]).diff(&r[1][s].product(&r[2][t]))
    };
    r[0][0]
        .product(&m(1, 2, 2, 1))
        .diff(&r[0][1].product(&m(0, 2, 2, 0)))
        .sum(&r[0][2].product(&m(0, 1, 1, 0)))
        .sign()
}

#[inline]
pub(crate) fn cmp_axis(a: &Pt, b: &Pt, k: usize) -> Ordering {
    if let (Pt::E(a), Pt::E(b)) = (a, b) {
        return a[k].partial_cmp(&b[k]).expect("finite coordinates");
    }
    let (va, ea) = a.approx_err(k);
    let (vb, eb) = b.approx_err(k);
    let diff = va - vb;
    let e = ea + eb;
    let margin = e + 4.0 * f64::EPSILON * (e + diff.abs());
    if margin.is_finite() && diff.abs() > margin {
        return if diff > 0.0 {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    a.num(k)
        .product(&b.den())
        .diff(&b.num(k).product(&a.den()))
        .sign()
        .to_ordering()
}

pub(crate) fn cmp_lex(a: &Pt, b: &Pt) -> Ordering {
    (0..3)
        .map(|k| cmp_axis(a, b, k))
        .find(|o| *o != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
}

/// Lexicographic order on the kept axes of `drop`.
pub(crate) fn cmp_proj(a: &Pt, b: &Pt, drop: usize) -> Ordering {
    let (i, j) = kept_axes(drop);
    cmp_axis(a, b, i).then_with(|| cmp_axis(a, b, j))
}

#[inline]
fn dot3_filter(va: [f64; 3], ea: [f64; 3], vb: [f64; 3], eb: [f64; 3]) -> Option<Sign> {
    let p0 = va[0] * vb[0];
    let p1 = va[1] * vb[1];
    let p2 = va[2] * vb[2];
    let s = (p0 + p1) + p2;
    let e0 = va[0].abs() * eb[0] + vb[0].abs() * ea[0] + ea[0] * eb[0];
    let e1 = va[1].abs() * eb[1] + vb[1].abs() * ea[1] + ea[1] * eb[1];
    let e2 = va[2].abs() * eb[2] + vb[2].abs() * ea[2] + ea[2] * eb[2];
    let abs_sum = (p0.abs() + p1.abs()) + p2.abs();
    let bound = (((e0 + e1) + e2) + 4.0 * f64::EPSILON * abs_sum) * (1.0 + 32.0 * f64::EPSILON)
        + 16.0 * f64::MIN_POSITIVE;
    (bound.is_finite() && s.abs() > bound).then(|| Sign::of(s))
}

/// Which side of `plane` holds `p`; `Positive` is the side its normal points to.
pub(crate) fn side(p: &Pt, plane: &Plane) -> Sign {
    match p {
        Pt::E(q) => side_of_plane(*q, plane.c[0], plane.c[1], plane.c[2]),
        Pt::H(h) => {
            let dx = [
                h.approx[0] - plane.c[0][0],
                h.approx[1] - plane.c[0][1],
                h.approx[2] - plane.c[0][2],
            ];
            let edx = [
                h.err[0] + f64::EPSILON * dx[0].abs(),
                h.err[1] + f64::EPSILON * dx[1].abs(),
                h.err[2] + f64::EPSILON * dx[2].abs(),
            ];
            if let Some(s) = dot3_filter(plane.n_f64, plane.n_err, dx, edx) {
                return s;
            }
            dot(&plane.n, &h.x).diff(&plane.d.product(&h.w)).sign()
        }
    }
}

/// `q - p` scaled by the positive weights of both points.
pub(crate) fn direction(p: &Pt, q: &Pt) -> V3 {
    [0, 1, 2].map(|k| q.num(k).product(&p.den()).diff(&p.num(k).product(&q.den())))
}

/// Sign of the determinant of the rows `d, a, b`.
pub(crate) fn det3(d: &V3, a: &V3, b: &V3) -> Sign {
    let mut vd = [0.0; 3];
    let mut ed = [0.0; 3];
    let mut va = [0.0; 3];
    let mut ea = [0.0; 3];
    let mut vb = [0.0; 3];
    let mut eb = [0.0; 3];
    for k in 0..3 {
        (vd[k], ed[k]) = exp_approx_err(&d[k]);
        (va[k], ea[k]) = exp_approx_err(&a[k]);
        (vb[k], eb[k]) = exp_approx_err(&b[k]);
    }
    let mut vc = [0.0; 3];
    let mut ec = [0.0; 3];
    for k in 0..3 {
        let (i, j) = kept_axes(k);
        let p1 = va[i] * vb[j];
        let p2 = va[j] * vb[i];
        let c = p1 - p2;
        let e1 = va[i].abs() * eb[j] + vb[j].abs() * ea[i] + ea[i] * eb[j];
        let e2 = va[j].abs() * eb[i] + vb[i].abs() * ea[j] + ea[j] * eb[i];
        vc[k] = c;
        ec[k] = ((e1 + e2) + f64::EPSILON * (p1.abs() + p2.abs() + c.abs()))
            * (1.0 + 32.0 * f64::EPSILON)
            + 12.0 * f64::MIN_POSITIVE;
    }
    if let Some(s) = dot3_filter(vd, ed, vc, ec) {
        return s;
    }
    dot(d, &cross(a, b)).sign()
}

/// Sign of `a . b`.
pub(crate) fn dot3(a: &V3, b: &V3) -> Sign {
    let mut va = [0.0; 3];
    let mut ea = [0.0; 3];
    let mut vb = [0.0; 3];
    let mut eb = [0.0; 3];
    for k in 0..3 {
        (va[k], ea[k]) = exp_approx_err(&a[k]);
        (vb[k], eb[k]) = exp_approx_err(&b[k]);
    }
    if let Some(s) = dot3_filter(va, ea, vb, eb) {
        return s;
    }
    dot(a, b).sign()
}

#[inline]
fn plane_z_approx_err(px: f64, epx: f64, py: f64, epy: f64, pl: &Plane) -> (f64, f64) {
    let n2 = pl.n_f64[2];
    let en2 = pl.n_err[2];
    if !n2.is_finite() || !en2.is_finite() || n2.abs() <= en2 {
        return (0.0, f64::INFINITY);
    }
    let n2_lo = (n2.abs() - en2).next_down();
    if n2_lo <= 0.0 {
        return (0.0, f64::INFINITY);
    }
    let dx = px - pl.c[0][0];
    let dy = py - pl.c[0][1];
    let edx = epx + f64::EPSILON * dx.abs();
    let edy = epy + f64::EPSILON * dy.abs();
    let p0 = pl.n_f64[0] * dx;
    let p1 = pl.n_f64[1] * dy;
    let num = -(p0 + p1);
    let e0 = pl.n_f64[0].abs() * edx + dx.abs() * pl.n_err[0] + pl.n_err[0] * edx;
    let e1 = pl.n_f64[1].abs() * edy + dy.abs() * pl.n_err[1] + pl.n_err[1] * edy;
    let num_err = ((e0 + e1) + 4.0 * f64::EPSILON * (p0.abs() + p1.abs()))
        * (1.0 + 32.0 * f64::EPSILON)
        + 12.0 * f64::MIN_POSITIVE;
    let dz = num / n2;
    let dz_abs_hi = dz.abs() * (1.0 + 4.0 * f64::EPSILON) + f64::MIN_POSITIVE;
    let dz_err = (f64::EPSILON * dz.abs() + (num_err + dz_abs_hi * en2) / n2_lo)
        * (1.0 + 32.0 * f64::EPSILON)
        + 8.0 * f64::MIN_POSITIVE;
    let z = pl.c[0][2] + dz;
    let z_err = dz_err + f64::EPSILON * z.abs();
    if z.is_finite() && z_err.is_finite() {
        (z, z_err)
    } else {
        (0.0, f64::INFINITY)
    }
}

/// Sign of `z_top(x, y) - z_bottom(x, y)` at the plan position of `p`, for
/// two non-vertical planes.
pub(crate) fn height_diff_sign(p: &Pt, top: &Plane, bottom: &Plane) -> Sign {
    let (px, epx) = p.approx_err(0);
    let (py, epy) = p.approx_err(1);
    let (zt, et) = plane_z_approx_err(px, epx, py, epy, top);
    let (zb, eb) = plane_z_approx_err(px, epx, py, epy, bottom);
    let diff = zt - zb;
    let e = et + eb;
    let margin = e + 4.0 * f64::EPSILON * (e + diff.abs());
    if margin.is_finite() && diff.abs() > margin {
        return Sign::of(diff);
    }
    let (x, y, w) = (p.num(0), p.num(1), p.den());
    let scaled = |pl: &Plane| {
        pl.d.product(&w)
            .diff(&pl.n[0].product(&x))
            .diff(&pl.n[1].product(&y))
    };
    let s = scaled(top)
        .product(&bottom.n[2])
        .diff(&scaled(bottom).product(&top.n[2]))
        .sign();
    s.times(top.n[2].sign()).times(bottom.n[2].sign())
}

#[derive(Clone, Copy)]
struct Dd {
    hi: f64,
    lo: f64,
}

#[inline]
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bv = s - a;
    let av = s - bv;
    Dd {
        hi: s,
        lo: (a - av) + (b - bv),
    }
}

#[inline]
fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    Dd {
        hi: p,
        lo: a.mul_add(b, -p),
    }
}

#[inline]
fn dd_add(a: Dd, b: Dd) -> Dd {
    let s = two_sum(a.hi, b.hi);
    let t = two_sum(a.lo, b.lo);
    let c = two_sum(s.lo, t.hi);
    let v = two_sum(s.hi, c.hi);
    two_sum(v.hi, (v.lo + c.lo) + t.lo)
}

#[inline]
fn dd_mul_f64(a: Dd, b: f64) -> Dd {
    let p = two_prod(a.hi, b);
    let s = two_sum(p.lo, a.lo * b);
    let v = two_sum(p.hi, s.hi);
    two_sum(v.hi, v.lo + s.lo)
}

#[inline]
fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = two_prod(a.hi, b.hi);
    let c = a.hi.mul_add(b.lo, a.lo * b.hi);
    let s = two_sum(p.lo, c);
    let v = two_sum(p.hi, s.hi);
    two_sum(v.hi, v.lo + s.lo)
}

#[inline]
fn dd_div(n: Dd, d: Dd) -> Dd {
    let q1 = n.hi / d.hi;
    let q1d = dd_mul_f64(d, q1);
    let r1 = dd_add(
        n,
        Dd {
            hi: -q1d.hi,
            lo: -q1d.lo,
        },
    );
    let q2 = r1.hi / d.hi;
    let q2d = dd_mul_f64(d, q2);
    let r2 = dd_add(
        r1,
        Dd {
            hi: -q2d.hi,
            lo: -q2d.lo,
        },
    );
    let q3 = r2.hi / d.hi;
    let s = two_sum(q1, q2);
    two_sum(s.hi, s.lo + q3)
}

const LO250_BITS: u64 = (1023 - 250) << 52;
const HI250_BITS: u64 = (1023 + 250) << 52;
const RANGE250_BITS: u64 = HI250_BITS - LO250_BITS;

#[inline]
fn in_250_range(x: f64) -> bool {
    let ax = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    (ax == 0) | (ax.wrapping_sub(LO250_BITS) <= RANGE250_BITS)
}

#[inline]
fn point_in_250_range(p: [f64; 3]) -> bool {
    in_250_range(p[0]) & in_250_range(p[1]) & in_250_range(p[2])
}

/// Exact nearest `f64` coordinates of the crossing of segment `a b` with the
/// plane `(p - origin) . normal = 0`, where `a` and `b` lie strictly on
/// opposite sides. Uses a double-double filter with conservative error bounds
/// to certify the unique nearest `f64` directly, falling back to
/// `Pt::plane_cross(...).to_f64()` only near halfway ties or extreme scales.
pub(crate) fn plane_cross_to_f64(
    a: [f64; 3],
    b: [f64; 3],
    origin: [f64; 3],
    normal: [f64; 3],
) -> [f64; 3] {
    if point_in_250_range(a)
        & point_in_250_range(b)
        & point_in_250_range(origin)
        & point_in_250_range(normal)
    {
        const DD_ERR: f64 = 1e-28;
        let pn0 = dd_mul_f64(two_sum(origin[0], -a[0]), normal[0]);
        let pn1 = dd_mul_f64(two_sum(origin[1], -a[1]), normal[1]);
        let pn2 = dd_mul_f64(two_sum(origin[2], -a[2]), normal[2]);
        let n_val = dd_add(dd_add(pn0, pn1), pn2);
        let m_n = (pn0.hi.abs() + pn1.hi.abs()) + pn2.hi.abs();
        let e_n = DD_ERR * m_n;

        let pd0 = dd_mul_f64(two_sum(b[0], -a[0]), normal[0]);
        let pd1 = dd_mul_f64(two_sum(b[1], -a[1]), normal[1]);
        let pd2 = dd_mul_f64(two_sum(b[2], -a[2]), normal[2]);
        let d_val = dd_add(dd_add(pd0, pd1), pd2);
        let m_d = (pd0.hi.abs() + pd1.hi.abs()) + pd2.hi.abs();
        let e_d = DD_ERR * m_d;

        let d_abs = d_val.hi.abs();
        if d_abs > 1e-10 * m_d && d_abs > 1e-200 {
            let t = dd_div(n_val, d_val);
            let e_t = (e_n + 1.01 * e_d) / (d_abs - e_d) + DD_ERR;
            if e_t.is_finite() && t.hi.is_finite() && t.lo.is_finite() {
                let single_axis = match (normal[0] != 0.0, normal[1] != 0.0, normal[2] != 0.0) {
                    (true, false, false) => Some(0),
                    (false, true, false) => Some(1),
                    (false, false, true) => Some(2),
                    _ => None,
                };
                let mut out = [0.0; 3];
                let mut all_ok = true;
                for k in 0..3 {
                    if Some(k) == single_axis {
                        out[k] = origin[k] + 0.0;
                        continue;
                    }
                    if a[k] == b[k] {
                        out[k] = a[k] + 0.0;
                        continue;
                    }
                    let dk = two_sum(b[k], -a[k]);
                    let step = dd_mul(t, dk);
                    let res = dd_add(Dd { hi: a[k], lo: 0.0 }, step);
                    let e_k = (e_t * dk.hi.abs()
                        + DD_ERR * (a[k].abs() + step.hi.abs() + dk.hi.abs()))
                        * 2.0;
                    if res.hi.is_finite()
                        && res.lo.is_finite()
                        && e_k.is_finite()
                        && res.hi.abs() >= 1e-250
                    {
                        let half_up = 0.5 * (res.hi.next_up() - res.hi);
                        let half_down = 0.5 * (res.hi - res.hi.next_down());
                        if (res.lo + e_k).next_up() < half_up
                            && (res.lo - e_k).next_down() > -half_down
                        {
                            out[k] = res.hi + 0.0;
                            continue;
                        }
                    }
                    all_ok = false;
                    break;
                }
                if all_ok {
                    return out;
                }
            }
        }
    }
    Pt::plane_cross(a, b, origin, normal).to_f64()
}

pub(crate) use wireframes_core::exact::plane_side;

/// `normal` scaled by a power of two so that its largest component lies
/// near 1, when that scaling is exact; else `normal` unchanged. Side tests
/// and plane crossings do not change, and their expansions keep the `f64` form.
pub(crate) fn unit_scale(normal: [f64; 3]) -> [f64; 3] {
    let big = normal.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if big == 0.0 {
        return normal;
    }
    let k = -split_f64(big).2 - 52;
    let scale = |x: f64, k: i32| {
        let (half, rest) = (k / 2, k - k / 2);
        x * 2f64.powi(half) * 2f64.powi(rest)
    };
    let n = normal.map(|x| scale(x, k));
    if (0..3).all(|i| n[i].is_finite() && scale(n[i], -k) == normal[i]) {
        n
    } else {
        normal
    }
}

/// The exact coordinates of `p` as rationals, for tests.
#[cfg(test)]
pub(crate) fn rational(p: &Pt) -> [num_rational::BigRational; 3] {
    use num_bigint::BigInt;
    use num_rational::BigRational as Q;
    let val = |e: &Expansion| {
        let (neg, mag, exp) = e.to_dyadic();
        let n = mag
            .iter()
            .rev()
            .fold(BigInt::from(0), |acc, &l| (acc << 64) + BigInt::from(l));
        let v = Q::from_integer(if neg { -n } else { n });
        v * Q::from_integer(BigInt::from(2)).pow(i32::try_from(exp).expect("fits"))
    };
    match p {
        Pt::E(v) => v.map(|x| Q::from_float(x).expect("finite")),
        Pt::H(h) => {
            let w = val(&h.w);
            [0, 1, 2].map(|k| val(&h.x[k]) / &w)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use proptest::prelude::*;

    type Q = BigRational;

    fn q(x: f64) -> Q {
        Q::from_float(x).expect("finite")
    }

    fn qz() -> Q {
        Q::from_integer(BigInt::from(0))
    }

    fn val(e: &Expansion) -> Q {
        let (neg, mag, exp) = e.to_dyadic();
        let n = mag
            .iter()
            .rev()
            .fold(BigInt::from(0), |acc, &l| (acc << 64) + BigInt::from(l));
        let v = Q::from_integer(if neg { -n } else { n });
        v * Q::from_integer(BigInt::from(2)).pow(i32::try_from(exp).expect("fits"))
    }

    fn sgn(x: &Q) -> Sign {
        match x.cmp(&qz()) {
            Ordering::Equal => Sign::Zero,
            Ordering::Greater => Sign::Positive,
            Ordering::Less => Sign::Negative,
        }
    }

    fn abs(x: Q) -> Q {
        if x < qz() { -x } else { x }
    }

    fn exact(p: &Pt) -> [Q; 3] {
        match p {
            Pt::E(v) => v.map(q),
            Pt::H(h) => {
                let w = val(&h.w);
                [0, 1, 2].map(|k| val(&h.x[k]) / &w)
            }
        }
    }

    fn nearest(x: &Q) -> f64 {
        let guess = {
            let n: f64 = x.numer().to_string().parse().unwrap_or(0.0);
            let d: f64 = x.denom().to_string().parse().unwrap_or(1.0);
            n / d
        };
        let mut best = guess;
        let mut c = guess;
        for _ in 0..8 {
            c = c.next_down();
        }
        for _ in 0..17 {
            let (db, dc) = (abs(q(best) - x), abs(q(c) - x));
            if dc < db || (dc == db && c.to_bits() & 1 == 0) {
                best = c;
            }
            c = c.next_up();
        }
        best
    }

    fn coord() -> impl Strategy<Value = f64> {
        prop_oneof![
            (-8i32..8).prop_map(|i| i as f64 * 0.5),
            -1e3..1e3f64,
            (-4i32..4, -3i32..3).prop_map(|(i, u)| i as f64 + u as f64 * f64::EPSILON),
        ]
    }

    fn point() -> impl Strategy<Value = [f64; 3]> {
        proptest::array::uniform3(coord())
    }

    fn any_pt() -> impl Strategy<Value = Pt> {
        prop_oneof![
            point().prop_map(Pt::E),
            (point(), point(), point(), point(), point()).prop_filter_map(
                "parallel",
                |(p, q, a, b, c)| {
                    let pl = Plane::new([a, b, c]);
                    let probe = Pt::lpi_checked(p, q, &pl)?;
                    Some(probe)
                }
            ),
        ]
    }

    impl Pt {
        fn lpi_checked(p: [f64; 3], q: [f64; 3], plane: &Plane) -> Option<Pt> {
            let d = (0..3).fold(Expansion::zero(), |acc, k| {
                acc.sum(&plane.n[k].product(&Expansion::diff_f64(q[k], p[k])))
            });
            (d.sign() != Sign::Zero).then(|| Pt::lpi(p, q, plane))
        }
    }

    #[test]
    fn expansion_ops_are_exact() {
        let a = Expansion::from_f64(1e30)
            .sum(&Expansion::from_f64(1.0))
            .sum(&Expansion::from_f64(1e-30));
        let b = Expansion::diff_f64(3.0, 1e-20);
        assert_eq!(
            val(&a.product(&b)),
            (q(1e30) + q(1.0) + q(1e-30)) * (q(3.0) - q(1e-20))
        );
        assert_eq!(a.diff(&a).sign(), Sign::Zero);
        assert!(
            a.product(&b)
                .components()
                .expect("fast components")
                .windows(2)
                .all(|w| w[0].abs() < w[1].abs())
        );
    }

    #[test]
    fn plane_side_survives_underflow_and_overflow() {
        let o = [0.0; 3];
        assert_eq!(
            plane_side([-1e-200, 0.0, 0.0], o, [1e-200, 0.0, 0.0]),
            Sign::Negative
        );
        assert_eq!(
            plane_side([0.0, 1e-200, 0.0], o, [1.0, 1e-300, 0.0]),
            Sign::Positive
        );
        assert_eq!(
            plane_side([1e300, -1e300, 0.0], o, [1e10, 1e10, 0.0]),
            Sign::Zero
        );
        assert_eq!(
            plane_side([1e300, -1e300, 5e-324], o, [1e10, 1e10, 1.0]),
            Sign::Positive
        );
        assert_eq!(
            unit_scale([1e-200, 0.0, -3e-201])[0],
            1e-200 * 2f64.powi(665)
        );
        assert_eq!(unit_scale([5e-324, 0.0, 0.0]), [2f64.powi(-52), 0.0, 0.0]);
    }

    #[test]
    fn lpi_of_axis_line_and_plane_is_exact() {
        let pl = Plane::new([
            [0.0, 0.0, 1.0 / 3.0],
            [1.0, 0.0, 1.0 / 3.0],
            [0.0, 1.0, 1.0 / 3.0],
        ]);
        let p = Pt::lpi([0.25, 0.5, -1.0], [0.25, 0.5, 2.0], &pl);
        assert_eq!(p.to_f64(), [0.25, 0.5, 1.0 / 3.0]);
        assert_eq!(side(&p, &pl), Sign::Zero);
    }

    proptest! {
        #[test]
        fn xp_matches_rationals(a in -1e30..1e30f64, b in -1e3..1e3f64, c in -1e-3..1e-3f64, d in -1e10..1e10f64) {
            let x = Expansion::from_f64(a).sum(&Expansion::from_f64(b)).sum(&Expansion::from_f64(c));
            let y = Expansion::diff_f64(d, b);
            prop_assert_eq!(val(&x.product(&y)), (q(a) + q(b) + q(c)) * (q(d) - q(b)));
            prop_assert_eq!(val(&x.scale(d)), (q(a) + q(b) + q(c)) * q(d));
            prop_assert_eq!(val(&x.diff(&y)), q(a) + q(b) + q(c) - (q(d) - q(b)));
        }

        #[test]
        fn predicates_match_rationals(a in any_pt(), b in any_pt(), c in any_pt(), drop in 0usize..3) {
            let (x, y, z) = (exact(&a), exact(&b), exact(&c));
            let (i, j) = kept_axes(drop);
            let det = (&y[i] - &x[i]) * (&z[j] - &x[j]) - (&y[j] - &x[j]) * (&z[i] - &x[i]);
            prop_assert_eq!(orient2d(&a, &b, &c, drop), sgn(&det));
            prop_assert_eq!(cmp_axis(&a, &b, drop), x[drop].cmp(&y[drop]));
            prop_assert_eq!(cmp_lex(&a, &a), Ordering::Equal);
        }

        #[test]
        fn side_and_on_plane_match_rationals(p in any_pt(), t in proptest::array::uniform3(point()), u in coord(), v in coord()) {
            let pl = Plane::new(t);
            let qv = t.map(|c| c.map(q));
            let e1: Vec<Q> = (0..3).map(|k| &qv[1][k] - &qv[0][k]).collect();
            let e2: Vec<Q> = (0..3).map(|k| &qv[2][k] - &qv[0][k]).collect();
            let n = [
                &e1[1] * &e2[2] - &e1[2] * &e2[1],
                &e1[2] * &e2[0] - &e1[0] * &e2[2],
                &e1[0] * &e2[1] - &e1[1] * &e2[0],
            ];
            let x = exact(&p);
            let s = (0..3).fold(qz(), |acc, k| acc + &n[k] * (&x[k] - &qv[0][k]));
            prop_assert_eq!(side(&p, &pl), sgn(&s));
            for drop in 0..3 {
                if pl.normal_sign(drop) != Sign::Zero {
                    let h = Pt::on_plane(&pl, drop, u, v);
                    prop_assert_eq!(side(&h, &pl), Sign::Zero);
                    let (i, j) = kept_axes(drop);
                    let hx = exact(&h);
                    prop_assert_eq!(&hx[i], &q(u));
                    prop_assert_eq!(&hx[j], &q(v));
                }
            }
        }

        #[test]
        fn to_f64_rounds_to_nearest(p in any_pt()) {
            let x = exact(&p);
            let r = p.to_f64();
            for k in 0..3 {
                prop_assert_eq!(r[k], nearest(&x[k]));
            }
        }

        #[test]
        fn plane_side_matches_rationals_at_any_scale(
            v in proptest::array::uniform9((-4i64..5, -1074i32..1020)),
        ) {
            let x: Vec<f64> = v.iter().map(|&(m, e)| m as f64 * 2f64.powi(e / 2) * 2f64.powi(e - e / 2)).collect();
            prop_assume!(x.iter().all(|c| c.is_finite()));
            let (p, o, n) = ([x[0], x[1], x[2]], [x[3], x[4], x[5]], [x[6], x[7], x[8]]);
            let s = (0..3).fold(qz(), |acc, k| acc + q(n[k]) * (q(p[k]) - q(o[k])));
            prop_assert_eq!(plane_side(p, o, n), sgn(&s));
            let u = unit_scale(n);
            prop_assert_eq!(plane_side(p, o, u), sgn(&s));
            for k in 0..3 {
                prop_assert_eq!(sgn(&q(u[k])), sgn(&q(n[k])));
            }
        }

        #[test]
        fn predicates_match_rationals_at_any_scale(
            v in proptest::array::uniform5(proptest::array::uniform3(-8i32..9)),
            w in proptest::array::uniform3(proptest::array::uniform3(-8i32..9)),
            k in -1070i32..1000,
            drop in 0usize..3,
        ) {
            let s = |p: [i32; 3]| p.map(|c| f64::from(c) * 2f64.powi(k / 2) * 2f64.powi(k - k / 2));
            let pl = Plane::new([s(v[2]), s(v[3]), s(v[4])]);
            let Some(a) = Pt::lpi_checked(s(v[0]), s(v[1]), &pl) else { return Ok(()); };
            let ox = [1.0, 0.0, 0.0];
            if plane_side(s(w[0]), s(w[2]), ox).times(plane_side(s(w[1]), s(w[2]), ox)) != Sign::Negative {
                return Ok(());
            }
            let b = Pt::plane_cross(s(w[0]), s(w[1]), s(w[2]), ox);
            let c = Pt::E(s(w[2]));
            let (x, y, z) = (exact(&a), exact(&b), exact(&c));
            let (i, j) = kept_axes(drop);
            let det = (&y[i] - &x[i]) * (&z[j] - &x[j]) - (&y[j] - &x[j]) * (&z[i] - &x[i]);
            prop_assert_eq!(orient2d(&a, &b, &c, drop), sgn(&det));
            prop_assert_eq!(cmp_axis(&a, &b, drop), x[drop].cmp(&y[drop]));
            prop_assert_eq!(side(&b, &pl), {
                let qv = [v[2], v[3], v[4]].map(|p| s(p).map(q));
                let e1: Vec<Q> = (0..3).map(|k| &qv[1][k] - &qv[0][k]).collect();
                let e2: Vec<Q> = (0..3).map(|k| &qv[2][k] - &qv[0][k]).collect();
                let n = [
                    &e1[1] * &e2[2] - &e1[2] * &e2[1],
                    &e1[2] * &e2[0] - &e1[0] * &e2[2],
                    &e1[0] * &e2[1] - &e1[1] * &e2[0],
                ];
                sgn(&(0..3).fold(qz(), |acc, k| acc + &n[k] * (&y[k] - &qv[0][k])))
            });
            for k in 0..3 {
                let r = a.to_f64()[k];
                prop_assert!(q(r.next_down()) < x[k] && x[k] < q(r.next_up()));
            }
        }

        #[test]
        fn plane_cross_lies_on_plane(a in point(), b in point(), o in point(), n in proptest::array::uniform3(-4.0..4.0f64)) {
            let (sa, sb) = (plane_side(a, o, n), plane_side(b, o, n));
            prop_assume!(sa.times(sb) == Sign::Negative);
            let pt = Pt::plane_cross(a, b, o, n);
            let x = exact(&pt);
            let s = (0..3).fold(qz(), |acc, k| acc + q(n[k]) * (&x[k] - q(o[k])));
            prop_assert_eq!(s, qz());
            let fast = plane_cross_to_f64(a, b, o, n);
            let slow = pt.to_f64();
            for k in 0..3 {
                prop_assert_eq!(fast[k].to_bits(), slow[k].to_bits());
            }
        }
    }
}
