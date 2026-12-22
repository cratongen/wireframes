//! Exact orientation predicates. Each returns an `f64` whose sign is exact;
//! its magnitude only approximates the determinant.

use robust::{Coord, Coord3D};

use crate::exact;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Sign {
    Negative,
    Zero,
    Positive,
}

impl Sign {
    #[inline]
    pub fn of(x: f64) -> Sign {
        if x > 0.0 {
            Sign::Positive
        } else if x < 0.0 {
            Sign::Negative
        } else {
            Sign::Zero
        }
    }

    #[inline]
    pub fn to_i8(self) -> i8 {
        match self {
            Sign::Negative => -1,
            Sign::Zero => 0,
            Sign::Positive => 1,
        }
    }

    #[inline]
    pub fn flip(self) -> Sign {
        match self {
            Sign::Negative => Sign::Positive,
            Sign::Zero => Sign::Zero,
            Sign::Positive => Sign::Negative,
        }
    }

    #[inline]
    pub fn times(self, o: Sign) -> Sign {
        match (self, o) {
            (Sign::Zero, _) | (_, Sign::Zero) => Sign::Zero,
            (Sign::Positive, Sign::Positive) | (Sign::Negative, Sign::Negative) => Sign::Positive,
            _ => Sign::Negative,
        }
    }

    #[inline]
    pub fn to_ordering(self) -> std::cmp::Ordering {
        match self {
            Sign::Negative => std::cmp::Ordering::Less,
            Sign::Zero => std::cmp::Ordering::Equal,
            Sign::Positive => std::cmp::Ordering::Greater,
        }
    }
}

#[inline]
fn c2(p: [f64; 2]) -> Coord<f64> {
    Coord { x: p[0], y: p[1] }
}

#[inline]
fn c3(p: [f64; 3]) -> Coord3D<f64> {
    Coord3D {
        x: p[0],
        y: p[1],
        z: p[2],
    }
}

const LO_BITS: u64 = (1023 - 120) << 52;
const HI_BITS: u64 = (1023 + 120) << 52;
const RANGE_BITS: u64 = HI_BITS - LO_BITS;

/// Branchless check that `x == 0.0` or `|x| in [2^-120, 2^120]`, where every
/// exact intermediate of `robust` (up to degree 5) stays a normal `f64`.
#[inline]
fn in_robust_range_f64(x: f64) -> bool {
    let ax = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    (ax == 0) | (ax.wrapping_sub(LO_BITS) <= RANGE_BITS)
}

#[inline]
fn point2_in_robust_range(p: [f64; 2]) -> bool {
    in_robust_range_f64(p[0]) & in_robust_range_f64(p[1])
}

/// Whether all coordinates of `p` are zero or in `[2^-120, 2^120]`.
#[inline]
pub fn point_in_robust_range(p: [f64; 3]) -> bool {
    in_robust_range_f64(p[0]) & in_robust_range_f64(p[1]) & in_robust_range_f64(p[2])
}

/// Whether every coordinate of every vertex is zero or in `[2^-120, 2^120]`.
pub fn coords_in_robust_range(verts: &[[f64; 3]]) -> bool {
    verts.iter().all(|&p| point_in_robust_range(p))
}

/// Fast `orient2d` assuming all coordinates satisfy [`point_in_robust_range`].
#[inline]
pub fn orient2d_robust(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    debug_assert!(
        point2_in_robust_range(a) && point2_in_robust_range(b) && point2_in_robust_range(c)
    );
    robust::orient2d(c2(a), c2(b), c2(c))
}

/// Fast `orient3d` assuming all coordinates satisfy [`point_in_robust_range`].
#[inline]
pub fn orient3d_robust(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    debug_assert!(
        point_in_robust_range(a)
            && point_in_robust_range(b)
            && point_in_robust_range(c)
            && point_in_robust_range(d)
    );
    robust::orient3d(c3(a), c3(b), c3(c), c3(d))
}

/// Positive when `c` is left of `a -> b` (counter-clockwise).
#[inline]
pub fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    if point2_in_robust_range(a) & point2_in_robust_range(b) & point2_in_robust_range(c) {
        robust::orient2d(c2(a), c2(b), c2(c))
    } else {
        exact::orient2d_any(a, b, c)
    }
}

/// `robust` convention: positive when `d` lies below the plane through `a, b, c`
/// that winds counter-clockwise seen from above, i.e. on the side opposite to the
/// normal `(b - a) x (c - a)`. Prefer [`side_of_plane`].
#[inline]
pub fn orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    if point_in_robust_range(a)
        & point_in_robust_range(b)
        & point_in_robust_range(c)
        & point_in_robust_range(d)
    {
        robust::orient3d(c3(a), c3(b), c3(c), c3(d))
    } else {
        exact::orient3d_any(a, b, c, d)
    }
}

/// Positive when `d` is inside the circle through counter-clockwise `a, b, c`.
#[inline]
pub fn incircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    if point2_in_robust_range(a)
        & point2_in_robust_range(b)
        & point2_in_robust_range(c)
        & point2_in_robust_range(d)
    {
        robust::incircle(c2(a), c2(b), c2(c), c2(d))
    } else {
        exact::incircle_any(a, b, c, d)
    }
}

/// Positive when `e` is inside the sphere through `a, b, c, d` (`orient3d(a, b, c, d) > 0`).
#[inline]
pub fn insphere(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], e: [f64; 3]) -> f64 {
    if point_in_robust_range(a)
        & point_in_robust_range(b)
        & point_in_robust_range(c)
        & point_in_robust_range(d)
        & point_in_robust_range(e)
    {
        robust::insphere(c3(a), c3(b), c3(c), c3(d), c3(e))
    } else {
        exact::insphere_any([a, b, c, d], e)
    }
}

/// The two axes kept when dropping `drop`, in cyclic order, so that the 2D
/// orientation of a projected triangle has the sign of its normal's `drop` component.
#[inline]
pub fn kept_axes(drop: usize) -> (usize, usize) {
    match drop {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    }
}

/// `orient2d` of the projection dropping axis `drop`; its sign is the sign of
/// component `drop` of `(b - a) x (c - a)`.
#[inline]
pub fn orient2d_axis(a: [f64; 3], b: [f64; 3], c: [f64; 3], drop: usize) -> f64 {
    let (i, j) = kept_axes(drop);
    orient2d([a[i], a[j]], [b[i], b[j]], [c[i], c[j]])
}

/// Which side of the plane through `a, b, c` holds `p`; `Positive` is the side
/// the normal `(b - a) x (c - a)` points to.
#[inline]
pub fn side_of_plane(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Sign {
    Sign::of(orient3d(a, b, c, p)).flip()
}

/// Rigorous `f64` error bound for `(b - a) x (c - a)` components when inputs are
/// in `[2^-120, 2^120]` (no underflow/overflow possible). Error <= `5u * (|p1| + |p2|)`
/// < `8u * (|p1| + |p2|)` = `4 * f64::EPSILON * (|p1| + |p2|)`.
const CROSS_ERR_BOUND: f64 = 4.0 * f64::EPSILON;

/// Whether the three points lie on one line (or coincide).
#[inline]
pub fn collinear3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    if point_in_robust_range(a) & point_in_robust_range(b) & point_in_robust_range(c) {
        let ba = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ca = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let p01 = ba[1] * ca[2];
        let p02 = ba[2] * ca[1];
        if (p01 - p02).abs() > CROSS_ERR_BOUND * (p01.abs() + p02.abs()) {
            return false;
        }
        let p11 = ba[2] * ca[0];
        let p12 = ba[0] * ca[2];
        if (p11 - p12).abs() > CROSS_ERR_BOUND * (p11.abs() + p12.abs()) {
            return false;
        }
        let p21 = ba[0] * ca[1];
        let p22 = ba[1] * ca[0];
        if (p21 - p22).abs() > CROSS_ERR_BOUND * (p21.abs() + p22.abs()) {
            return false;
        }
    }
    (0..3).all(|k| orient2d_axis(a, b, c, k) == 0.0)
}

/// An axis whose projection keeps the non-degenerate triangle `t` non-degenerate,
/// preferring the largest normal component; `None` when `t` is degenerate.
#[inline]
pub fn projection_axis(t: [[f64; 3]; 3]) -> Option<usize> {
    let [a, b, c] = t;
    if point_in_robust_range(a) & point_in_robust_range(b) & point_in_robust_range(c) {
        let ba = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ca = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let p = [
            (ba[1] * ca[2], ba[2] * ca[1]),
            (ba[2] * ca[0], ba[0] * ca[2]),
            (ba[0] * ca[1], ba[1] * ca[0]),
        ];
        let mag = [
            (p[0].0 - p[0].1).abs(),
            (p[1].0 - p[1].1).abs(),
            (p[2].0 - p[2].1).abs(),
        ];
        let err = [
            CROSS_ERR_BOUND * (p[0].0.abs() + p[0].1.abs()),
            CROSS_ERR_BOUND * (p[1].0.abs() + p[1].1.abs()),
            CROSS_ERR_BOUND * (p[2].0.abs() + p[2].1.abs()),
        ];
        let mut best = 0usize;
        if mag[1] > mag[best] {
            best = 1;
        }
        if mag[2] > mag[best] {
            best = 2;
        }
        if mag[best] > err[best] {
            let best_lo = mag[best] - err[best];
            let (o1, o2) = kept_axes(best);
            if best_lo > mag[o1] + err[o1] && best_lo > mag[o2] + err[o2] {
                return Some(best);
            }
        }
    }
    let o = [0, 1, 2].map(|k| orient2d_axis(a, b, c, k));
    let best = (0..3).max_by(|&i, &j| o[i].abs().total_cmp(&o[j].abs()).then(j.cmp(&i)))?;
    (o[best] != 0.0).then_some(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::{self, qv};
    use proptest::prelude::*;

    fn side_oracle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Sign {
        oracle::side(&qv(p), &qv(a), &qv(b), &qv(c))
    }

    fn orient2d_oracle(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Sign {
        oracle::orient2d(a, b, c)
    }

    use crate::oracle::near_degenerate;

    #[test]
    fn side_of_plane_follows_the_normal() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert_eq!(side_of_plane([0.0, 0.0, 1.0], a, b, c), Sign::Positive);
        assert_eq!(side_of_plane([0.0, 0.0, -1.0], a, b, c), Sign::Negative);
        assert_eq!(side_of_plane([5.0, 5.0, 0.0], a, b, c), Sign::Zero);
        assert!(orient2d([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]) > 0.0);
    }

    #[test]
    fn projection_signs_match_normal_components() {
        let t = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [0.0, 1.0, 2.0]];
        let n = [-0.5, -2.0, 1.0];
        for k in 0..3 {
            assert_eq!(Sign::of(orient2d_axis(t[0], t[1], t[2], k)), Sign::of(n[k]));
        }
        assert_eq!(projection_axis(t), Some(1));
        assert!(collinear3([0.0; 3], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0]));
        assert_eq!(
            projection_axis([[0.0; 3], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]),
            None
        );
    }

    proptest! {
        #[test]
        fn side_of_plane_agrees_with_rational_oracle(
            p in near_degenerate(), a in near_degenerate(), b in near_degenerate(), c in near_degenerate()
        ) {
            prop_assert_eq!(side_of_plane(p, a, b, c), side_oracle(p, a, b, c));
        }

        #[test]
        fn orient2d_agrees_with_rational_oracle(a in near_degenerate(), b in near_degenerate(), c in near_degenerate()) {
            let p = |x: [f64; 3]| [x[0], x[1]];
            prop_assert_eq!(Sign::of(orient2d(p(a), p(b), p(c))), orient2d_oracle(p(a), p(b), p(c)));
        }

        #[test]
        fn random_side_of_plane_agrees(
            p in proptest::array::uniform3(-1e6..1e6f64), a in proptest::array::uniform3(-1e6..1e6f64),
            b in proptest::array::uniform3(-1e6..1e6f64), c in proptest::array::uniform3(-1e6..1e6f64)
        ) {
            prop_assert_eq!(side_of_plane(p, a, b, c), side_oracle(p, a, b, c));
        }
    }
}
