//! Flat 4-wide bounding volume hierarchy (BVH4) built via binned SAH.
//! Box tests use floating comparisons and only prune; callers make every final
//! decision with exact predicates.

use std::ops::ControlFlow;

use rayon::prelude::*;

use crate::Aabb;

const LEAF: usize = 4;
const BINS: usize = 16;
const PAR_BUILD_THRESHOLD: usize = 2048;
const PAR_PAIRS_THRESHOLD: usize = 8192;
const PAR_TARGET_TASKS: usize = 128;
const STACK_CAP: usize = 64;
const DUAL_STACK_CAP: usize = 256;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
struct Node4 {
    min_x: [f64; 4],
    min_y: [f64; 4],
    min_z: [f64; 4],
    max_x: [f64; 4],
    max_y: [f64; 4],
    max_z: [f64; 4],
    /// Internal child (`leaf_len[k] == 0`): index into `Bvh::nodes`.
    /// Leaf child (`leaf_len[k] > 0`): start index into `Bvh::leaf_items`.
    children: [u32; 4],
    leaf_len: [u8; 4],
    valid_mask: u8,
    n_children: u8,
    _pad: [u8; 2],
}

impl Node4 {
    #[inline]
    fn empty() -> Self {
        Node4 {
            min_x: [f64::INFINITY; 4],
            min_y: [f64::INFINITY; 4],
            min_z: [f64::INFINITY; 4],
            max_x: [f64::NEG_INFINITY; 4],
            max_y: [f64::NEG_INFINITY; 4],
            max_z: [f64::NEG_INFINITY; 4],
            children: [u32::MAX; 4],
            leaf_len: [0; 4],
            valid_mask: 0,
            n_children: 0,
            _pad: [0; 2],
        }
    }

    #[inline]
    fn set_child(&mut self, slot: usize, bounds: Aabb, child: u32, leaf_len: u8) {
        self.min_x[slot] = bounds.min[0];
        self.min_y[slot] = bounds.min[1];
        self.min_z[slot] = bounds.min[2];
        self.max_x[slot] = bounds.max[0];
        self.max_y[slot] = bounds.max[1];
        self.max_z[slot] = bounds.max[2];
        self.children[slot] = child;
        self.leaf_len[slot] = leaf_len;
    }

    #[inline]
    fn child_aabb(&self, slot: usize) -> Aabb {
        Aabb {
            min: [self.min_x[slot], self.min_y[slot], self.min_z[slot]],
            max: [self.max_x[slot], self.max_y[slot], self.max_z[slot]],
        }
    }

    #[inline]
    fn child_ref(&self, slot: usize) -> NodeRef {
        NodeRef {
            idx: self.children[slot],
            len: self.leaf_len[slot],
        }
    }

    #[inline]
    fn hits_aabb_scalar(&self, q: &Aabb) -> u32 {
        let mut mask = 0u32;
        let n = self.n_children as usize;
        for k in 0..n {
            if self.min_x[k] <= q.max[0]
                && q.min[0] <= self.max_x[k]
                && self.min_y[k] <= q.max[1]
                && q.min[1] <= self.max_y[k]
                && self.min_z[k] <= q.max[2]
                && q.min[2] <= self.max_z[k]
            {
                mask |= 1 << k;
            }
        }
        mask
    }

    #[inline]
    fn hits_pos_z_scalar(&self, p: [f64; 3]) -> u32 {
        let mut mask = 0u32;
        let n = self.n_children as usize;
        for k in 0..n {
            if self.min_x[k] <= p[0]
                && p[0] <= self.max_x[k]
                && self.min_y[k] <= p[1]
                && p[1] <= self.max_y[k]
                && p[2] <= self.max_z[k]
            {
                mask |= 1 << k;
            }
        }
        mask
    }

    #[inline]
    fn dist2_scalar(&self, p: [f64; 3]) -> [f64; 4] {
        let mut out = [f64::INFINITY; 4];
        let n = self.n_children as usize;
        for k in 0..n {
            let dx = (self.min_x[k] - p[0]).max(p[0] - self.max_x[k]).max(0.0);
            let dy = (self.min_y[k] - p[1]).max(p[1] - self.max_y[k]).max(0.0);
            let dz = (self.min_z[k] - p[2]).max(p[2] - self.max_z[k]).max(0.0);
            out[k] = (dx * dx + dy * dy) + dz * dz;
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NodeRef {
    idx: u32,
    len: u8,
}

impl NodeRef {
    #[inline]
    fn is_leaf(self) -> bool {
        self.len != 0
    }
}

struct FastStack<T: Copy, const N: usize> {
    buf: [T; N],
    sp: usize,
    overflow: Vec<T>,
}

impl<T: Copy, const N: usize> FastStack<T, N> {
    #[inline]
    fn new(zero: T) -> Self {
        FastStack {
            buf: [zero; N],
            sp: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, val: T) {
        if self.sp < N {
            self.buf[self.sp] = val;
            self.sp += 1;
        } else {
            self.overflow.push(val);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        if let Some(v) = self.overflow.pop() {
            return Some(v);
        }
        if self.sp > 0 {
            self.sp -= 1;
            Some(self.buf[self.sp])
        } else {
            None
        }
    }
}

/// Precomputed outward-rounded reciprocal direction bounds for conservative
/// division-free slab ray-box tests.
#[derive(Clone, Copy)]
struct FastRay {
    origin: [f64; 3],
    inv_lo: [f64; 3],
    inv_hi: [f64; 3],
    t_max: f64,
    zero: [bool; 3],
    neg: [bool; 3],
}

impl FastRay {
    fn try_new(origin: [f64; 3], dir: [f64; 3], t_max: f64, root: &Aabb) -> Option<Self> {
        const BOUND: f64 = 1e150;
        for k in 0..3 {
            if !origin[k].is_finite()
                || !dir[k].is_finite()
                || origin[k].abs() > BOUND
                || root.min[k].abs() > BOUND
                || root.max[k].abs() > BOUND
            {
                return None;
            }
        }
        let mut inv_lo = [0.0; 3];
        let mut inv_hi = [0.0; 3];
        let mut zero = [false; 3];
        let mut neg = [false; 3];
        for k in 0..3 {
            if dir[k] == 0.0 {
                zero[k] = true;
            } else {
                let inv = 1.0 / dir[k];
                let lo = inv * (1.0 - 4.0 * f64::EPSILON);
                let hi = inv * (1.0 + 4.0 * f64::EPSILON);
                if !lo.is_finite() || !hi.is_finite() || hi.abs() > BOUND {
                    return None;
                }
                inv_lo[k] = lo;
                inv_hi[k] = hi;
                neg[k] = dir[k] < 0.0;
            }
        }
        Some(FastRay {
            origin,
            inv_lo,
            inv_hi,
            t_max,
            zero,
            neg,
        })
    }

    #[inline]
    fn hits_box(&self, b: &Aabb) -> bool {
        let mut lo = 0.0f64;
        let mut hi = self.t_max;
        for k in 0..3 {
            if self.zero[k] {
                if self.origin[k] < b.min[k] || self.origin[k] > b.max[k] {
                    return false;
                }
                continue;
            }
            let (b_near, b_far) = if self.neg[k] {
                (b.max[k], b.min[k])
            } else {
                (b.min[k], b.max[k])
            };
            let t0 = (b_near - self.origin[k]) * self.inv_lo[k];
            let t1 = (b_far - self.origin[k]) * self.inv_hi[k] + f64::MIN_POSITIVE;
            lo = lo.max(t0);
            hi = hi.min(t1);
            if lo > hi {
                return false;
            }
        }
        true
    }

    #[inline]
    fn hits_node4_scalar(&self, node: &Node4) -> u32 {
        let mut mask = 0u32;
        let n = node.n_children as usize;
        for k in 0..n {
            if self.hits_box(&node.child_aabb(k)) {
                mask |= 1 << k;
            }
        }
        mask
    }
}

#[inline]
fn ray_hits_box_fallback(b: &Aabb, origin: [f64; 3], dir: [f64; 3], t_max: f64) -> bool {
    let (mut lo, mut hi) = (0.0f64, t_max);
    for k in 0..3 {
        let pad =
            8.0 * f64::EPSILON * (b.min[k].abs().max(b.max[k].abs()).max(origin[k].abs()) + 1e-300);
        let (bmin, bmax) = (b.min[k] - pad, b.max[k] + pad);
        if dir[k] == 0.0 {
            if origin[k] < bmin || origin[k] > bmax {
                return false;
            }
            continue;
        }
        let (t0, t1) = ((bmin - origin[k]) / dir[k], (bmax - origin[k]) / dir[k]);
        let (t0, t1) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        lo = lo.max(t0 * (1.0 - 4.0 * f64::EPSILON) - f64::MIN_POSITIVE);
        hi = hi.min(t1 * (1.0 + 4.0 * f64::EPSILON) + f64::MIN_POSITIVE);
        if lo > hi {
            return false;
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;
    use std::ops::ControlFlow;

    use super::{Bvh, FastRay, FastStack, Node4, NodeRef, STACK_CAP};
    use crate::Aabb;

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn hits_aabb_node4(node: &Node4, q: &Aabb) -> u32 {
        unsafe {
            let qmin_x = _mm256_set1_pd(q.min[0]);
            let qmax_x = _mm256_set1_pd(q.max[0]);
            let qmin_y = _mm256_set1_pd(q.min[1]);
            let qmax_y = _mm256_set1_pd(q.max[1]);
            let qmin_z = _mm256_set1_pd(q.min[2]);
            let qmax_z = _mm256_set1_pd(q.max[2]);
            let c1 = _mm256_cmp_pd(_mm256_load_pd(node.min_x.as_ptr()), qmax_x, _CMP_LE_OQ);
            let c2 = _mm256_cmp_pd(qmin_x, _mm256_load_pd(node.max_x.as_ptr()), _CMP_LE_OQ);
            let c3 = _mm256_cmp_pd(_mm256_load_pd(node.min_y.as_ptr()), qmax_y, _CMP_LE_OQ);
            let c4 = _mm256_cmp_pd(qmin_y, _mm256_load_pd(node.max_y.as_ptr()), _CMP_LE_OQ);
            let c5 = _mm256_cmp_pd(_mm256_load_pd(node.min_z.as_ptr()), qmax_z, _CMP_LE_OQ);
            let c6 = _mm256_cmp_pd(qmin_z, _mm256_load_pd(node.max_z.as_ptr()), _CMP_LE_OQ);
            let hit = _mm256_and_pd(
                _mm256_and_pd(_mm256_and_pd(c1, c2), _mm256_and_pd(c3, c4)),
                _mm256_and_pd(c5, c6),
            );
            (_mm256_movemask_pd(hit) as u32) & (node.valid_mask as u32)
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn query_until_avx2(
        bvh: &Bvh,
        q: &Aabb,
        mut f: impl FnMut(u32) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        unsafe {
            let qmin_x = _mm256_set1_pd(q.min[0]);
            let qmax_x = _mm256_set1_pd(q.max[0]);
            let qmin_y = _mm256_set1_pd(q.min[1]);
            let qmax_y = _mm256_set1_pd(q.max[1]);
            let qmin_z = _mm256_set1_pd(q.min[2]);
            let qmax_z = _mm256_set1_pd(q.max[2]);

            let mut stack: FastStack<u32, STACK_CAP> = FastStack::new(0);
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let node = bvh.nodes.get_unchecked(ni as usize);
                let c1 = _mm256_cmp_pd(_mm256_load_pd(node.min_x.as_ptr()), qmax_x, _CMP_LE_OQ);
                let c2 = _mm256_cmp_pd(qmin_x, _mm256_load_pd(node.max_x.as_ptr()), _CMP_LE_OQ);
                let c3 = _mm256_cmp_pd(_mm256_load_pd(node.min_y.as_ptr()), qmax_y, _CMP_LE_OQ);
                let c4 = _mm256_cmp_pd(qmin_y, _mm256_load_pd(node.max_y.as_ptr()), _CMP_LE_OQ);
                let c5 = _mm256_cmp_pd(_mm256_load_pd(node.min_z.as_ptr()), qmax_z, _CMP_LE_OQ);
                let c6 = _mm256_cmp_pd(qmin_z, _mm256_load_pd(node.max_z.as_ptr()), _CMP_LE_OQ);
                let hit = _mm256_and_pd(
                    _mm256_and_pd(_mm256_and_pd(c1, c2), _mm256_and_pd(c3, c4)),
                    _mm256_and_pd(c5, c6),
                );
                let mask = (_mm256_movemask_pd(hit) as u32) & (node.valid_mask as u32);
                if mask == 0 {
                    continue;
                }
                for k in (0..4).rev() {
                    if (mask & (1 << k)) == 0 {
                        continue;
                    }
                    let len = node.leaf_len[k];
                    if len != 0 {
                        let start = node.children[k] as usize;
                        let end = start + len as usize;
                        for idx in start..end {
                            if bvh.leaf_boxes.get_unchecked(idx).intersects(q) {
                                f(*bvh.leaf_items.get_unchecked(idx))?;
                            }
                        }
                    } else {
                        stack.push(node.children[k]);
                    }
                }
            }
            ControlFlow::Continue(())
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn ray_pos_z_until_avx2(
        bvh: &Bvh,
        p: [f64; 3],
        mut f: impl FnMut(u32) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        unsafe {
            let px = _mm256_set1_pd(p[0]);
            let py = _mm256_set1_pd(p[1]);
            let pz = _mm256_set1_pd(p[2]);

            let mut stack: FastStack<u32, STACK_CAP> = FastStack::new(0);
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let node = bvh.nodes.get_unchecked(ni as usize);
                let c1 = _mm256_cmp_pd(_mm256_load_pd(node.min_x.as_ptr()), px, _CMP_LE_OQ);
                let c2 = _mm256_cmp_pd(px, _mm256_load_pd(node.max_x.as_ptr()), _CMP_LE_OQ);
                let c3 = _mm256_cmp_pd(_mm256_load_pd(node.min_y.as_ptr()), py, _CMP_LE_OQ);
                let c4 = _mm256_cmp_pd(py, _mm256_load_pd(node.max_y.as_ptr()), _CMP_LE_OQ);
                let c5 = _mm256_cmp_pd(pz, _mm256_load_pd(node.max_z.as_ptr()), _CMP_LE_OQ);
                let hit = _mm256_and_pd(
                    _mm256_and_pd(_mm256_and_pd(c1, c2), _mm256_and_pd(c3, c4)),
                    c5,
                );
                let mask = (_mm256_movemask_pd(hit) as u32) & (node.valid_mask as u32);
                if mask == 0 {
                    continue;
                }
                for k in (0..4).rev() {
                    if (mask & (1 << k)) == 0 {
                        continue;
                    }
                    let len = node.leaf_len[k];
                    if len != 0 {
                        let start = node.children[k] as usize;
                        let end = start + len as usize;
                        for idx in start..end {
                            if bvh.leaf_boxes.get_unchecked(idx).hit_pos_z(p) {
                                f(*bvh.leaf_items.get_unchecked(idx))?;
                            }
                        }
                    } else {
                        stack.push(node.children[k]);
                    }
                }
            }
            ControlFlow::Continue(())
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn ray_until_avx2(
        bvh: &Bvh,
        ray: &FastRay,
        mut f: impl FnMut(u32) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        unsafe {
            let ox = _mm256_set1_pd(ray.origin[0]);
            let oy = _mm256_set1_pd(ray.origin[1]);
            let oz = _mm256_set1_pd(ray.origin[2]);
            let inv_lo_x = _mm256_set1_pd(ray.inv_lo[0]);
            let inv_hi_x = _mm256_set1_pd(ray.inv_hi[0]);
            let inv_lo_y = _mm256_set1_pd(ray.inv_lo[1]);
            let inv_hi_y = _mm256_set1_pd(ray.inv_hi[1]);
            let inv_lo_z = _mm256_set1_pd(ray.inv_lo[2]);
            let inv_hi_z = _mm256_set1_pd(ray.inv_hi[2]);
            let v_zero = _mm256_setzero_pd();
            let v_tmax = _mm256_set1_pd(ray.t_max);
            let v_minpos = _mm256_set1_pd(f64::MIN_POSITIVE);

            let mut stack: FastStack<u32, STACK_CAP> = FastStack::new(0);
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let node = bvh.nodes.get_unchecked(ni as usize);
                let mut lo = v_zero;
                let mut hi = v_tmax;
                let mut mask = node.valid_mask as u32;

                if ray.zero[0] {
                    let c1 = _mm256_cmp_pd(_mm256_load_pd(node.min_x.as_ptr()), ox, _CMP_LE_OQ);
                    let c2 = _mm256_cmp_pd(ox, _mm256_load_pd(node.max_x.as_ptr()), _CMP_LE_OQ);
                    mask &= _mm256_movemask_pd(_mm256_and_pd(c1, c2)) as u32;
                } else {
                    let (near, far) = if ray.neg[0] {
                        (
                            _mm256_load_pd(node.max_x.as_ptr()),
                            _mm256_load_pd(node.min_x.as_ptr()),
                        )
                    } else {
                        (
                            _mm256_load_pd(node.min_x.as_ptr()),
                            _mm256_load_pd(node.max_x.as_ptr()),
                        )
                    };
                    let t0 = _mm256_mul_pd(_mm256_sub_pd(near, ox), inv_lo_x);
                    let t1 =
                        _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(far, ox), inv_hi_x), v_minpos);
                    lo = _mm256_max_pd(lo, t0);
                    hi = _mm256_min_pd(hi, t1);
                }

                if ray.zero[1] {
                    let c1 = _mm256_cmp_pd(_mm256_load_pd(node.min_y.as_ptr()), oy, _CMP_LE_OQ);
                    let c2 = _mm256_cmp_pd(oy, _mm256_load_pd(node.max_y.as_ptr()), _CMP_LE_OQ);
                    mask &= _mm256_movemask_pd(_mm256_and_pd(c1, c2)) as u32;
                } else {
                    let (near, far) = if ray.neg[1] {
                        (
                            _mm256_load_pd(node.max_y.as_ptr()),
                            _mm256_load_pd(node.min_y.as_ptr()),
                        )
                    } else {
                        (
                            _mm256_load_pd(node.min_y.as_ptr()),
                            _mm256_load_pd(node.max_y.as_ptr()),
                        )
                    };
                    let t0 = _mm256_mul_pd(_mm256_sub_pd(near, oy), inv_lo_y);
                    let t1 =
                        _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(far, oy), inv_hi_y), v_minpos);
                    lo = _mm256_max_pd(lo, t0);
                    hi = _mm256_min_pd(hi, t1);
                }

                if ray.zero[2] {
                    let c1 = _mm256_cmp_pd(_mm256_load_pd(node.min_z.as_ptr()), oz, _CMP_LE_OQ);
                    let c2 = _mm256_cmp_pd(oz, _mm256_load_pd(node.max_z.as_ptr()), _CMP_LE_OQ);
                    mask &= _mm256_movemask_pd(_mm256_and_pd(c1, c2)) as u32;
                } else {
                    let (near, far) = if ray.neg[2] {
                        (
                            _mm256_load_pd(node.max_z.as_ptr()),
                            _mm256_load_pd(node.min_z.as_ptr()),
                        )
                    } else {
                        (
                            _mm256_load_pd(node.min_z.as_ptr()),
                            _mm256_load_pd(node.max_z.as_ptr()),
                        )
                    };
                    let t0 = _mm256_mul_pd(_mm256_sub_pd(near, oz), inv_lo_z);
                    let t1 =
                        _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(far, oz), inv_hi_z), v_minpos);
                    lo = _mm256_max_pd(lo, t0);
                    hi = _mm256_min_pd(hi, t1);
                }

                mask &= _mm256_movemask_pd(_mm256_cmp_pd(lo, hi, _CMP_LE_OQ)) as u32;
                if mask == 0 {
                    continue;
                }
                for k in (0..4).rev() {
                    if (mask & (1 << k)) == 0 {
                        continue;
                    }
                    let len = node.leaf_len[k];
                    if len != 0 {
                        let start = node.children[k] as usize;
                        let end = start + len as usize;
                        for idx in start..end {
                            if ray.hits_box(bvh.leaf_boxes.get_unchecked(idx)) {
                                f(*bvh.leaf_items.get_unchecked(idx))?;
                            }
                        }
                    } else {
                        stack.push(node.children[k]);
                    }
                }
            }
            ControlFlow::Continue(())
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn nearest_avx2(
        bvh: &Bvh,
        p: [f64; 3],
        mut dist2: impl FnMut(u32) -> f64,
    ) -> Option<(u32, f64)> {
        unsafe {
            let px = _mm256_set1_pd(p[0]);
            let py = _mm256_set1_pd(p[1]);
            let pz = _mm256_set1_pd(p[2]);
            let zero = _mm256_setzero_pd();

            let mut best: Option<(u32, f64)> = None;
            let mut best_d = f64::INFINITY;
            let mut stack: FastStack<(NodeRef, f64), STACK_CAP> =
                FastStack::new((NodeRef { idx: 0, len: 0 }, 0.0));
            stack.push((NodeRef { idx: 0, len: 0 }, bvh.root_bounds.distance2(p)));

            let mut dists = [0.0f64; 4];
            while let Some((nref, d)) = stack.pop() {
                if d > best_d {
                    continue;
                }
                if nref.is_leaf() {
                    let start = nref.idx as usize;
                    let end = start + nref.len as usize;
                    for idx in start..end {
                        if bvh.leaf_boxes.get_unchecked(idx).distance2(p) > best_d {
                            continue;
                        }
                        let i = *bvh.leaf_items.get_unchecked(idx);
                        let di = dist2(i);
                        match best {
                            Some((j, b)) if b < di || (b == di && j < i) => {}
                            _ => {
                                best = Some((i, di));
                                best_d = di;
                            }
                        }
                    }
                } else {
                    let node = bvh.nodes.get_unchecked(nref.idx as usize);
                    let dx = _mm256_max_pd(
                        _mm256_max_pd(
                            _mm256_sub_pd(_mm256_load_pd(node.min_x.as_ptr()), px),
                            _mm256_sub_pd(px, _mm256_load_pd(node.max_x.as_ptr())),
                        ),
                        zero,
                    );
                    let dy = _mm256_max_pd(
                        _mm256_max_pd(
                            _mm256_sub_pd(_mm256_load_pd(node.min_y.as_ptr()), py),
                            _mm256_sub_pd(py, _mm256_load_pd(node.max_y.as_ptr())),
                        ),
                        zero,
                    );
                    let dz = _mm256_max_pd(
                        _mm256_max_pd(
                            _mm256_sub_pd(_mm256_load_pd(node.min_z.as_ptr()), pz),
                            _mm256_sub_pd(pz, _mm256_load_pd(node.max_z.as_ptr())),
                        ),
                        zero,
                    );
                    // Matches scalar `(dx * dx + dy * dy) + dz * dz` bit-for-bit so ties never prune.
                    let sum = _mm256_add_pd(
                        _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                        _mm256_mul_pd(dz, dz),
                    );
                    _mm256_storeu_pd(dists.as_mut_ptr(), sum);

                    let n = node.n_children as usize;
                    let mut kids = [(NodeRef { idx: 0, len: 0 }, 0.0f64); 4];
                    let mut m = 0usize;
                    for k in 0..n {
                        let dk = dists[k];
                        if dk <= best_d {
                            kids[m] = (node.child_ref(k), dk);
                            m += 1;
                        }
                    }
                    // Sort descending by distance so closest child is popped first.
                    for i in 1..m {
                        let key = kids[i];
                        let mut j = i;
                        while j > 0 && kids[j - 1].1 < key.1 {
                            kids[j] = kids[j - 1];
                            j -= 1;
                        }
                        kids[j] = key;
                    }
                    for k in 0..m {
                        stack.push(kids[k]);
                    }
                }
            }
            best
        }
    }
}

#[derive(Clone, Debug)]
pub struct Bvh {
    nodes: Vec<Node4>,
    root_bounds: Aabb,
    leaf_items: Vec<u32>,
    leaf_boxes: Vec<Aabb>,
    boxes: Vec<Aabb>,
}

impl Default for Bvh {
    fn default() -> Self {
        Bvh {
            nodes: Vec::new(),
            root_bounds: Aabb::empty(),
            leaf_items: Vec::new(),
            leaf_boxes: Vec::new(),
            boxes: Vec::new(),
        }
    }
}

impl Bvh {
    /// Binned-SAH 4-wide BVH over non-empty boxes. Empty boxes are left out.
    pub fn new(boxes: &[Aabb]) -> Bvh {
        Self::from_owned(boxes.to_vec())
    }

    /// Like [`Bvh::new`], taking ownership of `boxes` without copying.
    pub fn from_owned(boxes: Vec<Aabb>) -> Bvh {
        let mut leaf_items: Vec<u32> = (0..boxes.len() as u32)
            .filter(|&i| !boxes[i as usize].is_empty())
            .collect();
        if leaf_items.is_empty() {
            return Bvh {
                nodes: Vec::new(),
                root_bounds: Aabb::empty(),
                leaf_items,
                leaf_boxes: Vec::new(),
                boxes,
            };
        }
        let n = leaf_items.len();
        if n <= LEAF {
            let mut root_bounds = Aabb::empty();
            let mut leaf_boxes = Vec::with_capacity(n);
            for &i in &leaf_items {
                let b = boxes[i as usize];
                root_bounds = root_bounds.union(&b);
                leaf_boxes.push(b);
            }
            return Bvh {
                nodes: Vec::new(),
                root_bounds,
                leaf_items,
                leaf_boxes,
                boxes,
            };
        }

        let root_bounds = compute_bounds(&leaf_items, &boxes);
        let nodes = if n >= PAR_BUILD_THRESHOLD {
            let chunk = build_par(&mut leaf_items, 0, root_bounds, &boxes);
            flatten_chunks(chunk)
        } else {
            let mut nodes = Vec::with_capacity(n / 2 + 1);
            build_seq(&mut nodes, &mut leaf_items, 0, root_bounds, &boxes);
            nodes
        };

        let leaf_boxes: Vec<Aabb> = if n >= 16384 {
            leaf_items.par_iter().map(|&i| boxes[i as usize]).collect()
        } else {
            leaf_items.iter().map(|&i| boxes[i as usize]).collect()
        };

        Bvh {
            nodes,
            root_bounds,
            leaf_items,
            leaf_boxes,
            boxes,
        }
    }

    /// Number of indexed items.
    #[inline]
    pub fn len(&self) -> usize {
        self.leaf_items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.leaf_items.is_empty()
    }

    /// Bounding box of all indexed items, or `None` when empty.
    #[inline]
    pub fn bounds(&self) -> Option<Aabb> {
        (!self.leaf_items.is_empty()).then_some(self.root_bounds)
    }

    #[inline]
    pub fn item_box(&self, i: u32) -> &Aabb {
        &self.boxes[i as usize]
    }

    /// Item indices in contiguous BVH leaf order.
    #[inline]
    pub fn leaf_items(&self) -> &[u32] {
        &self.leaf_items
    }

    /// Item AABBs in contiguous BVH leaf order, parallel to [`Bvh::leaf_items`].
    #[inline]
    pub fn leaf_boxes(&self) -> &[Aabb] {
        &self.leaf_boxes
    }

    #[inline]
    fn root_ref(&self) -> NodeRef {
        if self.nodes.is_empty() {
            NodeRef {
                idx: 0,
                len: self.leaf_items.len() as u8,
            }
        } else {
            NodeRef { idx: 0, len: 0 }
        }
    }

    #[inline]
    fn leaf_aabb(&self, r: NodeRef) -> Aabb {
        let start = r.idx as usize;
        let end = start + r.len as usize;
        let mut b = self.leaf_boxes[start];
        for k in (start + 1)..end {
            b = b.union(&self.leaf_boxes[k]);
        }
        b
    }

    #[inline]
    fn hits_aabb_node(&self, node: &Node4, q: &Aabb, use_avx2: bool) -> u32 {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            return unsafe { simd::hits_aabb_node4(node, q) };
        }
        let _ = use_avx2;
        node.hits_aabb_scalar(q)
    }

    /// Items whose box meets `b`, stopping early when `f` returns `Break`.
    pub fn query_until(
        &self,
        b: &Aabb,
        mut f: impl FnMut(u32) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        if self.leaf_items.is_empty() || !self.root_bounds.intersects(b) {
            return ControlFlow::Continue(());
        }
        if self.nodes.is_empty() {
            for k in 0..self.leaf_items.len() {
                if self.leaf_boxes[k].intersects(b) {
                    f(self.leaf_items[k])?;
                }
            }
            return ControlFlow::Continue(());
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            return unsafe { simd::query_until_avx2(self, b, f) };
        }
        let mut stack: FastStack<u32, STACK_CAP> = FastStack::new(0);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let mask = node.hits_aabb_scalar(b);
            if mask == 0 {
                continue;
            }
            for k in (0..4).rev() {
                if (mask & (1 << k)) == 0 {
                    continue;
                }
                let len = node.leaf_len[k];
                if len != 0 {
                    let start = node.children[k] as usize;
                    let end = start + len as usize;
                    for idx in start..end {
                        if self.leaf_boxes[idx].intersects(b) {
                            f(self.leaf_items[idx])?;
                        }
                    }
                } else {
                    stack.push(node.children[k]);
                }
            }
        }
        ControlFlow::Continue(())
    }

    /// Items whose box meets `b`.
    #[inline]
    pub fn query(&self, b: &Aabb, mut f: impl FnMut(u32)) {
        let _ = self.query_until(b, |i| {
            f(i);
            ControlFlow::Continue(())
        });
    }

    /// Items whose box is met by the `+z` ray from `p`, stopping early on `Break`.
    /// Uses exact closed-box comparisons (`min_x <= p[0] <= max_x`,
    /// `min_y <= p[1] <= max_y`, `p[2] <= max_z`) with zero divisions.
    pub fn ray_pos_z_until(
        &self,
        p: [f64; 3],
        mut f: impl FnMut(u32) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        if self.leaf_items.is_empty() || !self.root_bounds.hit_pos_z(p) {
            return ControlFlow::Continue(());
        }
        if self.nodes.is_empty() {
            for k in 0..self.leaf_items.len() {
                if self.leaf_boxes[k].hit_pos_z(p) {
                    f(self.leaf_items[k])?;
                }
            }
            return ControlFlow::Continue(());
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            return unsafe { simd::ray_pos_z_until_avx2(self, p, f) };
        }
        let mut stack: FastStack<u32, STACK_CAP> = FastStack::new(0);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let mask = node.hits_pos_z_scalar(p);
            if mask == 0 {
                continue;
            }
            for k in (0..4).rev() {
                if (mask & (1 << k)) == 0 {
                    continue;
                }
                let len = node.leaf_len[k];
                if len != 0 {
                    let start = node.children[k] as usize;
                    let end = start + len as usize;
                    for idx in start..end {
                        if self.leaf_boxes[idx].hit_pos_z(p) {
                            f(self.leaf_items[idx])?;
                        }
                    }
                } else {
                    stack.push(node.children[k]);
                }
            }
        }
        ControlFlow::Continue(())
    }

    /// Items whose box is met by the `+z` ray from `p`.
    #[inline]
    pub fn ray_pos_z(&self, p: [f64; 3], mut f: impl FnMut(u32)) {
        let _ = self.ray_pos_z_until(p, |i| {
            f(i);
            ControlFlow::Continue(())
        });
    }

    /// Items whose box the ray `origin + t * dir`, `0 <= t <= t_max`, may meet,
    /// stopping early on `Break`.
    pub fn ray_until(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_max: f64,
        mut f: impl FnMut(u32) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        if self.leaf_items.is_empty() || t_max.is_nan() || t_max < 0.0 {
            return ControlFlow::Continue(());
        }
        if let Some(ray) = FastRay::try_new(origin, dir, t_max, &self.root_bounds) {
            if !ray.hits_box(&self.root_bounds) {
                return ControlFlow::Continue(());
            }
            if self.nodes.is_empty() {
                for k in 0..self.leaf_items.len() {
                    if ray.hits_box(&self.leaf_boxes[k]) {
                        f(self.leaf_items[k])?;
                    }
                }
                return ControlFlow::Continue(());
            }
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                return unsafe { simd::ray_until_avx2(self, &ray, f) };
            }
            let mut stack: FastStack<u32, STACK_CAP> = FastStack::new(0);
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let node = &self.nodes[ni as usize];
                let mask = ray.hits_node4_scalar(node);
                if mask == 0 {
                    continue;
                }
                for k in (0..4).rev() {
                    if (mask & (1 << k)) == 0 {
                        continue;
                    }
                    let len = node.leaf_len[k];
                    if len != 0 {
                        let start = node.children[k] as usize;
                        let end = start + len as usize;
                        for idx in start..end {
                            if ray.hits_box(&self.leaf_boxes[idx]) {
                                f(self.leaf_items[idx])?;
                            }
                        }
                    } else {
                        stack.push(node.children[k]);
                    }
                }
            }
            return ControlFlow::Continue(());
        }

        if !ray_hits_box_fallback(&self.root_bounds, origin, dir, t_max) {
            return ControlFlow::Continue(());
        }
        if self.nodes.is_empty() {
            for k in 0..self.leaf_items.len() {
                if ray_hits_box_fallback(&self.leaf_boxes[k], origin, dir, t_max) {
                    f(self.leaf_items[k])?;
                }
            }
            return ControlFlow::Continue(());
        }
        let mut stack: FastStack<u32, STACK_CAP> = FastStack::new(0);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            for k in (0..node.n_children as usize).rev() {
                if !ray_hits_box_fallback(&node.child_aabb(k), origin, dir, t_max) {
                    continue;
                }
                let len = node.leaf_len[k];
                if len != 0 {
                    let start = node.children[k] as usize;
                    let end = start + len as usize;
                    for idx in start..end {
                        if ray_hits_box_fallback(&self.leaf_boxes[idx], origin, dir, t_max) {
                            f(self.leaf_items[idx])?;
                        }
                    }
                } else {
                    stack.push(node.children[k]);
                }
            }
        }
        ControlFlow::Continue(())
    }

    /// Items whose box the ray `origin + t * dir`, `0 <= t <= t_max`, may meet.
    #[inline]
    pub fn ray(&self, origin: [f64; 3], dir: [f64; 3], t_max: f64, mut f: impl FnMut(u32)) {
        let _ = self.ray_until(origin, dir, t_max, |i| {
            f(i);
            ControlFlow::Continue(())
        });
    }

    /// The item with the smallest `dist2(item)`, smaller index on ties, visiting
    /// only items whose box could hold a closer point.
    pub fn nearest(&self, p: [f64; 3], mut dist2: impl FnMut(u32) -> f64) -> Option<(u32, f64)> {
        if self.leaf_items.is_empty() {
            return None;
        }
        if self.nodes.is_empty() {
            let mut best: Option<(u32, f64)> = None;
            let mut best_d = f64::INFINITY;
            for idx in 0..self.leaf_items.len() {
                if self.leaf_boxes[idx].distance2(p) > best_d {
                    continue;
                }
                let i = self.leaf_items[idx];
                let di = dist2(i);
                match best {
                    Some((j, b)) if b < di || (b == di && j < i) => {}
                    _ => {
                        best = Some((i, di));
                        best_d = di;
                    }
                }
            }
            return best;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            return unsafe { simd::nearest_avx2(self, p, dist2) };
        }

        let mut best: Option<(u32, f64)> = None;
        let mut best_d = f64::INFINITY;
        let mut stack: FastStack<(NodeRef, f64), STACK_CAP> =
            FastStack::new((NodeRef { idx: 0, len: 0 }, 0.0));
        stack.push((NodeRef { idx: 0, len: 0 }, self.root_bounds.distance2(p)));

        while let Some((nref, d)) = stack.pop() {
            if d > best_d {
                continue;
            }
            if nref.is_leaf() {
                let start = nref.idx as usize;
                let end = start + nref.len as usize;
                for idx in start..end {
                    if self.leaf_boxes[idx].distance2(p) > best_d {
                        continue;
                    }
                    let i = self.leaf_items[idx];
                    let di = dist2(i);
                    match best {
                        Some((j, b)) if b < di || (b == di && j < i) => {}
                        _ => {
                            best = Some((i, di));
                            best_d = di;
                        }
                    }
                }
            } else {
                let node = &self.nodes[nref.idx as usize];
                let dists = node.dist2_scalar(p);
                let n = node.n_children as usize;
                let mut kids = [(NodeRef { idx: 0, len: 0 }, 0.0f64); 4];
                let mut m = 0usize;
                for k in 0..n {
                    let dk = dists[k];
                    if dk <= best_d {
                        kids[m] = (node.child_ref(k), dk);
                        m += 1;
                    }
                }
                for i in 1..m {
                    let key = kids[i];
                    let mut j = i;
                    while j > 0 && kids[j - 1].1 < key.1 {
                        kids[j] = kids[j - 1];
                        j -= 1;
                    }
                    kids[j] = key;
                }
                for k in 0..m {
                    stack.push(kids[k]);
                }
            }
        }
        best
    }

    fn walk_pair_task(
        &self,
        other: &Bvh,
        start: (NodeRef, NodeRef),
        use_avx2: bool,
        mut f: impl FnMut(u32, u32),
    ) {
        let zero = (NodeRef { idx: 0, len: 0 }, NodeRef { idx: 0, len: 0 });
        let mut stack: FastStack<(NodeRef, NodeRef), DUAL_STACK_CAP> = FastStack::new(zero);
        stack.push(start);
        while let Some((ra, rb)) = stack.pop() {
            match (ra.is_leaf(), rb.is_leaf()) {
                (true, true) => {
                    let (sa, ea) = (ra.idx as usize, ra.idx as usize + ra.len as usize);
                    let (sb, eb) = (rb.idx as usize, rb.idx as usize + rb.len as usize);
                    for ia in sa..ea {
                        let ba = &self.leaf_boxes[ia];
                        let item_a = self.leaf_items[ia];
                        for ib in sb..eb {
                            if ba.intersects(&other.leaf_boxes[ib]) {
                                f(item_a, other.leaf_items[ib]);
                            }
                        }
                    }
                }
                (false, true) => {
                    let na = &self.nodes[ra.idx as usize];
                    let bb = other.leaf_aabb(rb);
                    let mask = self.hits_aabb_node(na, &bb, use_avx2);
                    for k in (0..4).rev() {
                        if (mask & (1 << k)) != 0 {
                            stack.push((na.child_ref(k), rb));
                        }
                    }
                }
                (true, false) => {
                    let nb = &other.nodes[rb.idx as usize];
                    let ba = self.leaf_aabb(ra);
                    let mask = other.hits_aabb_node(nb, &ba, use_avx2);
                    for k in (0..4).rev() {
                        if (mask & (1 << k)) != 0 {
                            stack.push((ra, nb.child_ref(k)));
                        }
                    }
                }
                (false, false) => {
                    let na = &self.nodes[ra.idx as usize];
                    let nb = &other.nodes[rb.idx as usize];
                    for ka in (0..na.n_children as usize).rev() {
                        let ba = na.child_aabb(ka);
                        let mask = other.hits_aabb_node(nb, &ba, use_avx2);
                        if mask == 0 {
                            continue;
                        }
                        let ca = na.child_ref(ka);
                        for kb in (0..4).rev() {
                            if (mask & (1 << kb)) != 0 {
                                stack.push((ca, nb.child_ref(kb)));
                            }
                        }
                    }
                }
            }
        }
    }

    fn walk_self_pair_task(
        &self,
        start: (NodeRef, NodeRef),
        use_avx2: bool,
        mut f: impl FnMut(u32, u32),
    ) {
        let zero = (NodeRef { idx: 0, len: 0 }, NodeRef { idx: 0, len: 0 });
        let mut stack: FastStack<(NodeRef, NodeRef), DUAL_STACK_CAP> = FastStack::new(zero);
        stack.push(start);
        while let Some((ra, rb)) = stack.pop() {
            if ra == rb {
                if ra.is_leaf() {
                    let (s, e) = (ra.idx as usize, ra.idx as usize + ra.len as usize);
                    for ia in s..e {
                        let ba = &self.leaf_boxes[ia];
                        let item_a = self.leaf_items[ia];
                        for ib in (ia + 1)..e {
                            if ba.intersects(&self.leaf_boxes[ib]) {
                                let item_b = self.leaf_items[ib];
                                f(item_a.min(item_b), item_a.max(item_b));
                            }
                        }
                    }
                } else {
                    let na = &self.nodes[ra.idx as usize];
                    let nc = na.n_children as usize;
                    for i in (0..nc).rev() {
                        let ci = na.child_ref(i);
                        let bi = na.child_aabb(i);
                        for j in ((i + 1)..nc).rev() {
                            if bi.intersects(&na.child_aabb(j)) {
                                stack.push((ci, na.child_ref(j)));
                            }
                        }
                        stack.push((ci, ci));
                    }
                }
                continue;
            }
            match (ra.is_leaf(), rb.is_leaf()) {
                (true, true) => {
                    let (sa, ea) = (ra.idx as usize, ra.idx as usize + ra.len as usize);
                    let (sb, eb) = (rb.idx as usize, rb.idx as usize + rb.len as usize);
                    for ia in sa..ea {
                        let ba = &self.leaf_boxes[ia];
                        let item_a = self.leaf_items[ia];
                        for ib in sb..eb {
                            if ba.intersects(&self.leaf_boxes[ib]) {
                                let item_b = self.leaf_items[ib];
                                f(item_a.min(item_b), item_a.max(item_b));
                            }
                        }
                    }
                }
                (false, true) => {
                    let na = &self.nodes[ra.idx as usize];
                    let bb = self.leaf_aabb(rb);
                    let mask = self.hits_aabb_node(na, &bb, use_avx2);
                    for k in (0..4).rev() {
                        if (mask & (1 << k)) != 0 {
                            stack.push((na.child_ref(k), rb));
                        }
                    }
                }
                (true, false) => {
                    let nb = &self.nodes[rb.idx as usize];
                    let ba = self.leaf_aabb(ra);
                    let mask = self.hits_aabb_node(nb, &ba, use_avx2);
                    for k in (0..4).rev() {
                        if (mask & (1 << k)) != 0 {
                            stack.push((ra, nb.child_ref(k)));
                        }
                    }
                }
                (false, false) => {
                    let na = &self.nodes[ra.idx as usize];
                    let nb = &self.nodes[rb.idx as usize];
                    for ka in (0..na.n_children as usize).rev() {
                        let ba = na.child_aabb(ka);
                        let mask = self.hits_aabb_node(nb, &ba, use_avx2);
                        if mask == 0 {
                            continue;
                        }
                        let ca = na.child_ref(ka);
                        for kb in (0..4).rev() {
                            if (mask & (1 << kb)) != 0 {
                                stack.push((ca, nb.child_ref(kb)));
                            }
                        }
                    }
                }
            }
        }
    }

    fn expand_self_tasks(&self, use_avx2: bool) -> Vec<(NodeRef, NodeRef)> {
        let mut tasks = vec![(self.root_ref(), self.root_ref())];
        while tasks.len() < PAR_TARGET_TASKS {
            let mut next = Vec::with_capacity(tasks.len() * 4);
            let mut expanded = false;
            for (ra, rb) in tasks {
                if ra == rb {
                    if ra.is_leaf() {
                        next.push((ra, rb));
                    } else {
                        expanded = true;
                        let na = &self.nodes[ra.idx as usize];
                        let nc = na.n_children as usize;
                        for i in 0..nc {
                            let ci = na.child_ref(i);
                            let bi = na.child_aabb(i);
                            next.push((ci, ci));
                            for j in (i + 1)..nc {
                                if bi.intersects(&na.child_aabb(j)) {
                                    next.push((ci, na.child_ref(j)));
                                }
                            }
                        }
                    }
                } else {
                    match (ra.is_leaf(), rb.is_leaf()) {
                        (true, true) => next.push((ra, rb)),
                        (false, true) => {
                            expanded = true;
                            let na = &self.nodes[ra.idx as usize];
                            let bb = self.leaf_aabb(rb);
                            let mask = self.hits_aabb_node(na, &bb, use_avx2);
                            for k in 0..4 {
                                if (mask & (1 << k)) != 0 {
                                    next.push((na.child_ref(k), rb));
                                }
                            }
                        }
                        (true, false) => {
                            expanded = true;
                            let nb = &self.nodes[rb.idx as usize];
                            let ba = self.leaf_aabb(ra);
                            let mask = self.hits_aabb_node(nb, &ba, use_avx2);
                            for k in 0..4 {
                                if (mask & (1 << k)) != 0 {
                                    next.push((ra, nb.child_ref(k)));
                                }
                            }
                        }
                        (false, false) => {
                            expanded = true;
                            let na = &self.nodes[ra.idx as usize];
                            let nb = &self.nodes[rb.idx as usize];
                            for ka in 0..na.n_children as usize {
                                let ba = na.child_aabb(ka);
                                let mask = self.hits_aabb_node(nb, &ba, use_avx2);
                                let ca = na.child_ref(ka);
                                for kb in 0..4 {
                                    if (mask & (1 << kb)) != 0 {
                                        next.push((ca, nb.child_ref(kb)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            tasks = next;
            if !expanded {
                break;
            }
        }
        tasks
    }

    fn expand_pair_tasks(&self, other: &Bvh, use_avx2: bool) -> Vec<(NodeRef, NodeRef)> {
        let mut tasks = vec![(self.root_ref(), other.root_ref())];
        while tasks.len() < PAR_TARGET_TASKS {
            let mut next = Vec::with_capacity(tasks.len() * 4);
            let mut expanded = false;
            for (ra, rb) in tasks {
                match (ra.is_leaf(), rb.is_leaf()) {
                    (true, true) => next.push((ra, rb)),
                    (false, true) => {
                        expanded = true;
                        let na = &self.nodes[ra.idx as usize];
                        let bb = other.leaf_aabb(rb);
                        let mask = self.hits_aabb_node(na, &bb, use_avx2);
                        for k in 0..4 {
                            if (mask & (1 << k)) != 0 {
                                next.push((na.child_ref(k), rb));
                            }
                        }
                    }
                    (true, false) => {
                        expanded = true;
                        let nb = &other.nodes[rb.idx as usize];
                        let ba = self.leaf_aabb(ra);
                        let mask = other.hits_aabb_node(nb, &ba, use_avx2);
                        for k in 0..4 {
                            if (mask & (1 << k)) != 0 {
                                next.push((ra, nb.child_ref(k)));
                            }
                        }
                    }
                    (false, false) => {
                        expanded = true;
                        let na = &self.nodes[ra.idx as usize];
                        let nb = &other.nodes[rb.idx as usize];
                        for ka in 0..na.n_children as usize {
                            let ba = na.child_aabb(ka);
                            let mask = other.hits_aabb_node(nb, &ba, use_avx2);
                            let ca = na.child_ref(ka);
                            for kb in 0..4 {
                                if (mask & (1 << kb)) != 0 {
                                    next.push((ca, nb.child_ref(kb)));
                                }
                            }
                        }
                    }
                }
            }
            tasks = next;
            if !expanded {
                break;
            }
        }
        tasks
    }

    /// Pairs `(i, j)` of an item of `self` and an item of `other` whose boxes meet.
    pub fn pairs(&self, other: &Bvh, mut f: impl FnMut(u32, u32)) {
        if self.leaf_items.is_empty()
            || other.leaf_items.is_empty()
            || !self.root_bounds.intersects(&other.root_bounds)
        {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = has_avx2_fma();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        if self.leaf_items.len().max(other.leaf_items.len()) >= PAR_PAIRS_THRESHOLD
            && self.leaf_items.len().min(other.leaf_items.len()) >= PAR_BUILD_THRESHOLD
        {
            let tasks = self.expand_pair_tasks(other, use_avx2);
            let chunks: Vec<Vec<(u32, u32)>> = tasks
                .into_par_iter()
                .map(|t| {
                    let mut out = Vec::new();
                    self.walk_pair_task(other, t, use_avx2, |i, j| out.push((i, j)));
                    out
                })
                .collect();
            for chunk in chunks {
                for (i, j) in chunk {
                    f(i, j);
                }
            }
            return;
        }
        self.walk_pair_task(other, (self.root_ref(), other.root_ref()), use_avx2, f);
    }

    /// Pairs `(i, j)` with `i < j` of items whose boxes meet, each pair once.
    pub fn self_pairs(&self, mut f: impl FnMut(u32, u32)) {
        if self.leaf_items.len() < 2 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = has_avx2_fma();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        if self.leaf_items.len() >= PAR_PAIRS_THRESHOLD {
            let tasks = self.expand_self_tasks(use_avx2);
            let chunks: Vec<Vec<(u32, u32)>> = tasks
                .into_par_iter()
                .map(|t| {
                    let mut out = Vec::new();
                    self.walk_self_pair_task(t, use_avx2, |i, j| out.push((i, j)));
                    out
                })
                .collect();
            for chunk in chunks {
                for (i, j) in chunk {
                    f(i, j);
                }
            }
            return;
        }
        let r = self.root_ref();
        self.walk_self_pair_task((r, r), use_avx2, f);
    }

    /// Evaluates `f(i, j)` in parallel for every overlapping pair `(i, j)` with
    /// `i < j`, returning `Some` results in deterministic order independent of
    /// thread count.
    pub fn par_self_pairs<F, R>(&self, f: F) -> Vec<R>
    where
        F: Fn(u32, u32) -> Option<R> + Sync,
        R: Send,
    {
        if self.leaf_items.len() < 2 {
            return Vec::new();
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = has_avx2_fma();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        if self.leaf_items.len() < PAR_BUILD_THRESHOLD {
            let mut out = Vec::new();
            let r = self.root_ref();
            self.walk_self_pair_task((r, r), use_avx2, |i, j| {
                if let Some(v) = f(i, j) {
                    out.push(v);
                }
            });
            return out;
        }
        let tasks = self.expand_self_tasks(use_avx2);
        let chunks: Vec<Vec<R>> = tasks
            .into_par_iter()
            .map(|t| {
                let mut local = Vec::new();
                self.walk_self_pair_task(t, use_avx2, |i, j| {
                    if let Some(v) = f(i, j) {
                        local.push(v);
                    }
                });
                local
            })
            .collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for mut c in chunks {
            out.append(&mut c);
        }
        out
    }

    /// Evaluates `f(i, j)` in parallel for every overlapping pair `(i, j)` across
    /// `self` and `other`, returning `Some` results in deterministic order.
    pub fn par_pairs<F, R>(&self, other: &Bvh, f: F) -> Vec<R>
    where
        F: Fn(u32, u32) -> Option<R> + Sync,
        R: Send,
    {
        if self.leaf_items.is_empty()
            || other.leaf_items.is_empty()
            || !self.root_bounds.intersects(&other.root_bounds)
        {
            return Vec::new();
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = has_avx2_fma();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        if self.leaf_items.len().max(other.leaf_items.len()) < PAR_BUILD_THRESHOLD {
            let mut out = Vec::new();
            self.walk_pair_task(
                other,
                (self.root_ref(), other.root_ref()),
                use_avx2,
                |i, j| {
                    if let Some(v) = f(i, j) {
                        out.push(v);
                    }
                },
            );
            return out;
        }
        let tasks = self.expand_pair_tasks(other, use_avx2);
        let chunks: Vec<Vec<R>> = tasks
            .into_par_iter()
            .map(|t| {
                let mut local = Vec::new();
                self.walk_pair_task(other, t, use_avx2, |i, j| {
                    if let Some(v) = f(i, j) {
                        local.push(v);
                    }
                });
                local
            })
            .collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for mut c in chunks {
            out.append(&mut c);
        }
        out
    }
}

#[inline]
fn compute_bounds(items: &[u32], boxes: &[Aabb]) -> Aabb {
    let mut b = Aabb::empty();
    for &i in items {
        b = b.union(&boxes[i as usize]);
    }
    b
}

/// Splits `slice` into two non-empty sub-slices using 16-bin SAH across all 3
/// axes, falling back to deterministic median split on degenerate extents.
/// Returns `(mid, left_bounds, right_bounds)`.
fn split_sah(slice: &mut [u32], boxes: &[Aabb]) -> (usize, Aabb, Aabb) {
    let n = slice.len();
    debug_assert!(n > LEAF);

    let mut cb = Aabb::empty();
    for &i in slice.iter() {
        let c = boxes[i as usize].center();
        cb.min[0] = cb.min[0].min(c[0]);
        cb.min[1] = cb.min[1].min(c[1]);
        cb.min[2] = cb.min[2].min(c[2]);
        cb.max[0] = cb.max[0].max(c[0]);
        cb.max[1] = cb.max[1].max(c[1]);
        cb.max[2] = cb.max[2].max(c[2]);
    }

    let mut best_cost = f64::INFINITY;
    let mut best_axis = usize::MAX;
    let mut best_split = 0usize;
    let mut best_scale = 0.0f64;

    for axis in 0..3 {
        let extent = cb.max[axis] - cb.min[axis];
        if !(extent > 0.0 && extent.is_finite()) {
            continue;
        }
        let scale = (BINS as f64) / extent;
        if !(scale > 0.0 && scale.is_finite()) {
            continue;
        }
        let mut bin_bounds = [Aabb::empty(); BINS];
        let mut bin_counts = [0u32; BINS];
        let cmin = cb.min[axis];
        for &i in slice.iter() {
            let b = &boxes[i as usize];
            let c = 0.5 * b.min[axis] + 0.5 * b.max[axis];
            let idx = (((c - cmin) * scale) as usize).min(BINS - 1);
            bin_bounds[idx] = bin_bounds[idx].union(b);
            bin_counts[idx] += 1;
        }

        let mut right_area = [0.0f64; BINS];
        let mut right_count = [0u32; BINS];
        let mut r_box = Aabb::empty();
        let mut r_cnt = 0u32;
        for s in (1..BINS).rev() {
            if bin_counts[s] > 0 {
                r_box = r_box.union(&bin_bounds[s]);
                r_cnt += bin_counts[s];
            }
            right_area[s] = r_box.half_area();
            right_count[s] = r_cnt;
        }

        let mut l_box = Aabb::empty();
        let mut l_cnt = 0u32;
        for s in 1..BINS {
            if bin_counts[s - 1] > 0 {
                l_box = l_box.union(&bin_bounds[s - 1]);
                l_cnt += bin_counts[s - 1];
            }
            let rc = right_count[s];
            if l_cnt == 0 || rc == 0 {
                continue;
            }
            let la = l_box.half_area();
            let ra = right_area[s];
            let cost = la * (l_cnt as f64) + ra * (rc as f64);
            if cost.is_finite() && cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split = s;
                best_scale = scale;
            }
        }
    }

    if best_axis < 3 {
        let cmin = cb.min[best_axis];
        let mut left = 0usize;
        let mut right = n;
        let mut lb = Aabb::empty();
        let mut rb = Aabb::empty();
        while left < right {
            let item = slice[left];
            let b = &boxes[item as usize];
            let c = 0.5 * b.min[best_axis] + 0.5 * b.max[best_axis];
            let bin = (((c - cmin) * best_scale) as usize).min(BINS - 1);
            if bin < best_split {
                lb = lb.union(b);
                left += 1;
            } else {
                right -= 1;
                slice.swap(left, right);
                rb = rb.union(b);
            }
        }
        if left > 0 && left < n {
            return (left, lb, rb);
        }
    }

    // Fallback: median split along the widest centroid axis, deterministic tie break.
    let axis = (0..3)
        .max_by(|&a, &b| {
            let ea = 0.5 * cb.max[a] - 0.5 * cb.min[a];
            let eb = 0.5 * cb.max[b] - 0.5 * cb.min[b];
            ea.total_cmp(&eb).then(b.cmp(&a))
        })
        .unwrap_or(0);
    let mid = n / 2;
    slice.select_nth_unstable_by(mid, |&a, &b| {
        let ca = 0.5 * boxes[a as usize].min[axis] + 0.5 * boxes[a as usize].max[axis];
        let cb_ = 0.5 * boxes[b as usize].min[axis] + 0.5 * boxes[b as usize].max[axis];
        ca.total_cmp(&cb_).then(a.cmp(&b))
    });
    let lb = compute_bounds(&slice[..mid], boxes);
    let rb = compute_bounds(&slice[mid..], boxes);
    (mid, lb, rb)
}

/// Partitions `slice` into `2..=4` child sub-ranges for one `Node4`.
/// Returns `(n_children, ranges, bounds)` where ranges are relative to `slice`.
fn split_into_4(
    slice: &mut [u32],
    bounds: Aabb,
    boxes: &[Aabb],
) -> (usize, [(usize, usize); 4], [Aabb; 4]) {
    let mut ranges = [(0usize, 0usize); 4];
    let mut child_bounds = [Aabb::empty(); 4];
    ranges[0] = (0, slice.len());
    child_bounds[0] = bounds;
    let mut nc = 1usize;

    while nc < 4 {
        // Pick the splittable child with largest count (ties: earlier slot).
        let mut pick = usize::MAX;
        let mut best_len = LEAF;
        for k in 0..nc {
            let len = ranges[k].1 - ranges[k].0;
            if len > best_len {
                best_len = len;
                pick = k;
            }
        }
        if pick == usize::MAX {
            break;
        }
        let (s, e) = ranges[pick];
        let (mid_rel, lb, rb) = split_sah(&mut slice[s..e], boxes);
        let mid = s + mid_rel;
        // Shift slots right to preserve spatial order.
        for j in (pick + 1..nc).rev() {
            ranges[j + 1] = ranges[j];
            child_bounds[j + 1] = child_bounds[j];
        }
        ranges[pick] = (s, mid);
        child_bounds[pick] = lb;
        ranges[pick + 1] = (mid, e);
        child_bounds[pick + 1] = rb;
        nc += 1;
    }

    (nc, ranges, child_bounds)
}

fn build_seq(
    nodes: &mut Vec<Node4>,
    slice: &mut [u32],
    base_item: usize,
    bounds: Aabb,
    boxes: &[Aabb],
) -> u32 {
    let id = nodes.len() as u32;
    nodes.push(Node4::empty());
    let (nc, ranges, child_bounds) = split_into_4(slice, bounds, boxes);
    let mut node = Node4::empty();
    node.n_children = nc as u8;
    node.valid_mask = (1u8 << nc) - 1;
    for k in 0..nc {
        let (s, e) = ranges[k];
        let len = e - s;
        if len <= LEAF {
            node.set_child(k, child_bounds[k], (base_item + s) as u32, len as u8);
        } else {
            let child_id = build_seq(
                nodes,
                &mut slice[s..e],
                base_item + s,
                child_bounds[k],
                boxes,
            );
            node.set_child(k, child_bounds[k], child_id, 0);
        }
    }
    nodes[id as usize] = node;
    id
}

enum ParChunk {
    Seq(Vec<Node4>),
    Join {
        root: Box<Node4>,
        children: [Option<Box<ParChunk>>; 4],
        total_nodes: usize,
    },
}

impl ParChunk {
    fn total_nodes(&self) -> usize {
        match self {
            ParChunk::Seq(v) => v.len(),
            ParChunk::Join { total_nodes, .. } => *total_nodes,
        }
    }
}

fn build_par(slice: &mut [u32], base_item: usize, bounds: Aabb, boxes: &[Aabb]) -> ParChunk {
    if slice.len() < PAR_BUILD_THRESHOLD {
        let mut nodes = Vec::with_capacity(slice.len() / 2 + 1);
        build_seq(&mut nodes, slice, base_item, bounds, boxes);
        return ParChunk::Seq(nodes);
    }

    let (nc, ranges, child_bounds) = split_into_4(slice, bounds, boxes);
    let mut root = Node4::empty();
    root.n_children = nc as u8;
    root.valid_mask = (1u8 << nc) - 1;

    // Split `slice` into up to 4 disjoint mutable sub-slices for parallel recursion.
    let (s0, rest) = slice.split_at_mut(ranges[0].1);
    let (s1, rest) = if nc > 1 {
        rest.split_at_mut(ranges[1].1 - ranges[1].0)
    } else {
        (&mut [][..], rest)
    };
    let (s2, s3) = if nc > 2 {
        rest.split_at_mut(ranges[2].1 - ranges[2].0)
    } else {
        (&mut [][..], &mut [][..])
    };

    let build_child = |k: usize, sub: &mut [u32]| -> Option<Box<ParChunk>> {
        if k >= nc || sub.len() <= LEAF {
            return None;
        }
        Some(Box::new(build_par(
            sub,
            base_item + ranges[k].0,
            child_bounds[k],
            boxes,
        )))
    };

    let ((c0, c1), (c2, c3)) = rayon::join(
        || rayon::join(|| build_child(0, s0), || build_child(1, s1)),
        || rayon::join(|| build_child(2, s2), || build_child(3, s3)),
    );
    let children = [c0, c1, c2, c3];

    let mut total_nodes = 1usize;
    for k in 0..nc {
        let len = ranges[k].1 - ranges[k].0;
        if len <= LEAF {
            root.set_child(
                k,
                child_bounds[k],
                (base_item + ranges[k].0) as u32,
                len as u8,
            );
        } else {
            let sub_size = children[k].as_ref().expect("internal child").total_nodes();
            root.set_child(k, child_bounds[k], total_nodes as u32, 0);
            total_nodes += sub_size;
        }
    }

    ParChunk::Join {
        root: Box::new(root),
        children,
        total_nodes,
    }
}

fn flatten_chunks(chunk: ParChunk) -> Vec<Node4> {
    let total = chunk.total_nodes();
    let mut out = vec![Node4::empty(); total];
    write_chunk(&chunk, &mut out, 0);
    out
}

fn write_chunk(chunk: &ParChunk, dst: &mut [Node4], base: u32) {
    match chunk {
        ParChunk::Seq(v) => {
            for (dst_node, &src_node) in dst.iter_mut().zip(v.iter()) {
                let mut n = src_node;
                if base != 0 {
                    for k in 0..n.n_children as usize {
                        if n.leaf_len[k] == 0 {
                            n.children[k] += base;
                        }
                    }
                }
                *dst_node = n;
            }
        }
        ParChunk::Join { root, children, .. } => {
            let mut r = **root;
            if base != 0 {
                for k in 0..r.n_children as usize {
                    if r.leaf_len[k] == 0 {
                        r.children[k] += base;
                    }
                }
            }
            dst[0] = r;
            let mut rest = &mut dst[1..];
            let mut slices: [Option<(&ParChunk, &mut [Node4], u32)>; 4] = [None, None, None, None];
            let mut offset = base + 1;
            for k in 0..4 {
                if let Some(child) = children[k].as_deref() {
                    let sz = child.total_nodes();
                    let (head, tail) = rest.split_at_mut(sz);
                    rest = tail;
                    slices[k] = Some((child, head, offset));
                    offset += sz as u32;
                }
            }
            let [p0, p1, p2, p3] = slices;
            let run = |slot: Option<(&ParChunk, &mut [Node4], u32)>| {
                if let Some((c, d, b)) = slot {
                    write_chunk(c, d, b);
                }
            };
            rayon::join(
                || rayon::join(|| run(p0), || run(p1)),
                || rayon::join(|| run(p2), || run(p3)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn boxes() -> impl Strategy<Value = Vec<Aabb>> {
        proptest::collection::vec(
            (
                proptest::array::uniform3(-10.0..10.0f64),
                proptest::array::uniform3(0.0..3.0f64),
            ),
            0..60,
        )
        .prop_map(|v| {
            v.into_iter()
                .map(|(c, s)| Aabb {
                    min: c,
                    max: [c[0] + s[0], c[1] + s[1], c[2] + s[2]],
                })
                .collect()
        })
    }

    #[test]
    fn empty_tree_answers_nothing() {
        let t = Bvh::new(&[]);
        assert!(t.is_empty());
        assert_eq!(t.bounds(), None);
        t.query(
            &Aabb {
                min: [0.0; 3],
                max: [1.0; 3],
            },
            |_| panic!(),
        );
        t.ray_pos_z([0.0; 3], |_| panic!());
        assert_eq!(t.nearest([0.0; 3], |_| 0.0), None);
    }

    #[test]
    fn large_parallel_build_and_par_self_pairs() {
        let mut bs = Vec::with_capacity(3000);
        for i in 0..3000u32 {
            let x = (i % 30) as f64;
            let y = ((i / 30) % 20) as f64;
            let z = (i / 600) as f64;
            bs.push(Aabb {
                min: [x, y, z],
                max: [x + 1.1, y + 1.1, z + 1.1],
            });
        }
        let bvh = Bvh::from_owned(bs.clone());
        assert_eq!(bvh.len(), 3000);
        assert!(bvh.bounds().is_some());
        let mut seq = Vec::new();
        bvh.self_pairs(|i, j| seq.push((i, j)));
        seq.sort_unstable();
        let mut par = bvh.par_self_pairs(|i, j| Some((i, j)));
        par.sort_unstable();
        assert_eq!(seq, par);
    }

    proptest! {
        #[test]
        fn query_matches_brute_force(bs in boxes(), q in boxes()) {
            let t = Bvh::new(&bs);
            for b in &q {
                let mut got = vec![];
                t.query(b, |i| got.push(i));
                got.sort_unstable();
                let want: Vec<u32> = (0..bs.len() as u32).filter(|&i| bs[i as usize].intersects(b)).collect();
                prop_assert_eq!(got, want);
            }
        }

        #[test]
        fn ray_pos_z_matches_brute_force(bs in boxes(), p in proptest::array::uniform3(-12.0..12.0f64)) {
            let t = Bvh::new(&bs);
            let mut got = vec![];
            t.ray_pos_z(p, |i| got.push(i));
            got.sort_unstable();
            let want: Vec<u32> = (0..bs.len() as u32)
                .filter(|&i| bs[i as usize].hit_pos_z(p))
                .collect();
            prop_assert_eq!(got, want);
        }

        #[test]
        fn pairs_match_brute_force(a in boxes(), b in boxes()) {
            let (ta, tb) = (Bvh::new(&a), Bvh::new(&b));
            let mut got = vec![];
            ta.pairs(&tb, |i, j| got.push((i, j)));
            got.sort_unstable();
            let mut want = vec![];
            for i in 0..a.len() {
                for j in 0..b.len() {
                    if a[i].intersects(&b[j]) {
                        want.push((i as u32, j as u32));
                    }
                }
            }
            prop_assert_eq!(got, want);
            let mut got = vec![];
            ta.self_pairs(|i, j| got.push((i, j)));
            got.sort_unstable();
            let mut want = vec![];
            for i in 0..a.len() {
                for j in i + 1..a.len() {
                    if a[i].intersects(&a[j]) {
                        want.push((i as u32, j as u32));
                    }
                }
            }
            prop_assert_eq!(got, want);
        }

        #[test]
        fn nearest_matches_brute_force(bs in boxes(), p in proptest::array::uniform3(-12.0..12.0f64)) {
            let t = Bvh::new(&bs);
            let got = t.nearest(p, |i| bs[i as usize].distance2(p));
            let want = (0..bs.len() as u32)
                .map(|i| (i, bs[i as usize].distance2(p)))
                .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            prop_assert_eq!(got, want);
        }

        #[test]
        fn ray_never_misses_a_box_it_crosses(bs in boxes(), o in proptest::array::uniform3(-12.0..12.0f64), d in proptest::array::uniform3(-1.0..1.0f64)) {
            let t = Bvh::new(&bs);
            let mut got = vec![];
            t.ray(o, d, f64::INFINITY, |i| got.push(i));
            for (i, b) in bs.iter().enumerate() {
                let inside_at = |s: f64| b.contains([o[0] + s * d[0], o[1] + s * d[1], o[2] + s * d[2]]);
                if (0..200).any(|k| inside_at(k as f64 * 0.25)) {
                    prop_assert!(got.contains(&(i as u32)));
                }
            }
        }
    }
}
