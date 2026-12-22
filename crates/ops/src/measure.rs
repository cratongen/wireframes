use rayon::prelude::*;
use wireframes_core::predicates::{collinear3, coords_in_robust_range};
use wireframes_core::topology::Shells;
use wireframes_core::validate::degenerate_mask;
use wireframes_core::vec3::{cross, det3, dot, face_normal, norm, norm2, normalize, scale, sub};
use wireframes_core::{EdgeMap, Error, Mesh, Result, validate};

pub(crate) const CHUNK: usize = 4096;

/// Rigorous fast-filter factor for `||e01 x e02||^2 > NONDEGEN_FACTOR * ||e01||^2 * ||e02||^2`
/// when coordinates are in the robust range (`[2^-120, 2^120]` or 0). The true
/// rounding-error upper bound is `<= 32 * eps^2 ~= 1.6e-30`; `1e-24` adds >5e5x
/// margin so passing the check mathematically proves non-collinearity.
const NONDEGEN_FACTOR: f64 = 1e-24;

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[inline]
pub(crate) fn neumaier_add(s: &mut f64, c: &mut f64, x: f64) {
    let t = *s + x;
    *c += if s.abs() >= x.abs() {
        (*s - t) + x
    } else {
        (x - t) + *s
    };
    *s = t;
}

pub(crate) fn neumaier<const K: usize>(items: impl Iterator<Item = [f64; K]>) -> [f64; K] {
    let mut s = [0.0; K];
    let mut c = [0.0; K];
    for x in items {
        for k in 0..K {
            neumaier_add(&mut s[k], &mut c[k], x[k]);
        }
    }
    std::array::from_fn(|k| s[k] + c[k])
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    use super::neumaier_add;

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn neumaier4(s: &mut __m256d, c: &mut __m256d, x: __m256d, sign_mask: __m256d) {
        let t = _mm256_add_pd(*s, x);
        let abs_s = _mm256_andnot_pd(sign_mask, *s);
        let abs_x = _mm256_andnot_pd(sign_mask, x);
        let cmp = _mm256_cmp_pd(abs_s, abs_x, _CMP_GE_OQ);
        let big = _mm256_blendv_pd(x, *s, cmp);
        let small = _mm256_blendv_pd(*s, x, cmp);
        let err = _mm256_add_pd(_mm256_sub_pd(big, t), small);
        *c = _mm256_add_pd(*c, err);
        *s = t;
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn reduce4(s: __m256d, c: __m256d) -> (f64, f64) {
        unsafe {
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), _mm256_add_pd(s, c));
            let mut rs = 0.0;
            let mut rc = 0.0;
            for &x in &lanes {
                neumaier_add(&mut rs, &mut rc, x);
            }
            (rs, rc)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn load_shifted_4(
        verts: &[[f64; 3]],
        tris: &[[u32; 3]],
        i: usize,
        ox: __m256d,
        oy: __m256d,
        oz: __m256d,
    ) -> ([__m256d; 3], [__m256d; 3], [__m256d; 3]) {
        unsafe {
            let t0 = *tris.get_unchecked(i);
            let t1 = *tris.get_unchecked(i + 1);
            let t2 = *tris.get_unchecked(i + 2);
            let t3 = *tris.get_unchecked(i + 3);
            let a0 = *verts.get_unchecked(t0[0] as usize);
            let a1 = *verts.get_unchecked(t1[0] as usize);
            let a2 = *verts.get_unchecked(t2[0] as usize);
            let a3 = *verts.get_unchecked(t3[0] as usize);
            let b0 = *verts.get_unchecked(t0[1] as usize);
            let b1 = *verts.get_unchecked(t1[1] as usize);
            let b2 = *verts.get_unchecked(t2[1] as usize);
            let b3 = *verts.get_unchecked(t3[1] as usize);
            let c0 = *verts.get_unchecked(t0[2] as usize);
            let c1 = *verts.get_unchecked(t1[2] as usize);
            let c2 = *verts.get_unchecked(t2[2] as usize);
            let c3 = *verts.get_unchecked(t3[2] as usize);

            let a = [
                _mm256_sub_pd(_mm256_set_pd(a3[0], a2[0], a1[0], a0[0]), ox),
                _mm256_sub_pd(_mm256_set_pd(a3[1], a2[1], a1[1], a0[1]), oy),
                _mm256_sub_pd(_mm256_set_pd(a3[2], a2[2], a1[2], a0[2]), oz),
            ];
            let b = [
                _mm256_sub_pd(_mm256_set_pd(b3[0], b2[0], b1[0], b0[0]), ox),
                _mm256_sub_pd(_mm256_set_pd(b3[1], b2[1], b1[1], b0[1]), oy),
                _mm256_sub_pd(_mm256_set_pd(b3[2], b2[2], b1[2], b0[2]), oz),
            ];
            let c = [
                _mm256_sub_pd(_mm256_set_pd(c3[0], c2[0], c1[0], c0[0]), ox),
                _mm256_sub_pd(_mm256_set_pd(c3[1], c2[1], c1[1], c0[1]), oy),
                _mm256_sub_pd(_mm256_set_pd(c3[2], c2[2], c1[2], c0[2]), oz),
            ];
            (a, b, c)
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn chunk_sum_by_avx2<const K: usize>(
        start: usize,
        end: usize,
        f: &(impl Fn(usize) -> [f64; K] + Sync),
    ) -> [f64; K] {
        unsafe {
            let zero = _mm256_setzero_pd();
            let sign_mask = _mm256_set1_pd(-0.0);
            let mut s = [zero; K];
            let mut c = [zero; K];
            let mut i = start;
            let limit = start + ((end - start) & !3);
            while i < limit {
                let x0 = f(i);
                let x1 = f(i + 1);
                let x2 = f(i + 2);
                let x3 = f(i + 3);
                for k in 0..K {
                    let vx = _mm256_set_pd(x3[k], x2[k], x1[k], x0[k]);
                    neumaier4(&mut s[k], &mut c[k], vx, sign_mask);
                }
                i += 4;
            }
            let mut rs = [0.0f64; K];
            let mut rc = [0.0f64; K];
            for k in 0..K {
                let (sk, ck) = reduce4(s[k], c[k]);
                rs[k] = sk;
                rc[k] = ck;
            }
            while i < end {
                let x = f(i);
                for k in 0..K {
                    neumaier_add(&mut rs[k], &mut rc[k], x[k]);
                }
                i += 1;
            }
            std::array::from_fn(|k| rs[k] + rc[k])
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn chunk_area2_avx2(
        verts: &[[f64; 3]],
        tris: &[[u32; 3]],
        o: [f64; 3],
        start: usize,
        end: usize,
    ) -> f64 {
        unsafe {
            let ox = _mm256_set1_pd(o[0]);
            let oy = _mm256_set1_pd(o[1]);
            let oz = _mm256_set1_pd(o[2]);
            let sign_mask = _mm256_set1_pd(-0.0);
            let mut s = _mm256_setzero_pd();
            let mut c = _mm256_setzero_pd();
            let mut i = start;
            let limit = start + ((end - start) & !3);
            while i < limit {
                let (a, b, p) = load_shifted_4(verts, tris, i, ox, oy, oz);
                let e1x = _mm256_sub_pd(b[0], a[0]);
                let e1y = _mm256_sub_pd(b[1], a[1]);
                let e1z = _mm256_sub_pd(b[2], a[2]);
                let e2x = _mm256_sub_pd(p[0], a[0]);
                let e2y = _mm256_sub_pd(p[1], a[1]);
                let e2z = _mm256_sub_pd(p[2], a[2]);
                let nx = _mm256_sub_pd(_mm256_mul_pd(e1y, e2z), _mm256_mul_pd(e1z, e2y));
                let ny = _mm256_sub_pd(_mm256_mul_pd(e1z, e2x), _mm256_mul_pd(e1x, e2z));
                let nz = _mm256_sub_pd(_mm256_mul_pd(e1x, e2y), _mm256_mul_pd(e1y, e2x));
                let len2 = _mm256_fmadd_pd(nx, nx, _mm256_fmadd_pd(ny, ny, _mm256_mul_pd(nz, nz)));
                let a2 = _mm256_sqrt_pd(len2);
                neumaier4(&mut s, &mut c, a2, sign_mask);
                i += 4;
            }
            let (mut rs, mut rc) = reduce4(s, c);
            while i < end {
                let t = *tris.get_unchecked(i);
                let ca = wireframes_core::vec3::sub(*verts.get_unchecked(t[0] as usize), o);
                let cb = wireframes_core::vec3::sub(*verts.get_unchecked(t[1] as usize), o);
                let cc = wireframes_core::vec3::sub(*verts.get_unchecked(t[2] as usize), o);
                neumaier_add(
                    &mut rs,
                    &mut rc,
                    wireframes_core::vec3::norm(wireframes_core::vec3::face_normal([ca, cb, cc])),
                );
                i += 1;
            }
            rs + rc
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn chunk_det3_avx2(
        verts: &[[f64; 3]],
        tris: &[[u32; 3]],
        degenerate: &[bool],
        o: [f64; 3],
        start: usize,
        end: usize,
    ) -> f64 {
        unsafe {
            let ox = _mm256_set1_pd(o[0]);
            let oy = _mm256_set1_pd(o[1]);
            let oz = _mm256_set1_pd(o[2]);
            let sign_mask = _mm256_set1_pd(-0.0);
            let mut s = _mm256_setzero_pd();
            let mut c = _mm256_setzero_pd();
            let mut i = start;
            let limit = start + ((end - start) & !3);
            while i < limit {
                let (a, b, p) = load_shifted_4(verts, tris, i, ox, oy, oz);
                // Use separate mul+sub (not fmsub) so cross(c, b) == -cross(b, c) bit-for-bit,
                // guaranteeing volume(&flip(&m)) == -volume(&m) exactly.
                let cx = _mm256_sub_pd(_mm256_mul_pd(b[1], p[2]), _mm256_mul_pd(b[2], p[1]));
                let cy = _mm256_sub_pd(_mm256_mul_pd(b[2], p[0]), _mm256_mul_pd(b[0], p[2]));
                let cz = _mm256_sub_pd(_mm256_mul_pd(b[0], p[1]), _mm256_mul_pd(b[1], p[0]));
                let mut w =
                    _mm256_fmadd_pd(a[0], cx, _mm256_fmadd_pd(a[1], cy, _mm256_mul_pd(a[2], cz)));
                if *degenerate.get_unchecked(i)
                    | *degenerate.get_unchecked(i + 1)
                    | *degenerate.get_unchecked(i + 2)
                    | *degenerate.get_unchecked(i + 3)
                {
                    let m = _mm256_set_pd(
                        if *degenerate.get_unchecked(i + 3) {
                            0.0
                        } else {
                            1.0
                        },
                        if *degenerate.get_unchecked(i + 2) {
                            0.0
                        } else {
                            1.0
                        },
                        if *degenerate.get_unchecked(i + 1) {
                            0.0
                        } else {
                            1.0
                        },
                        if *degenerate.get_unchecked(i) {
                            0.0
                        } else {
                            1.0
                        },
                    );
                    w = _mm256_mul_pd(w, m);
                }
                neumaier4(&mut s, &mut c, w, sign_mask);
                i += 4;
            }
            let (mut rs, mut rc) = reduce4(s, c);
            while i < end {
                if !*degenerate.get_unchecked(i) {
                    let t = *tris.get_unchecked(i);
                    let ca = wireframes_core::vec3::sub(*verts.get_unchecked(t[0] as usize), o);
                    let cb = wireframes_core::vec3::sub(*verts.get_unchecked(t[1] as usize), o);
                    let cc = wireframes_core::vec3::sub(*verts.get_unchecked(t[2] as usize), o);
                    neumaier_add(&mut rs, &mut rc, wireframes_core::vec3::det3([ca, cb, cc]));
                }
                i += 1;
            }
            rs + rc
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn chunk_vol_centroid_avx2(
        verts: &[[f64; 3]],
        tris: &[[u32; 3]],
        degenerate: &[bool],
        o: [f64; 3],
        start: usize,
        end: usize,
    ) -> [f64; 4] {
        unsafe {
            let ox = _mm256_set1_pd(o[0]);
            let oy = _mm256_set1_pd(o[1]);
            let oz = _mm256_set1_pd(o[2]);
            let sign_mask = _mm256_set1_pd(-0.0);
            let zero = _mm256_setzero_pd();
            let mut s = [zero; 4];
            let mut c = [zero; 4];
            let mut i = start;
            let limit = start + ((end - start) & !3);
            while i < limit {
                let (a, b, p) = load_shifted_4(verts, tris, i, ox, oy, oz);
                let cx = _mm256_sub_pd(_mm256_mul_pd(b[1], p[2]), _mm256_mul_pd(b[2], p[1]));
                let cy = _mm256_sub_pd(_mm256_mul_pd(b[2], p[0]), _mm256_mul_pd(b[0], p[2]));
                let cz = _mm256_sub_pd(_mm256_mul_pd(b[0], p[1]), _mm256_mul_pd(b[1], p[0]));
                let mut w =
                    _mm256_fmadd_pd(a[0], cx, _mm256_fmadd_pd(a[1], cy, _mm256_mul_pd(a[2], cz)));
                if *degenerate.get_unchecked(i)
                    | *degenerate.get_unchecked(i + 1)
                    | *degenerate.get_unchecked(i + 2)
                    | *degenerate.get_unchecked(i + 3)
                {
                    let m = _mm256_set_pd(
                        if *degenerate.get_unchecked(i + 3) {
                            0.0
                        } else {
                            1.0
                        },
                        if *degenerate.get_unchecked(i + 2) {
                            0.0
                        } else {
                            1.0
                        },
                        if *degenerate.get_unchecked(i + 1) {
                            0.0
                        } else {
                            1.0
                        },
                        if *degenerate.get_unchecked(i) {
                            0.0
                        } else {
                            1.0
                        },
                    );
                    w = _mm256_mul_pd(w, m);
                }
                let sx = _mm256_mul_pd(w, _mm256_add_pd(_mm256_add_pd(a[0], b[0]), p[0]));
                let sy = _mm256_mul_pd(w, _mm256_add_pd(_mm256_add_pd(a[1], b[1]), p[1]));
                let sz = _mm256_mul_pd(w, _mm256_add_pd(_mm256_add_pd(a[2], b[2]), p[2]));
                neumaier4(&mut s[0], &mut c[0], sx, sign_mask);
                neumaier4(&mut s[1], &mut c[1], sy, sign_mask);
                neumaier4(&mut s[2], &mut c[2], sz, sign_mask);
                neumaier4(&mut s[3], &mut c[3], w, sign_mask);
                i += 4;
            }
            let mut rs = [0.0f64; 4];
            let mut rc = [0.0f64; 4];
            for k in 0..4 {
                let (sk, ck) = reduce4(s[k], c[k]);
                rs[k] = sk;
                rc[k] = ck;
            }
            while i < end {
                if !*degenerate.get_unchecked(i) {
                    let t = *tris.get_unchecked(i);
                    let ca = wireframes_core::vec3::sub(*verts.get_unchecked(t[0] as usize), o);
                    let cb = wireframes_core::vec3::sub(*verts.get_unchecked(t[1] as usize), o);
                    let cc = wireframes_core::vec3::sub(*verts.get_unchecked(t[2] as usize), o);
                    let w = wireframes_core::vec3::det3([ca, cb, cc]);
                    if w != 0.0 {
                        neumaier_add(&mut rs[0], &mut rc[0], w * (ca[0] + cb[0] + cc[0]));
                        neumaier_add(&mut rs[1], &mut rc[1], w * (ca[1] + cb[1] + cc[1]));
                        neumaier_add(&mut rs[2], &mut rc[2], w * (ca[2] + cb[2] + cc[2]));
                        neumaier_add(&mut rs[3], &mut rc[3], w);
                    }
                }
                i += 1;
            }
            std::array::from_fn(|k| rs[k] + rc[k])
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn chunk_area_centroid_avx2(
        verts: &[[f64; 3]],
        tris: &[[u32; 3]],
        o: [f64; 3],
        start: usize,
        end: usize,
    ) -> [f64; 4] {
        unsafe {
            let ox = _mm256_set1_pd(o[0]);
            let oy = _mm256_set1_pd(o[1]);
            let oz = _mm256_set1_pd(o[2]);
            let sign_mask = _mm256_set1_pd(-0.0);
            let zero = _mm256_setzero_pd();
            let mut s = [zero; 4];
            let mut c = [zero; 4];
            let mut i = start;
            let limit = start + ((end - start) & !3);
            while i < limit {
                let (a, b, p) = load_shifted_4(verts, tris, i, ox, oy, oz);
                let e1x = _mm256_sub_pd(b[0], a[0]);
                let e1y = _mm256_sub_pd(b[1], a[1]);
                let e1z = _mm256_sub_pd(b[2], a[2]);
                let e2x = _mm256_sub_pd(p[0], a[0]);
                let e2y = _mm256_sub_pd(p[1], a[1]);
                let e2z = _mm256_sub_pd(p[2], a[2]);
                let nx = _mm256_sub_pd(_mm256_mul_pd(e1y, e2z), _mm256_mul_pd(e1z, e2y));
                let ny = _mm256_sub_pd(_mm256_mul_pd(e1z, e2x), _mm256_mul_pd(e1x, e2z));
                let nz = _mm256_sub_pd(_mm256_mul_pd(e1x, e2y), _mm256_mul_pd(e1y, e2x));
                let len2 = _mm256_fmadd_pd(nx, nx, _mm256_fmadd_pd(ny, ny, _mm256_mul_pd(nz, nz)));
                let w = _mm256_sqrt_pd(len2);
                let sx = _mm256_mul_pd(w, _mm256_add_pd(_mm256_add_pd(a[0], b[0]), p[0]));
                let sy = _mm256_mul_pd(w, _mm256_add_pd(_mm256_add_pd(a[1], b[1]), p[1]));
                let sz = _mm256_mul_pd(w, _mm256_add_pd(_mm256_add_pd(a[2], b[2]), p[2]));
                neumaier4(&mut s[0], &mut c[0], sx, sign_mask);
                neumaier4(&mut s[1], &mut c[1], sy, sign_mask);
                neumaier4(&mut s[2], &mut c[2], sz, sign_mask);
                neumaier4(&mut s[3], &mut c[3], w, sign_mask);
                i += 4;
            }
            let mut rs = [0.0f64; 4];
            let mut rc = [0.0f64; 4];
            for k in 0..4 {
                let (sk, ck) = reduce4(s[k], c[k]);
                rs[k] = sk;
                rc[k] = ck;
            }
            while i < end {
                let t = *tris.get_unchecked(i);
                let ca = wireframes_core::vec3::sub(*verts.get_unchecked(t[0] as usize), o);
                let cb = wireframes_core::vec3::sub(*verts.get_unchecked(t[1] as usize), o);
                let cc = wireframes_core::vec3::sub(*verts.get_unchecked(t[2] as usize), o);
                let w =
                    wireframes_core::vec3::norm(wireframes_core::vec3::face_normal([ca, cb, cc]));
                if w != 0.0 {
                    neumaier_add(&mut rs[0], &mut rc[0], w * (ca[0] + cb[0] + cc[0]));
                    neumaier_add(&mut rs[1], &mut rc[1], w * (ca[1] + cb[1] + cc[1]));
                    neumaier_add(&mut rs[2], &mut rc[2], w * (ca[2] + cb[2] + cc[2]));
                    neumaier_add(&mut rs[3], &mut rc[3], w);
                }
                i += 1;
            }
            std::array::from_fn(|k| rs[k] + rc[k])
        }
    }
}

fn reduce_chunks<const K: usize>(
    n: usize,
    chunk_fn: impl Fn(usize, usize) -> [f64; K] + Sync,
) -> [f64; K] {
    if n == 0 {
        return [0.0; K];
    }
    let n_chunks = n.div_ceil(CHUNK);
    if n_chunks == 1 {
        return chunk_fn(0, n);
    }
    let partials: Vec<[f64; K]> = (0..n_chunks)
        .into_par_iter()
        .map(|c| chunk_fn(c * CHUNK, n.min((c + 1) * CHUNK)))
        .collect();
    neumaier(partials.into_iter())
}

/// Sum of `f(0..n)` in fixed chunks of 4096 with Neumaier compensation, chunk
/// partials added in chunk order, so the result does not depend on thread count.
pub(crate) fn sum_by<const K: usize>(n: usize, f: impl Fn(usize) -> [f64; K] + Sync) -> [f64; K] {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return reduce_chunks(n, |start, end| unsafe {
            simd::chunk_sum_by_avx2(start, end, &f)
        });
    }
    reduce_chunks(n, |start, end| neumaier((start..end).map(&f)))
}

fn origin(mesh: &Mesh) -> [f64; 3] {
    mesh.bounds().map_or([0.0; 3], |b| b.min)
}

fn local_corners(mesh: &Mesh, f: usize, o: [f64; 3]) -> [[f64; 3]; 3] {
    mesh.corners(f as u32).map(|p| sub(p, o))
}

fn area2(c: [[f64; 3]; 3]) -> f64 {
    norm(face_normal(c))
}

#[inline]
fn unit_normal_of_tri(v: &[[f64; 3]], t: [u32; 3], robust_all: bool) -> [f64; 3] {
    if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
        return [0.0; 3];
    }
    let a = v[t[0] as usize];
    let b = v[t[1] as usize];
    let c = v[t[2] as usize];
    let e01 = sub(b, a);
    let e02 = sub(c, a);
    let n = cross(e01, e02);
    let len2 = dot(n, n);
    if robust_all && len2 > NONDEGEN_FACTOR * norm2(e01) * norm2(e02) {
        return scale(n, 1.0 / len2.sqrt());
    }
    if collinear3(a, b, c) {
        [0.0; 3]
    } else {
        normalize(n)
    }
}

pub fn area(mesh: &Mesh) -> f64 {
    let nf = mesh.n_faces();
    if nf == 0 {
        return 0.0;
    }
    let o = origin(mesh);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let verts = mesh.vertices();
        let tris = mesh.triangles();
        let s = reduce_chunks(nf, |start, end| {
            [unsafe { simd::chunk_area2_avx2(verts, tris, o, start, end) }]
        });
        return 0.5 * s[0];
    }
    0.5 * sum_by(nf, |f| [area2(local_corners(mesh, f, o))])[0]
}

pub fn face_areas(mesh: &Mesh) -> Vec<f64> {
    let verts = mesh.vertices();
    let tris = mesh.triangles();
    let one = |&[a, b, c]: &[u32; 3]| {
        0.5 * area2([verts[a as usize], verts[b as usize], verts[c as usize]])
    };
    if tris.len() >= CHUNK {
        tris.par_iter().map(one).collect()
    } else {
        tris.iter().map(one).collect()
    }
}

/// Unit normals; `[0, 0, 0]` for degenerate faces.
pub fn face_normals(mesh: &Mesh) -> Vec<[f64; 3]> {
    let v = mesh.vertices();
    let tris = mesh.triangles();
    let robust_all = coords_in_robust_range(v);
    if tris.len() >= CHUNK {
        tris.par_iter()
            .map(|&t| unit_normal_of_tri(v, t, robust_all))
            .collect()
    } else {
        tris.iter()
            .map(|&t| unit_normal_of_tri(v, t, robust_all))
            .collect()
    }
}

pub fn face_centroids(mesh: &Mesh) -> Vec<[f64; 3]> {
    let verts = mesh.vertices();
    let tris = mesh.triangles();
    let one = |&[ia, ib, ic]: &[u32; 3]| {
        let (a, b, c) = (verts[ia as usize], verts[ib as usize], verts[ic as usize]);
        std::array::from_fn(|k| a[k] + ((b[k] - a[k]) + (c[k] - a[k])) / 3.0)
    };
    if tris.len() >= CHUNK {
        tris.par_iter().map(one).collect()
    } else {
        tris.iter().map(one).collect()
    }
}

#[inline]
fn face_normal_and_angles(v: &[[f64; 3]], t: [u32; 3], robust_all: bool) -> ([f64; 3], [f64; 3]) {
    if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
        return ([0.0; 3], [0.0; 3]);
    }
    let p0 = v[t[0] as usize];
    let p1 = v[t[1] as usize];
    let p2 = v[t[2] as usize];
    let e01 = sub(p1, p0);
    let e02 = sub(p2, p0);
    let n_raw = cross(e01, e02);
    let len2 = dot(n_raw, n_raw);
    if !(robust_all && len2 > NONDEGEN_FACTOR * norm2(e01) * norm2(e02)) && collinear3(p0, p1, p2) {
        return ([0.0; 3], [0.0; 3]);
    }
    let area2 = len2.sqrt();
    if area2 == 0.0 {
        return ([0.0; 3], [0.0; 3]);
    }
    let e12 = sub(p2, p1);
    let w = [
        area2.atan2(dot(e01, e02)),
        area2.atan2(-dot(e12, e01)),
        area2.atan2(dot(e02, e12)),
    ];
    (scale(n_raw, 1.0 / area2), w)
}

/// Angle-weighted unit normals; `[0, 0, 0]` for isolated vertices.
pub fn vertex_normals(mesh: &Mesh) -> Vec<[f64; 3]> {
    let v = mesh.vertices();
    let tris = mesh.triangles();
    let nv = v.len();
    let robust_all = coords_in_robust_range(v);
    let mut acc = vec![[0.0; 3]; nv];
    if tris.len() >= CHUNK {
        let contribs: Vec<([f64; 3], [f64; 3])> = tris
            .par_iter()
            .map(|&t| face_normal_and_angles(v, t, robust_all))
            .collect();
        for (t, (n, w)) in tris.iter().zip(contribs) {
            if n == [0.0; 3] {
                continue;
            }
            for k in 0..3 {
                let dst = &mut acc[t[k] as usize];
                let wk = w[k];
                dst[0] += wk * n[0];
                dst[1] += wk * n[1];
                dst[2] += wk * n[2];
            }
        }
    } else {
        for &t in tris {
            let (n, w) = face_normal_and_angles(v, t, robust_all);
            if n == [0.0; 3] {
                continue;
            }
            for k in 0..3 {
                let dst = &mut acc[t[k] as usize];
                let wk = w[k];
                dst[0] += wk * n[0];
                dst[1] += wk * n[1];
                dst[2] += wk * n[2];
            }
        }
    }
    if nv >= CHUNK {
        acc.par_iter_mut().for_each(|n| *n = normalize(*n));
    } else {
        for n in &mut acc {
            *n = normalize(*n);
        }
    }
    acc
}

/// Per face `(dip, dip direction)` in degrees: dip 0 to 90, direction 0 to 360
/// clockwise from `+y`; NaN direction for horizontal faces.
pub fn dip(mesh: &Mesh) -> Vec<(f64, f64)> {
    let v = mesh.vertices();
    let tris = mesh.triangles();
    let robust_all = coords_in_robust_range(v);
    let one = |&t: &[u32; 3]| {
        let n = unit_normal_of_tri(v, t, robust_all);
        if n == [0.0; 3] {
            return (f64::NAN, f64::NAN);
        }
        let up = if n[2] < 0.0 { n.map(|x| -x) } else { n };
        let dip = up[0].hypot(up[1]).atan2(up[2]).to_degrees();
        let direction = if up[0] == 0.0 && up[1] == 0.0 {
            f64::NAN
        } else {
            let d = up[0].atan2(up[1]).to_degrees().rem_euclid(360.0);
            if d < 360.0 { d } else { 0.0 }
        };
        (dip, direction)
    };
    if tris.len() >= CHUNK {
        tris.par_iter().map(one).collect()
    } else {
        tris.iter().map(one).collect()
    }
}

/// `InvalidMesh` unless every edge of the non-degenerate faces has exactly two
/// faces that traverse it in opposite directions. A mesh with no faces is the
/// empty solid, as a boolean returns it.
pub(crate) fn check_closed_oriented(mesh: &Mesh, what: &str) -> Result<Vec<bool>> {
    if mesh.n_faces() == 0 {
        return Ok(vec![]);
    }
    let degenerate = degenerate_mask(mesh);
    let edges = EdgeMap::new(mesh, Some(&degenerate));
    let shells = Shells::new(mesh, &edges);
    let ok = shells.count > 0 && shells.closed_oriented(mesh, &edges).into_iter().all(|c| c);
    if ok {
        Ok(degenerate)
    } else {
        Err(Error::InvalidMesh {
            context: format!("{what} needs a closed, consistently wound mesh"),
            report: Box::new(validate(mesh, 0.0)?),
        })
    }
}

/// Signed volume; `InvalidMesh` unless closed and consistently wound.
pub fn volume(mesh: &Mesh) -> Result<f64> {
    let degenerate = check_closed_oriented(mesh, "volume")?;
    let nf = mesh.n_faces();
    if nf == 0 {
        return Ok(0.0);
    }
    let o = origin(mesh);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let verts = mesh.vertices();
        let tris = mesh.triangles();
        let s = reduce_chunks(nf, |start, end| {
            [unsafe { simd::chunk_det3_avx2(verts, tris, &degenerate, o, start, end) }]
        });
        return Ok(s[0] / 6.0);
    }
    let s = sum_by(nf, |f| {
        if degenerate[f] {
            [0.0]
        } else {
            [det3(local_corners(mesh, f, o))]
        }
    });
    Ok(s[0] / 6.0)
}

fn volume_centroid_sums(mesh: &Mesh, degenerate: &[bool], o: [f64; 3]) -> [f64; 4] {
    let nf = mesh.n_faces();
    if nf == 0 {
        return [0.0; 4];
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let verts = mesh.vertices();
        let tris = mesh.triangles();
        return reduce_chunks(nf, |start, end| unsafe {
            simd::chunk_vol_centroid_avx2(verts, tris, degenerate, o, start, end)
        });
    }
    sum_by(nf, |f| {
        if degenerate[f] {
            return [0.0; 4];
        }
        let c = local_corners(mesh, f, o);
        let w = det3(c);
        if w == 0.0 {
            return [0.0; 4];
        }
        [
            w * (c[0][0] + c[1][0] + c[2][0]),
            w * (c[0][1] + c[1][1] + c[2][1]),
            w * (c[0][2] + c[1][2] + c[2][2]),
            w,
        ]
    })
}

/// Signed volume and volume centroid in a single pass; same preconditions as `centroid`.
pub fn volume_and_centroid(mesh: &Mesh) -> Result<(f64, [f64; 3])> {
    let degenerate = check_closed_oriented(mesh, "volume_and_centroid")?;
    let o = origin(mesh);
    let s = volume_centroid_sums(mesh, &degenerate, o);
    if s[3] == 0.0 {
        return Err(Error::invalid("centroid needs a non-zero volume, got 0"));
    }
    let vol = s[3] / 6.0;
    let c = std::array::from_fn(|k| o[k] + s[k] / (4.0 * s[3]));
    Ok((vol, c))
}

/// Volume centroid, same precondition as `volume`; `InvalidInput` when the volume is 0.
pub fn centroid(mesh: &Mesh) -> Result<[f64; 3]> {
    let degenerate = check_closed_oriented(mesh, "centroid")?;
    let o = origin(mesh);
    let s = volume_centroid_sums(mesh, &degenerate, o);
    if s[3] == 0.0 {
        return Err(Error::invalid("centroid needs a non-zero volume, got 0"));
    }
    Ok(std::array::from_fn(|k| o[k] + s[k] / (4.0 * s[3])))
}

/// `None` when the area is 0.
pub fn area_centroid(mesh: &Mesh) -> Option<[f64; 3]> {
    let nf = mesh.n_faces();
    if nf == 0 {
        return None;
    }
    let o = origin(mesh);
    let s = {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            let verts = mesh.vertices();
            let tris = mesh.triangles();
            reduce_chunks(nf, |start, end| unsafe {
                simd::chunk_area_centroid_avx2(verts, tris, o, start, end)
            })
        } else {
            sum_by(nf, |f| {
                let c = local_corners(mesh, f, o);
                let w = area2(c);
                if w == 0.0 {
                    return [0.0; 4];
                }
                [
                    w * (c[0][0] + c[1][0] + c[2][0]),
                    w * (c[0][1] + c[1][1] + c[2][1]),
                    w * (c[0][2] + c[1][2] + c[2][2]),
                    w,
                ]
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            sum_by(nf, |f| {
                let c = local_corners(mesh, f, o);
                let w = area2(c);
                if w == 0.0 {
                    return [0.0; 4];
                }
                [
                    w * (c[0][0] + c[1][0] + c[2][0]),
                    w * (c[0][1] + c[1][1] + c[2][1]),
                    w * (c[0][2] + c[1][2] + c[2][2]),
                    w,
                ]
            })
        }
    };
    (s[3] != 0.0).then(|| std::array::from_fn(|k| o[k] + s[k] / (3.0 * s[3])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use wireframes_core::fixtures::{self, broken};

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * 1f64.max(a.abs()).max(b.abs())
    }

    #[test]
    fn the_empty_solid_has_no_volume_and_no_centroid() {
        assert_eq!(volume(&Mesh::empty()).unwrap(), 0.0);
        assert!(centroid(&Mesh::empty()).is_err());
        assert!(volume(&fixtures::open_cube()).is_err());
    }

    #[test]
    fn dip_direction_stays_below_360() {
        let m = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 1e-17], [0.0, 1.0, -1.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let (d, dir) = dip(&m)[0];
        assert!((d - 45.0).abs() < 1e-9);
        assert!((0.0..360.0).contains(&dir), "dip direction {dir}");
    }

    #[test]
    fn box_measures_match_analytic_values() {
        let m = fixtures::box_mesh([1.0, 2.0, 3.0], [3.0, 5.0, 7.0]);
        assert!(close(volume(&m).unwrap(), 24.0));
        assert!(close(area(&m), 2.0 * (6.0 + 8.0 + 12.0)));
        let c = centroid(&m).unwrap();
        for (a, b) in c.iter().zip([2.0, 3.5, 5.0]) {
            assert!(close(*a, b));
        }
        let c = area_centroid(&m).unwrap();
        for (a, b) in c.iter().zip([2.0, 3.5, 5.0]) {
            assert!(close(*a, b));
        }
    }

    #[test]
    fn divergence_volume_matches_analytic_solids() {
        assert!(close(volume(&fixtures::tetrahedron()).unwrap(), 1.0 / 6.0));
        assert!(close(volume(&fixtures::cube()).unwrap(), 1.0));
        assert!(close(volume(&fixtures::nested_shells()).unwrap(), 26.0));
        let c = centroid(&fixtures::tetrahedron()).unwrap();
        for x in c {
            assert!(close(x, 0.25));
        }
        let s = fixtures::sphere(4);
        let v = volume(&s).unwrap();
        let exact = 4.0 / 3.0 * std::f64::consts::PI;
        assert!(v < exact && (exact - v) / exact < 5e-3, "{v}");
        let t = fixtures::torus(96, 48);
        let v = volume(&t).unwrap();
        let exact = 2.0 * std::f64::consts::PI.powi(2) * 2.0 * 0.25;
        assert!(((exact - v) / exact).abs() < 5e-3, "{v}");
    }

    #[test]
    fn volume_refuses_open_or_inconsistent_meshes() {
        for m in [fixtures::open_cube(), broken::flipped_face()] {
            assert!(matches!(volume(&m), Err(Error::InvalidMesh { .. })));
            assert!(matches!(centroid(&m), Err(Error::InvalidMesh { .. })));
        }
        assert!(close(volume(&broken::inward_cube()).unwrap(), -1.0));
    }

    #[test]
    fn normals_dip_and_centroids() {
        let m = fixtures::cube();
        for (n, d) in face_normals(&m).iter().zip(dip(&m)) {
            assert!((norm(*n) - 1.0).abs() < 1e-12);
            if n[2].abs() == 1.0 {
                assert_eq!(d.0, 0.0);
                assert!(d.1.is_nan());
            } else {
                assert!(close(d.0, 90.0));
            }
        }
        let tilted = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, -1.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let (d, az) = dip(&tilted)[0];
        assert!(close(d, 45.0) && close(az, 0.0), "{d} {az}");
        let east = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let (d, az) = dip(&east)[0];
        assert!(close(d, 45.0) && close(az, 90.0), "{d} {az}");
        for n in vertex_normals(&m) {
            for x in n {
                assert!(close(x.abs(), 1.0 / 3f64.sqrt()));
            }
        }
        assert_eq!(vertex_normals(&broken::unused_vertex())[8], [0.0; 3]);
        assert_eq!(face_normals(&broken::degenerate_face())[12], [0.0; 3]);
        let fc = face_centroids(&fixtures::tetrahedron());
        assert_eq!(fc.len(), 4);
        assert!(area_centroid(&Mesh::empty()).is_none());
    }

    fn quantized(m: &Mesh) -> Mesh {
        let q = |x: f64| (x * 1048576.0).round() / 1048576.0;
        let v = m.vertices().iter().map(|p| p.map(q)).collect();
        m.clone().with_vertices(v).unwrap()
    }

    #[test]
    fn volume_survives_utm_sized_coordinates() {
        let s = quantized(&fixtures::sphere(3));
        let far = fixtures::translated(&s, [524288.0, 7340032.0, 1024.0]);
        let (a, b) = (volume(&s).unwrap(), volume(&far).unwrap());
        assert!(close(a, b), "{a} {b}");
        let (ca, cb) = (centroid(&s).unwrap(), centroid(&far).unwrap());
        assert!((cb[1] - 7340032.0 - ca[1]).abs() < 1e-9);
    }

    #[test]
    fn sums_do_not_depend_on_thread_count() {
        let s = fixtures::translated(&fixtures::sphere(5), [500000.25, 7500000.5, 800.0]);
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                (
                    volume(&s).unwrap(),
                    area(&s),
                    volume_and_centroid(&s).unwrap(),
                )
            });
        let many = rayon::ThreadPoolBuilder::new()
            .num_threads(7)
            .build()
            .unwrap()
            .install(|| {
                (
                    volume(&s).unwrap(),
                    area(&s),
                    volume_and_centroid(&s).unwrap(),
                )
            });
        assert_eq!(one.0.to_bits(), many.0.to_bits());
        assert_eq!(one.1.to_bits(), many.1.to_bits());
        assert_eq!(one.2.0.to_bits(), many.2.0.to_bits());
        for k in 0..3 {
            assert_eq!(one.2.1[k].to_bits(), many.2.1[k].to_bits());
        }
        assert!(close(one.2.0, one.0));
        let c = centroid(&s).unwrap();
        for k in 0..3 {
            assert_eq!(one.2.1[k].to_bits(), c[k].to_bits());
        }
        let ac = area_centroid(&s).unwrap();
        for (a, b) in ac.iter().zip([500000.25, 7500000.5, 800.0]) {
            assert!((a - b).abs() < 1e-6, "{ac:?}");
        }
        let vn = vertex_normals(&s);
        assert_eq!(vn.len(), s.n_vertices());
        assert!(vn.iter().all(|n| (norm(*n) - 1.0).abs() < 1e-12));
        let d = dip(&s);
        assert_eq!(d.len(), s.n_faces());
        assert!(
            d.iter()
                .all(|&(dip_deg, _)| (0.0..=90.0).contains(&dip_deg))
        );
    }

    proptest! {
        #[test]
        fn box_volume_area_centroid_are_analytic(
            min in proptest::array::uniform3(-1000i32..1000),
            size in proptest::array::uniform3(1i32..500),
        ) {
            let lo = min.map(|x| x as f64 / 8.0);
            let d = size.map(|x| x as f64 / 16.0);
            let m = fixtures::box_mesh(lo, [lo[0] + d[0], lo[1] + d[1], lo[2] + d[2]]);
            prop_assert!(close(volume(&m).unwrap(), d[0] * d[1] * d[2]));
            prop_assert!(close(area(&m), 2.0 * (d[0] * d[1] + d[1] * d[2] + d[0] * d[2])));
            let c = centroid(&m).unwrap();
            for k in 0..3 {
                prop_assert!(close(c[k], lo[k] + d[k] / 2.0));
            }
        }

        #[test]
        fn volume_is_translation_invariant_and_flips_sign(
            d in proptest::array::uniform3(-(1i64 << 31)..(1i64 << 31)),
            sub in 0u32..3,
        ) {
            let s = quantized(&fixtures::sphere(sub));
            let shift = d.map(|x| x as f64 / 256.0);
            let far = fixtures::translated(&s, shift);
            let (a, b) = (volume(&s).unwrap(), volume(&far).unwrap());
            prop_assert!(close(a, b), "{} {}", a, b);
            prop_assert!(close(volume(&fixtures::flipped(&far)).unwrap(), -b));
        }
    }
}
