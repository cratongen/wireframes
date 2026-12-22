use rayon::prelude::*;
use wireframes_core::predicates::orient3d;
use wireframes_core::{Error, Mesh, Result, tolerance, units, vec3};

const PAR_THRESHOLD: usize = 4096;

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn transform_slice_avx2(
        src: &[[f64; 3]],
        dst: &mut [[f64; 3]],
        m: [[f64; 4]; 4],
    ) {
        debug_assert_eq!(src.len(), dst.len());
        unsafe {
            let c0 = _mm256_set_pd(0.0, m[2][0], m[1][0], m[0][0]);
            let c1 = _mm256_set_pd(0.0, m[2][1], m[1][1], m[0][1]);
            let c2 = _mm256_set_pd(0.0, m[2][2], m[1][2], m[0][2]);
            let c3 = _mm256_set_pd(0.0, m[2][3], m[1][3], m[0][3]);
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                let vx = _mm256_broadcast_sd(&s[0]);
                let vy = _mm256_broadcast_sd(&s[1]);
                let vz = _mm256_broadcast_sd(&s[2]);
                let t0 = _mm256_fmadd_pd(vz, c2, c3);
                let t1 = _mm256_fmadd_pd(vy, c1, t0);
                let r = _mm256_fmadd_pd(vx, c0, t1);
                let dp = d.as_mut_ptr();
                _mm_storeu_pd(dp, _mm256_castpd256_pd128(r));
                _mm_store_sd(dp.add(2), _mm256_extractf128_pd(r, 1));
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn translate_slice_avx2(src: &[[f64; 3]], dst: &mut [[f64; 3]], d: [f64; 3]) {
        debug_assert_eq!(src.len(), dst.len());
        let n = src.len();
        unsafe {
            let d0 = _mm256_set_pd(d[0], d[2], d[1], d[0]);
            let d1 = _mm256_set_pd(d[1], d[0], d[2], d[1]);
            let d2 = _mm256_set_pd(d[2], d[1], d[0], d[2]);
            let sp = src.as_ptr() as *const f64;
            let dp = dst.as_mut_ptr() as *mut f64;
            let limit = n & !3;
            let mut i = 0usize;
            while i < limit {
                let off = i * 3;
                _mm256_storeu_pd(dp.add(off), _mm256_add_pd(_mm256_loadu_pd(sp.add(off)), d0));
                _mm256_storeu_pd(
                    dp.add(off + 4),
                    _mm256_add_pd(_mm256_loadu_pd(sp.add(off + 4)), d1),
                );
                _mm256_storeu_pd(
                    dp.add(off + 8),
                    _mm256_add_pd(_mm256_loadu_pd(sp.add(off + 8)), d2),
                );
                i += 4;
            }
            while i < n {
                *dst.get_unchecked_mut(i) = wireframes_core::vec3::add(*src.get_unchecked(i), d);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn scale_slice_avx2(src: &[[f64; 3]], dst: &mut [[f64; 3]], k: f64) {
        debug_assert_eq!(src.len(), dst.len());
        let n = src.len();
        unsafe {
            let vk = _mm256_set1_pd(k);
            let sp = src.as_ptr() as *const f64;
            let dp = dst.as_mut_ptr() as *mut f64;
            let limit = n & !3;
            let mut i = 0usize;
            while i < limit {
                let off = i * 3;
                _mm256_storeu_pd(dp.add(off), _mm256_mul_pd(_mm256_loadu_pd(sp.add(off)), vk));
                _mm256_storeu_pd(
                    dp.add(off + 4),
                    _mm256_mul_pd(_mm256_loadu_pd(sp.add(off + 4)), vk),
                );
                _mm256_storeu_pd(
                    dp.add(off + 8),
                    _mm256_mul_pd(_mm256_loadu_pd(sp.add(off + 8)), vk),
                );
                i += 4;
            }
            while i < n {
                let p = *src.get_unchecked(i);
                *dst.get_unchecked_mut(i) = [p[0] * k, p[1] * k, p[2] * k];
                i += 1;
            }
        }
    }
}

fn map_vertices(
    src: &[[f64; 3]],
    chunk_fn: impl Fn(&[[f64; 3]], &mut [[f64; 3]]) + Sync,
) -> Vec<[f64; 3]> {
    let mut dst = vec![[0.0; 3]; src.len()];
    if src.len() >= PAR_THRESHOLD {
        dst.par_chunks_mut(PAR_THRESHOLD)
            .zip(src.par_chunks(PAR_THRESHOLD))
            .for_each(|(d, s)| chunk_fn(s, d));
    } else {
        chunk_fn(src, &mut dst);
    }
    dst
}

fn with_geometry(mesh: &Mesh, vertices: Vec<[f64; 3]>, flip: bool) -> Result<Mesh> {
    let tris_in = mesh.triangles();
    let triangles = if flip {
        if tris_in.len() >= PAR_THRESHOLD {
            tris_in.par_iter().map(|&[a, b, c]| [a, c, b]).collect()
        } else {
            tris_in.iter().map(|&[a, b, c]| [a, c, b]).collect()
        }
    } else {
        tris_in.to_vec()
    };
    Ok(Mesh::new(vertices, triangles)?
        .with_attributes(
            mesh.vertex_attributes().clone(),
            mesh.face_attributes().clone(),
        )?
        .with_meta_from(mesh))
}

/// Affine `m`, row-major, applied to column vectors; flips faces when `det < 0`.
pub fn transform(mesh: &Mesh, m: [[f64; 4]; 4]) -> Result<Mesh> {
    if m.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Error::invalid("m must be finite"));
    }
    if m[3] != [0.0, 0.0, 0.0, 1.0] {
        return Err(Error::invalid(format!(
            "m must be affine: last row is {:?}, expected [0, 0, 0, 1]",
            m[3]
        )));
    }
    let det = orient3d(
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
        [0.0; 3],
    );
    let src = mesh.vertices();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    let vertices = map_vertices(src, |s, d| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { simd::transform_slice_avx2(s, d, m) };
            return;
        }
        for (p, out) in s.iter().zip(d.iter_mut()) {
            *out = [
                m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
                m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
                m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
            ];
        }
    });
    with_geometry(mesh, vertices, det < 0.0)
}

/// `InvalidInput` when `d` or a translated coordinate is not finite.
pub fn translate(mesh: &Mesh, d: [f64; 3]) -> Result<Mesh> {
    tolerance::check_finite(&[d], "d")?;
    let src = mesh.vertices();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    let vertices = map_vertices(src, |s, dst| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { simd::translate_slice_avx2(s, dst, d) };
            return;
        }
        for (&p, out) in s.iter().zip(dst.iter_mut()) {
            *out = vec3::add(p, d);
        }
    });
    with_geometry(mesh, vertices, false)
}

/// `InvalidInput` when the mesh declares no unit.
pub fn to_length_unit(mesh: &Mesh, unit: &str) -> Result<Mesh> {
    let from = mesh
        .length_unit
        .as_deref()
        .ok_or_else(|| Error::invalid("mesh declares no length unit to convert from"))?;
    let k = units::length_factor(from)? / units::length_factor(unit)?;
    let src = mesh.vertices();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    let vertices = map_vertices(src, |s, dst| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { simd::scale_slice_avx2(s, dst, k) };
            return;
        }
        for (&p, out) in s.iter().zip(dst.iter_mut()) {
            *out = [p[0] * k, p[1] * k, p[2] * k];
        }
    });
    Ok(with_geometry(mesh, vertices, false)?.with_length_unit(Some(unit.to_string())))
}

pub fn flip(mesh: &Mesh) -> Mesh {
    with_geometry(mesh, mesh.vertices().to_vec(), true).expect("same vertices and faces")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measure::volume;
    use wireframes_core::fixtures;

    #[test]
    fn mirror_keeps_volume_positive() {
        let m = fixtures::box_mesh([0.0; 3], [1.0, 2.0, 3.0]).with_crs(Some("EPSG:31983".into()));
        let mirror = [
            [-1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let t = transform(&m, mirror).unwrap();
        assert_eq!(volume(&t).unwrap(), 12.0);
        assert_eq!(t.crs, m.crs);
        assert_eq!(t.vertices()[1][0], 9.0);
        let mut bad = mirror;
        bad[3][0] = 1.0;
        assert!(transform(&m, bad).is_err());
    }

    #[test]
    fn translate_flip_and_units() {
        let m = fixtures::cube();
        assert_eq!(volume(&flip(&m)).unwrap(), -1.0);
        assert_eq!(
            translate(&m, [1.0, 2.0, 3.0]).unwrap().vertices()[0],
            [1.0, 2.0, 3.0]
        );
        assert!(translate(&m, [f64::NAN, 0.0, 0.0]).is_err());
        assert!(
            translate(
                &m.clone().with_vertices(vec![[f64::MAX; 3]; 8]).unwrap(),
                [f64::MAX; 3]
            )
            .is_err()
        );
        assert!(to_length_unit(&m, "ft").is_err());
        let ft = to_length_unit(&m.with_length_unit(Some("m".into())), "ft").unwrap();
        assert_eq!(ft.length_unit.as_deref(), Some("ft"));
        assert!(
            (ft.vertices()[6].iter().fold(0f64, |a, &x| a.max(x)) - 1.0 / 0.3048).abs() < 1e-12
        );
    }

    #[test]
    fn large_mesh_simd_and_parallel_paths_match_scalar() {
        let s = fixtures::sphere(5).with_length_unit(Some("m".into()));
        assert!(s.n_vertices() > PAR_THRESHOLD && !s.n_vertices().is_multiple_of(4));
        let d = [12.5, -34.25, 56.75];
        let tr = translate(&s, d).unwrap();
        for (a, b) in s.vertices().iter().zip(tr.vertices()) {
            assert_eq!(*b, vec3::add(*a, d));
        }

        let ft = to_length_unit(&s, "ft").unwrap();
        let k = 1.0 / 0.3048;
        for (a, b) in s.vertices().iter().zip(ft.vertices()) {
            assert_eq!(*b, [a[0] * k, a[1] * k, a[2] * k]);
        }

        let m = [
            [1.5, -0.25, 0.5, 10.0],
            [0.125, -2.0, 0.25, -5.0],
            [-0.5, 0.75, 1.25, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let tf = transform(&s, m).unwrap();
        for (p, got) in s.vertices().iter().zip(tf.vertices()) {
            for i in 0..3 {
                let want = m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3];
                assert!((got[i] - want).abs() <= 1e-13 * (1.0 + want.abs()));
            }
        }
        assert!(volume(&tf).unwrap() > 0.0);

        let fl = flip(&s);
        for (a, b) in s.triangles().iter().zip(fl.triangles()) {
            assert_eq!(*b, [a[0], a[2], a[1]]);
        }
    }
}
