use rayon::prelude::*;
use wireframes_core::tolerance::check_finite;
use wireframes_core::vec3::{add, det3, scale, sub};
use wireframes_core::{EdgeMap, Error, Mesh, Result};

const SUM_CHUNK: usize = 4096;

/// Flat CSR vertex adjacency from unique edges, and whether each vertex is on a
/// boundary or non-manifold edge.
pub(crate) fn csr_neighbours(mesh: &Mesh) -> (Vec<u32>, Vec<u32>, Vec<bool>) {
    let map = EdgeMap::new(mesh, None);
    let nv = mesh.n_vertices();
    let mut offsets = vec![0u32; nv + 1];
    let mut fixed = vec![false; nv];
    for (e, &[a, b]) in map.edges.iter().enumerate() {
        offsets[a as usize + 1] += 1;
        offsets[b as usize + 1] += 1;
        if map.faces_of_edge(e as u32).len() != 2 {
            fixed[a as usize] = true;
            fixed[b as usize] = true;
        }
    }
    for i in 0..nv {
        offsets[i + 1] += offsets[i];
    }
    let mut adj = vec![0u32; offsets[nv] as usize];
    let mut cursor = offsets[..nv].to_vec();
    for &[a, b] in &map.edges {
        let pa = cursor[a as usize] as usize;
        adj[pa] = b;
        cursor[a as usize] += 1;
        let pb = cursor[b as usize] as usize;
        adj[pb] = a;
        cursor[b as usize] += 1;
    }
    (offsets, adj, fixed)
}

#[inline]
fn laplacian_vertex(
    i: usize,
    src: &[[f64; 3]],
    offsets: &[u32],
    adj: &[u32],
    fixed: &[bool],
    w: f64,
) -> [f64; 3] {
    let p = src[i];
    let start = offsets[i] as usize;
    let end = offsets[i + 1] as usize;
    if fixed[i] || start == end {
        return p;
    }
    let mut m = [0.0; 3];
    for &j in &adj[start..end] {
        m = add(m, sub(src[j as usize], p));
    }
    add(p, scale(m, w / (end - start) as f64))
}

fn laplacian_step(
    src: &[[f64; 3]],
    dst: &mut [[f64; 3]],
    offsets: &[u32],
    adj: &[u32],
    fixed: &[bool],
    w: f64,
) {
    if src.len() >= 1024 {
        dst.par_iter_mut().enumerate().for_each(|(i, out)| {
            *out = laplacian_vertex(i, src, offsets, adj, fixed, w);
        });
    } else {
        for (i, out) in dst.iter_mut().enumerate() {
            *out = laplacian_vertex(i, src, offsets, adj, fixed, w);
        }
    }
}

fn neumaier4(items: impl Iterator<Item = [f64; 4]>) -> [f64; 4] {
    let mut s = [0.0; 4];
    let mut c = [0.0; 4];
    for x in items {
        for k in 0..4 {
            let t = s[k] + x[k];
            c[k] += if s[k].abs() >= x[k].abs() {
                (s[k] - t) + x[k]
            } else {
                (x[k] - t) + s[k]
            };
            s[k] = t;
        }
    }
    [s[0] + c[0], s[1] + c[1], s[2] + c[2], s[3] + c[3]]
}

/// Deterministic single-pass signed volume and volume centroid using fixed-chunk
/// Neumaier summation so the result is independent of thread count.
fn volume_and_centroid(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> (f64, [f64; 3]) {
    if verts.is_empty() || tris.is_empty() {
        return (0.0, [0.0; 3]);
    }
    let mut o = [f64::INFINITY; 3];
    for &p in verts {
        for k in 0..3 {
            o[k] = o[k].min(p[k]);
        }
    }
    let nf = tris.len();
    let n_chunks = nf.div_ceil(SUM_CHUNK);
    let chunk_sum = |chunk: usize| {
        let start = chunk * SUM_CHUNK;
        let end = nf.min(start + SUM_CHUNK);
        neumaier4(tris[start..end].iter().map(|t| {
            let c = t.map(|i| sub(verts[i as usize], o));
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
        }))
    };
    let s = if n_chunks > 1 {
        let partials: Vec<[f64; 4]> = (0..n_chunks).into_par_iter().map(chunk_sum).collect();
        neumaier4(partials.into_iter())
    } else if n_chunks == 1 {
        chunk_sum(0)
    } else {
        [0.0; 4]
    };
    let vol = s[3] / 6.0;
    let centroid = [0, 1, 2].map(|k| o[k] + s[k] / (4.0 * s[3]));
    (vol, centroid)
}

/// With `preserve_volume`, the mesh must be a closed outward solid; the smoothed
/// vertices are scaled about their volume centroid so the volume matches the
/// input's to rounding.
pub fn smooth_taubin(
    mesh: &Mesh,
    iterations: usize,
    lambda: f64,
    mu: f64,
    preserve_volume: bool,
) -> Result<Mesh> {
    if !(lambda.is_finite() && lambda > 0.0) {
        return Err(Error::invalid(format!("lambda must be > 0, got {lambda}")));
    }
    if !(mu.is_finite() && mu < -lambda) {
        return Err(Error::invalid(format!("mu must be < -lambda, got {mu}")));
    }
    let v0 = if preserve_volume {
        let v0 = wireframes_ops::volume(mesh)?;
        if !(v0.is_finite() && v0 > 0.0) {
            return Err(Error::invalid(format!(
                "preserve_volume needs a positive volume, got {v0}"
            )));
        }
        Some(v0)
    } else {
        None
    };
    let (offsets, adj, fixed) = csr_neighbours(mesh);
    let mut cur = mesh.vertices().to_vec();
    let mut next = vec![[0.0; 3]; cur.len()];
    for _ in 0..iterations {
        laplacian_step(&cur, &mut next, &offsets, &adj, &fixed, lambda);
        laplacian_step(&next, &mut cur, &offsets, &adj, &fixed, mu);
    }
    check_finite(&cur, "vertices")?;
    if let Some(v0) = v0 {
        let (v1, c) = volume_and_centroid(&cur, mesh.triangles());
        if !(v1.is_finite() && v1 > 0.0) {
            return Err(Error::invalid(format!(
                "smoothing left a volume of {v1}, cannot rescale to {v0}"
            )));
        }
        let s = (v0 / v1).cbrt();
        if cur.len() >= 1024 {
            cur.par_iter_mut()
                .for_each(|p| *p = add(c, scale(sub(*p, c), s)));
        } else {
            for p in &mut cur {
                *p = add(c, scale(sub(*p, c), s));
            }
        }
    }
    Ok(Mesh::new(cur, mesh.triangles().to_vec())?
        .with_attributes(
            mesh.vertex_attributes().clone(),
            mesh.face_attributes().clone(),
        )?
        .with_meta_from(mesh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use wireframes_core::fixtures::{flipped, pit_surface, sphere};

    proptest! {
        #[test]
        fn boundary_fixed_and_topology_kept(n in 3u32..12, seed in 0u64..1000, it in 0usize..10) {
            let m = pit_surface(n, seed);
            let s = smooth_taubin(&m, it, 0.5, -0.53, false).unwrap();
            let (_, _, fixed) = csr_neighbours(&m);
            prop_assert_eq!(s.triangles(), m.triangles());
            for i in 0..m.n_vertices() {
                if fixed[i] {
                    prop_assert_eq!(s.vertices()[i], m.vertices()[i]);
                }
            }
        }
    }

    #[test]
    fn closed_sphere_stays_a_solid_and_keeps_its_size() {
        let m = sphere(2);
        let s = smooth_taubin(&m, 10, 0.5, -0.53, false).unwrap();
        assert!(s.validate(0.0).unwrap().summary.is_solid());
        let v0 = wireframes_ops::volume(&m).unwrap();
        let v1 = wireframes_ops::volume(&s).unwrap();
        assert!((v1 / v0 - 1.0).abs() < 0.05, "{v0} -> {v1}");
    }

    #[test]
    fn preserve_volume_keeps_the_volume_to_rounding() {
        let m = sphere(2);
        let v0 = wireframes_ops::volume(&m).unwrap();
        let drift =
            wireframes_ops::volume(&smooth_taubin(&m, 10, 0.5, -0.53, false).unwrap()).unwrap();
        assert!((drift / v0 - 1.0).abs() > 1e-6, "{v0} -> {drift}");
        let s = smooth_taubin(&m, 10, 0.5, -0.53, true).unwrap();
        assert!(s.validate(0.0).unwrap().summary.is_solid());
        assert_eq!(s.triangles(), m.triangles());
        let v1 = wireframes_ops::volume(&s).unwrap();
        assert!((v1 / v0 - 1.0).abs() < 1e-12, "{v0} -> {v1}");
    }

    #[test]
    fn preserve_volume_refuses_open_and_inward_meshes() {
        assert!(smooth_taubin(&pit_surface(5, 1), 1, 0.5, -0.53, true).is_err());
        assert!(smooth_taubin(&flipped(&sphere(1)), 1, 0.5, -0.53, true).is_err());
    }

    #[test]
    fn bad_weights_error() {
        let m = sphere(0);
        assert!(smooth_taubin(&m, 1, 0.0, -0.5, false).is_err());
        assert!(smooth_taubin(&m, 1, 0.5, -0.4, false).is_err());
    }
}
