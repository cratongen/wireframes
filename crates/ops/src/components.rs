use rayon::prelude::*;
use wireframes_core::topology::{Shells, UnionFind};
use wireframes_core::validate::degenerate_mask;
use wireframes_core::{EdgeMap, Mesh, Result};

const PAR_THRESHOLD: usize = 4096;

/// Edge-connected component label per face, numbered by first face. Shells
/// that touch along an edge are separate components ([`Shells`]); a degenerate
/// face joins every face it shares an edge with.
pub fn component_labels(mesh: &Mesh) -> Vec<u32> {
    let n = mesh.n_faces();
    if n == 0 {
        return vec![];
    }
    let skip = degenerate_mask(mesh);
    if !skip.contains(&true) {
        let edges = EdgeMap::new(mesh, None);
        return Shells::new(mesh, &edges).of;
    }

    let edges = EdgeMap::new(mesh, Some(&skip));
    let shells = Shells::new(mesh, &edges);
    let mut uf = UnionFind::new(n);
    let mut first: Vec<u32> = vec![u32::MAX; shells.count];
    for f in 0..n as u32 {
        let s = shells.of[f as usize];
        if s != u32::MAX {
            if first[s as usize] == u32::MAX {
                first[s as usize] = f;
            }
            uf.union(first[s as usize], f);
        }
    }

    let tris = mesh.triangles();
    let mut degen_edges: Vec<([u32; 2], u32)> = vec![];
    for (f, &is_deg) in skip.iter().enumerate() {
        if !is_deg {
            continue;
        }
        let [v0, v1, v2] = tris[f];
        let fu = f as u32;
        degen_edges.push(([v0.min(v1), v0.max(v1)], fu));
        degen_edges.push(([v1.min(v2), v1.max(v2)], fu));
        degen_edges.push(([v2.min(v0), v2.max(v0)], fu));
    }
    degen_edges.sort_unstable();
    let mut i = 0;
    while i < degen_edges.len() {
        let e = degen_edges[i].0;
        let first_f = degen_edges[i].1;
        let mut j = i + 1;
        while j < degen_edges.len() && degen_edges[j].0 == e {
            uf.union(first_f, degen_edges[j].1);
            j += 1;
        }
        if let Ok(eid) = edges.edges.binary_search(&e) {
            for &g in edges.faces_of_edge(eid as u32) {
                uf.union(first_f, g);
            }
        }
        i = j;
    }

    let mut label = vec![u32::MAX; n];
    let mut of_root = vec![u32::MAX; n];
    let mut next = 0u32;
    for f in 0..n as u32 {
        let r = uf.find(f) as usize;
        let mut l = of_root[r];
        if l == u32::MAX {
            l = next;
            of_root[r] = l;
            next += 1;
        }
        label[f as usize] = l;
    }
    label
}

fn extract_component(mesh: &Mesh, fs: &[u32], slot: &mut [u32]) -> Result<Mesh> {
    let tris_in = mesh.triangles();
    let verts_in = mesh.vertices();
    let mut verts: Vec<u32> = Vec::with_capacity(fs.len() * 3);
    for &f in fs {
        verts.extend_from_slice(&tris_in[f as usize]);
    }
    verts.sort_unstable();
    verts.dedup();
    for (k, &v) in verts.iter().enumerate() {
        slot[v as usize] = k as u32;
    }
    let tris: Vec<[u32; 3]> = fs
        .iter()
        .map(|&f| tris_in[f as usize].map(|i| slot[i as usize]))
        .collect();
    let points: Vec<[f64; 3]> = verts.iter().map(|&v| verts_in[v as usize]).collect();
    Ok(Mesh::new(points, tris)?
        .with_attributes(
            mesh.vertex_attributes().take(&verts),
            mesh.face_attributes().take(fs),
        )?
        .with_meta_from(mesh))
}

/// One mesh per label, faces and vertices in input order.
pub fn components(mesh: &Mesh) -> Result<Vec<Mesh>> {
    let labels = component_labels(mesh);
    let count = labels.iter().max().map_or(0, |&l| l as usize + 1);
    if count == 0 {
        return Ok(vec![]);
    }
    let mut counts = vec![0usize; count];
    for &l in &labels {
        counts[l as usize] += 1;
    }
    let mut faces: Vec<Vec<u32>> = counts.into_iter().map(Vec::with_capacity).collect();
    for (f, &l) in labels.iter().enumerate() {
        faces[l as usize].push(f as u32);
    }
    let nv = mesh.n_vertices();
    if count > 1 && mesh.n_faces() >= PAR_THRESHOLD {
        faces
            .par_iter()
            .map_init(
                || vec![u32::MAX; nv],
                |slot, fs| extract_component(mesh, fs, slot),
            )
            .collect()
    } else {
        let mut slot = vec![u32::MAX; nv];
        faces
            .iter()
            .map(|fs| extract_component(mesh, fs, &mut slot))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measure::volume;
    use wireframes_core::fixtures;

    #[test]
    fn components_split_shells_and_keep_volume() {
        let m = fixtures::nested_shells();
        let labels = component_labels(&m);
        assert_eq!(labels[..12], [0; 12]);
        assert_eq!(labels[12..], [1; 12]);
        let parts = components(&m).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts.iter().map(Mesh::n_faces).sum::<usize>(), m.n_faces());
        let total: f64 = parts.iter().map(|p| volume(p).unwrap()).sum();
        assert_eq!(total, volume(&m).unwrap());
        assert_eq!(parts[1].vertices()[0], [1.0; 3]);
    }

    #[test]
    fn a_shared_vertex_does_not_connect() {
        let parts = components(&fixtures::touching_tetrahedra()).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1].n_vertices(), 4);
        assert!(components(&Mesh::empty()).unwrap().is_empty());
    }

    #[test]
    fn degenerate_face_joins_adjacent_faces_and_parallel_extract_preserves_order() {
        let mut verts = fixtures::cube().vertices().to_vec();
        verts.push([0.5, 0.0, 0.0]);
        let mut tris = fixtures::cube().triangles().to_vec();
        // Collinear face sharing edge [0, 1] with the cube.
        tris.push([0, 8, 1]);
        let m = Mesh::new(verts, tris).unwrap();
        let labels = component_labels(&m);
        assert!(labels.iter().all(|&l| l == 0), "{labels:?}");

        let s1 = fixtures::sphere(4);
        let s2 = fixtures::translated(&s1, [10.0, 0.0, 0.0]);
        let both = Mesh::concat(&[&s1, &s2]).unwrap();
        assert!(both.n_faces() >= PAR_THRESHOLD);
        let parts = components(&both).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].vertices(), s1.vertices());
        assert_eq!(parts[0].triangles(), s1.triangles());
        assert_eq!(parts[1].vertices(), s2.vertices());
        assert_eq!(parts[1].triangles(), s2.triangles());
    }
}
