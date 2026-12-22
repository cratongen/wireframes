use rayon::prelude::*;
use wireframes_core::tolerance::{self, check_finite};
use wireframes_core::{Error, HalfEdges, Mesh, Result, Table};
use wireframes_query::SurfaceIndex;

use crate::edit::{EditMesh, SmallFaces, SmallVerts};
use crate::geom::{
    FxBuildHasher, FxHashSet, add, centroid, check_distinct_corners, dist, dot, ekey, face_normal,
    norm, normalize, scale, sub,
};

/// Cosine of the angle above which two face normals, or two consecutive
/// feature edges, make a sharp feature.
const SHARP_COS: f64 = 0.5;

#[inline]
fn sharp(u: [f64; 3], v: [f64; 3]) -> bool {
    dot(u, v) < SHARP_COS * norm(u) * norm(v)
}

struct Work {
    mesh: EditMesh,
    feature: FxHashSet<(u32, u32)>,
    feature_deg: Vec<u32>,
    corner: Vec<bool>,
}

impl Work {
    #[inline]
    fn add_feature(&mut self, a: u32, b: u32) -> bool {
        if self.feature.insert(ekey(a, b)) {
            self.feature_deg[a as usize] += 1;
            self.feature_deg[b as usize] += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn remove_feature(&mut self, a: u32, b: u32) -> bool {
        if self.feature.remove(&ekey(a, b)) {
            self.feature_deg[a as usize] -= 1;
            self.feature_deg[b as usize] -= 1;
            true
        } else {
            false
        }
    }

    fn mark_features(&mut self) {
        let nv = self.mesh.pos.len();
        self.feature_deg = vec![0; nv];
        for (a, b) in self.mesh.edges() {
            let f = self.mesh.edge_faces(a, b);
            if f.len() != 2 || sharp(self.mesh.face_normal(f[0]), self.mesh.face_normal(f[1])) {
                self.add_feature(a, b);
            }
        }
        let mut nb = SmallVerts::new();
        self.corner = (0..nv as u32)
            .map(|v| match self.feature_deg[v as usize] {
                0 => false,
                2 => {
                    self.mesh.neighbours_into(v, &mut nb);
                    let mut pair = [0u32; 2];
                    let mut k = 0;
                    for &w in &*nb {
                        if self.feature.contains(&ekey(v, w)) {
                            pair[k] = w;
                            k += 1;
                            if k == 2 {
                                break;
                            }
                        }
                    }
                    let p = self.mesh.pos[v as usize];
                    sharp(
                        sub(p, self.mesh.pos[pair[0] as usize]),
                        sub(self.mesh.pos[pair[1] as usize], p),
                    )
                }
                _ => true,
            })
            .collect();
    }

    /// 0 on a smooth patch, 1 on a feature line or boundary, 2 at a corner.
    #[inline]
    fn rank(&self, v: u32) -> u8 {
        if self.corner[v as usize] {
            2
        } else if self.feature_deg[v as usize] > 0 {
            1
        } else {
            0
        }
    }

    fn sorted_edges(&self, keep: impl Fn(f64) -> bool, descending: bool) -> Vec<(u32, u32)> {
        let mut edges: Vec<(f64, u32, u32)> = Vec::new();
        for (f, t) in self.mesh.faces.iter().enumerate() {
            if !self.mesh.face_alive[f] {
                continue;
            }
            for e in 0..3 {
                let (a, b) = ekey(t[e], t[(e + 1) % 3]);
                let len = self.mesh.edge_len(a, b);
                if keep(len) {
                    edges.push((len, a, b));
                }
            }
        }
        edges.sort_unstable_by(|x, y| {
            let ord = if descending {
                y.0.total_cmp(&x.0)
            } else {
                x.0.total_cmp(&y.0)
            };
            ord.then((x.1, x.2).cmp(&(y.1, y.2)))
        });
        edges.dedup_by(|x, y| (x.1, x.2) == (y.1, y.2));
        edges.into_iter().map(|(_, a, b)| (a, b)).collect()
    }

    fn split(&mut self, a: u32, b: u32) -> Option<(u32, SmallFaces)> {
        let pa = self.mesh.pos[a as usize];
        let pb = self.mesh.pos[b as usize];
        let mid = [0, 1, 2].map(|k| {
            let s = pa[k] + pb[k];
            if s.is_finite() {
                0.5 * s
            } else {
                0.5 * pa[k] + 0.5 * pb[k]
            }
        });
        if mid == pa || mid == pb {
            return None;
        }
        let shared = self.mesh.edge_faces(a, b);
        let m = self.mesh.push_vertex(mid);
        self.corner.push(false);
        self.feature_deg.push(0);
        if self.remove_feature(a, b) {
            self.add_feature(a, m);
            self.add_feature(m, b);
        }
        let mut opps = SmallFaces::new();
        for &f in &*shared {
            let t = self.mesh.faces[f as usize];
            let k = (0..3)
                .find(|&k| {
                    let (x, y) = (t[k], t[(k + 1) % 3]);
                    (x == a && y == b) || (x == b && y == a)
                })
                .unwrap();
            let (x, y, o) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            self.mesh.faces[f as usize] = [x, m, o];
            let g = self.mesh.faces.len() as u32;
            self.mesh.faces.push([m, y, o]);
            self.mesh.face_alive.push(true);
            self.mesh.vf[y as usize].retain(|&h| h != f);
            self.mesh.vf[y as usize].push(g);
            self.mesh.vf[o as usize].push(g);
            self.mesh.vf[m as usize].extend([f, g]);
            opps.push(o);
        }
        self.mesh.recompute_vertex(m);
        for &o in &*opps {
            self.mesh.recompute_vertex(o);
        }
        Some((m, opps))
    }

    fn flips_ok(&self, x: u32, target: [f64; 3], skip: &[u32]) -> bool {
        self.mesh
            .faces_of(x)
            .filter(|f| !skip.contains(f))
            .all(|f| {
                let before = self.mesh.face_normal(f);
                let t = self.mesh.faces[f as usize].map(|v| {
                    if v == x {
                        target
                    } else {
                        self.mesh.pos[v as usize]
                    }
                });
                let after = face_normal(t);
                dot(before, after) > 0.0
                    && !wireframes_core::predicates::collinear3(t[0], t[1], t[2])
            })
    }

    fn try_collapse(&mut self, a: u32, b: u32, hi: f64) -> bool {
        let shared = self.mesh.edge_faces(a, b);
        if shared.len() != 2 {
            return false;
        }
        let (ra, rb) = (self.rank(a), self.rank(b));
        let on_feature = self.feature.contains(&ekey(a, b));
        let (keep, gone) = match (ra, rb) {
            (2, 2) => return false,
            _ if ra > 0 && rb > 0 && !on_feature => return false,
            _ if ra > rb => (a, b),
            _ if rb > ra => (b, a),
            _ => (a.min(b), a.max(b)),
        };
        let target = if ra == 0 && rb == 0 {
            scale(
                add(self.mesh.pos[a as usize], self.mesh.pos[b as usize]),
                0.5,
            )
        } else {
            self.mesh.pos[keep as usize]
        };
        if !self.mesh.link_ok(a, b, &shared) {
            return false;
        }
        let na = self.mesh.neighbours_small(a);
        let nb = self.mesh.neighbours_small(b);
        if na
            .iter()
            .chain(nb.iter())
            .any(|&w| w != a && w != b && dist(self.mesh.pos[w as usize], target) > hi)
        {
            return false;
        }
        if !self.flips_ok(a, target, &shared) || !self.flips_ok(b, target, &shared) {
            return false;
        }
        let gone_nb = if gone == b { &*nb } else { &*na };
        for &w in gone_nb {
            if self.remove_feature(gone, w) && w != keep {
                self.add_feature(keep, w);
            }
        }
        self.mesh.collapse(keep, gone, target, &shared);
        true
    }

    fn try_flip(&mut self, a: u32, b: u32) -> bool {
        let va = self.mesh.valence[a as usize] as i64;
        let vb = self.mesh.valence[b as usize] as i64;
        if va <= 3 || vb <= 3 || self.feature.contains(&ekey(a, b)) {
            return false;
        }
        let shared = self.mesh.edge_faces(a, b);
        if shared.len() != 2 {
            return false;
        }
        let t = self.mesh.faces[shared[0] as usize];
        let (f1, f2) = if (0..3).any(|k| t[k] == a && t[(k + 1) % 3] == b) {
            (shared[0], shared[1])
        } else {
            (shared[1], shared[0])
        };
        let opp = |f: u32| {
            *self.mesh.faces[f as usize]
                .iter()
                .find(|&&w| w != a && w != b)
                .unwrap()
        };
        let (c, d) = (opp(f1), opp(f2));
        if c == d || self.mesh.has_edge(c, d) {
            return false;
        }
        let vc = self.mesh.valence[c as usize] as i64;
        let vd = self.mesh.valence[d as usize] as i64;
        let wa = if self.mesh.is_boundary[a as usize] {
            4
        } else {
            6
        };
        let wb = if self.mesh.is_boundary[b as usize] {
            4
        } else {
            6
        };
        let wc = if self.mesh.is_boundary[c as usize] {
            4
        } else {
            6
        };
        let wd = if self.mesh.is_boundary[d as usize] {
            4
        } else {
            6
        };
        let before_dev = (va - wa).abs() + (vb - wb).abs() + (vc - wc).abs() + (vd - wd).abs();
        let after_dev =
            (va - 1 - wa).abs() + (vb - 1 - wb).abs() + (vc + 1 - wc).abs() + (vd + 1 - wd).abs();
        if after_dev >= before_dev {
            return false;
        }
        let ref_n = add(self.mesh.face_normal(f1), self.mesh.face_normal(f2));
        let n1 = [c, a, d];
        let n2 = [d, b, c];
        for t in [n1, n2] {
            let p = t.map(|v| self.mesh.pos[v as usize]);
            if wireframes_core::predicates::collinear3(p[0], p[1], p[2])
                || dot(face_normal(p), ref_n) <= 0.0
            {
                return false;
            }
        }
        self.mesh.flip_edge([a, b], [c, d], [f1, f2], [n1, n2]);
        true
    }

    #[inline]
    fn vertex_normal(&self, v: u32) -> [f64; 3] {
        normalize(
            self.mesh
                .faces_of(v)
                .fold([0.0; 3], |s, f| add(s, self.mesh.face_normal(f))),
        )
    }

    #[inline]
    fn relax_vertex(&self, v: u32) -> [f64; 3] {
        let p = self.mesh.pos[v as usize];
        let nb = self.mesh.neighbours_small(v);
        let mut sum = [0.0; 3];
        for &u in &*nb {
            sum = add(sum, self.mesh.pos[u as usize]);
        }
        let avg = scale(sum, 1.0 / nb.len() as f64);
        let d = sub(avg, p);
        let nrm = self.vertex_normal(v);
        add(p, sub(d, scale(nrm, dot(nrm, d))))
    }
}

pub fn remesh(mesh: &Mesh, edge_length: f64, iterations: usize) -> Result<Mesh> {
    check_finite(mesh.vertices(), "mesh vertices")?;
    let l = tolerance::check("edge_length", edge_length)?;
    if l == 0.0 {
        return Err(Error::invalid("edge_length must be > 0"));
    }
    if mesh.is_empty() {
        return Err(Error::invalid("mesh must have faces"));
    }
    check_distinct_corners(mesh.triangles())?;
    HalfEdges::new(mesh)?;
    let (hi, lo) = (4.0 / 3.0 * l, 4.0 / 5.0 * l);
    let max_coord = mesh
        .vertices()
        .iter()
        .flatten()
        .fold(0.0f64, |m, &x| m.max(x.abs()));
    let max_coord_ulp = if max_coord == 0.0 {
        0.0
    } else if max_coord == f64::MAX {
        max_coord - max_coord.next_down()
    } else {
        max_coord.next_up() - max_coord
    };
    if hi <= 2.0 * max_coord_ulp {
        return Err(Error::invalid(
            "edge_length is below floating-point resolution at mesh coordinates",
        ));
    }
    let mut w = Work {
        mesh: EditMesh::from_mesh(mesh),
        feature: FxHashSet::with_hasher(FxBuildHasher::default()),
        feature_deg: vec![],
        corner: vec![],
    };
    w.mark_features();
    let index = SurfaceIndex::new(mesh);
    let mut next_long: Vec<(f64, u32, u32)> = Vec::new();
    for _ in 0..iterations {
        let mut long = w.sorted_edges(|len| len > hi, true);
        while !long.is_empty() {
            next_long.clear();
            for (a, b) in long {
                if w.mesh.edge_faces(a, b).is_empty() || w.mesh.edge_len(a, b) <= hi {
                    continue;
                }
                if let Some((m, opps)) = w.split(a, b) {
                    for u in [a, b].into_iter().chain(opps.iter().copied()) {
                        let len = w.mesh.edge_len(u, m);
                        if len > hi {
                            let (x, y) = ekey(u, m);
                            next_long.push((len, x, y));
                        }
                    }
                }
            }
            if next_long.is_empty() {
                break;
            }
            next_long
                .sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
            next_long.dedup_by(|x, y| (x.1, x.2) == (y.1, y.2));
            long = next_long.iter().map(|&(_, a, b)| (a, b)).collect();
        }
        for (a, b) in w.sorted_edges(|len| len < lo, false) {
            if w.mesh.alive[a as usize] && w.mesh.alive[b as usize] && w.mesh.edge_len(a, b) < lo {
                w.try_collapse(a, b, hi);
            }
        }
        for (a, b) in w.mesh.edges() {
            w.try_flip(a, b);
        }
        let moved: Vec<usize> = (0..w.mesh.pos.len())
            .filter(|&v| w.mesh.alive[v] && w.mesh.valence[v] > 0 && w.rank(v as u32) == 0)
            .collect();
        let targets: Vec<[f64; 3]> = if moved.len() >= 1024 {
            moved
                .par_iter()
                .map(|&v| w.relax_vertex(v as u32))
                .collect()
        } else {
            moved.iter().map(|&v| w.relax_vertex(v as u32)).collect()
        };
        for (&v, c) in moved.iter().zip(index.closest(&targets)) {
            w.mesh.pos[v] = c.point;
        }
    }
    let (verts, tris, _, _) = w.mesh.compact(true);
    let centroids: Vec<[f64; 3]> = if tris.len() >= 4096 {
        tris.par_iter()
            .map(|t| centroid(&t.map(|v| verts[v as usize])))
            .collect()
    } else {
        tris.iter()
            .map(|t| centroid(&t.map(|v| verts[v as usize])))
            .collect()
    };
    let rows: Vec<u32> = index.closest(&centroids).iter().map(|c| c.face).collect();
    let nv = verts.len();
    Ok(Mesh::new(verts, tris)?
        .with_attributes(Table::new(nv), mesh.face_attributes().take(&rows))?
        .with_meta_from(mesh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wireframes_core::Column;
    use wireframes_core::fixtures::{pit_surface, sphere};

    fn hausdorff_sampled(a: &Mesh, b: &Mesh) -> f64 {
        let ia = SurfaceIndex::new(a);
        let ib = SurfaceIndex::new(b);
        let one = |m: &Mesh, idx: &SurfaceIndex| {
            idx.distance(m.vertices()).into_iter().fold(0.0, f64::max)
        };
        one(a, &ib).max(one(b, &ia))
    }

    #[test]
    fn sphere_stays_closed_and_near_the_input() {
        let m = sphere(2);
        let m = m
            .clone()
            .with_face_column("id", Column::i64((0..m.n_faces() as i64).collect()))
            .unwrap();
        for l in [0.1, 0.3] {
            let r = remesh(&m, l, 5).unwrap();
            assert!(r.is_closed(), "edge length {l}");
            let h = hausdorff_sampled(&m, &r);
            assert!(h < l, "hausdorff {h} for edge length {l}");
            assert_eq!(r.face_attributes().rows(), r.n_faces());
            let lens: Vec<f64> = r
                .triangles()
                .iter()
                .flat_map(|t| (0..3).map(move |k| (t[k], t[(k + 1) % 3])))
                .map(|(a, b)| dist(r.vertices()[a as usize], r.vertices()[b as usize]))
                .collect();
            let mean = lens.iter().sum::<f64>() / lens.len() as f64;
            assert!(mean > 0.5 * l && mean < 1.5 * l, "mean edge {mean} for {l}");
        }
    }

    #[test]
    fn open_surface_keeps_its_corners() {
        let m = pit_surface(8, 1);
        let r = remesh(&m, 6.0, 3).unwrap();
        for c in [[0usize, 0usize], [7, 0], [0, 7], [7, 7]] {
            let p = m.vertices()[c[1] * 8 + c[0]];
            assert!(r.vertices().contains(&p));
        }
        assert!(hausdorff_sampled(&m, &r) < 6.0);
    }

    #[test]
    fn bad_length_errors() {
        assert!(remesh(&sphere(0), 0.0, 1).is_err());
        assert!(remesh(&sphere(0), f64::NAN, 1).is_err());
    }
}
