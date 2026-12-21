use std::collections::HashSet;

use wireframes_core::tolerance::{self, check_finite};
use wireframes_core::{Error, HalfEdges, Mesh, Result, Table};
use wireframes_query::SurfaceIndex;

use crate::edit::EditMesh;
use crate::geom::{
    add, centroid, check_distinct_corners, dist, dot, ekey, face_normal, norm, normalize, scale,
    sub,
};

/// Cosine of the angle above which two face normals, or two consecutive
/// feature edges, make a sharp feature.
const SHARP_COS: f64 = 0.5;

fn sharp(u: [f64; 3], v: [f64; 3]) -> bool {
    dot(u, v) < SHARP_COS * norm(u) * norm(v)
}

struct Work {
    mesh: EditMesh,
    feature: HashSet<(u32, u32)>,
    corner: Vec<bool>,
}

impl Work {
    fn mark_features(&mut self) {
        for (a, b) in self.mesh.edges() {
            let f = self.mesh.edge_faces(a, b);
            if f.len() != 2 || sharp(self.mesh.face_normal(f[0]), self.mesh.face_normal(f[1])) {
                self.feature.insert((a, b));
            }
        }
        self.corner = (0..self.mesh.pos.len() as u32)
            .map(|v| match self.feature_neighbours(v)[..] {
                [] => false,
                [x, y] => {
                    let p = self.mesh.pos[v as usize];
                    sharp(
                        sub(p, self.mesh.pos[x as usize]),
                        sub(self.mesh.pos[y as usize], p),
                    )
                }
                _ => true,
            })
            .collect();
    }

    fn feature_neighbours(&self, v: u32) -> Vec<u32> {
        self.mesh
            .neighbours(v)
            .into_iter()
            .filter(|&w| self.feature.contains(&ekey(v, w)))
            .collect()
    }

    /// 0 on a smooth patch, 1 on a feature line or boundary, 2 at a corner.
    fn rank(&self, v: u32) -> u8 {
        if self.corner[v as usize] {
            2
        } else if !self.feature_neighbours(v).is_empty() {
            1
        } else {
            0
        }
    }

    fn sorted_edges(&self, keep: impl Fn(f64) -> bool, descending: bool) -> Vec<(u32, u32)> {
        let mut edges: Vec<(f64, u32, u32)> = self
            .mesh
            .edges()
            .into_iter()
            .map(|(a, b)| (self.mesh.edge_len(a, b), a, b))
            .filter(|e| keep(e.0))
            .collect();
        edges.sort_by(|x, y| {
            let ord = if descending {
                y.0.total_cmp(&x.0)
            } else {
                x.0.total_cmp(&y.0)
            };
            ord.then((x.1, x.2).cmp(&(y.1, y.2)))
        });
        edges.into_iter().map(|(_, a, b)| (a, b)).collect()
    }

    fn split(&mut self, a: u32, b: u32) -> bool {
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
            return false;
        }
        let m = self.mesh.pos.len() as u32;
        self.mesh.pos.push(mid);
        self.mesh.alive.push(true);
        self.corner.push(false);
        self.mesh.vf.push(vec![]);
        if self.feature.remove(&ekey(a, b)) {
            self.feature.insert(ekey(a, m));
            self.feature.insert(ekey(m, b));
        }
        for f in self.mesh.edge_faces(a, b) {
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
        }
        true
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
        let (na, nb) = (self.mesh.neighbours(a), self.mesh.neighbours(b));
        if na
            .iter()
            .chain(&nb)
            .any(|&w| w != a && w != b && dist(self.mesh.pos[w as usize], target) > hi)
        {
            return false;
        }
        if !self.flips_ok(a, target, &shared) || !self.flips_ok(b, target, &shared) {
            return false;
        }
        for w in if gone == b { nb } else { na } {
            if self.feature.remove(&ekey(gone, w)) && w != keep {
                self.feature.insert(ekey(keep, w));
            }
        }
        self.mesh.collapse(keep, gone, target, &shared);
        true
    }

    fn try_flip(&mut self, a: u32, b: u32) -> bool {
        let shared = self.mesh.edge_faces(a, b);
        if shared.len() != 2 || self.feature.contains(&ekey(a, b)) {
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
        if c == d || self.mesh.neighbours(c).contains(&d) {
            return false;
        }
        let want = |v: u32| if self.mesh.on_boundary(v) { 4 } else { 6 };
        let val = |v: u32| self.mesh.neighbours(v).len() as i64;
        let dev = |da: i64, db: i64, dc: i64, dd: i64| {
            (val(a) + da - want(a)).abs()
                + (val(b) + db - want(b)).abs()
                + (val(c) + dc - want(c)).abs()
                + (val(d) + dd - want(d)).abs()
        };
        if val(a) <= 3 || val(b) <= 3 || dev(-1, -1, 1, 1) >= dev(0, 0, 0, 0) {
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
        self.mesh.faces[f1 as usize] = n1;
        self.mesh.faces[f2 as usize] = n2;
        self.mesh.vf[b as usize].retain(|&f| f != f1);
        self.mesh.vf[a as usize].retain(|&f| f != f2);
        self.mesh.vf[c as usize].push(f2);
        self.mesh.vf[d as usize].push(f1);
        true
    }

    fn vertex_normal(&self, v: u32) -> [f64; 3] {
        normalize(
            self.mesh
                .faces_of(v)
                .fold([0.0; 3], |s, f| add(s, self.mesh.face_normal(f))),
        )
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
        feature: HashSet::new(),
        corner: vec![],
    };
    w.mark_features();
    let index = SurfaceIndex::new(mesh);
    for _ in 0..iterations {
        loop {
            let long = w.sorted_edges(|len| len > hi, true);
            if long.is_empty() {
                break;
            }
            let mut made_progress = false;
            for (a, b) in long {
                if w.mesh.edge_faces(a, b).is_empty() || w.mesh.edge_len(a, b) <= hi {
                    continue;
                }
                if w.split(a, b) {
                    made_progress = true;
                }
            }
            if !made_progress {
                break;
            }
        }
        for (a, b) in w.sorted_edges(|len| len < lo, false) {
            if w.mesh.alive[a as usize] && w.mesh.alive[b as usize] && w.mesh.edge_len(a, b) < lo {
                w.try_collapse(a, b, hi);
            }
        }
        for (a, b) in w.mesh.edges() {
            w.try_flip(a, b);
        }
        let free: Vec<bool> = (0..w.mesh.pos.len() as u32)
            .map(|v| {
                w.mesh.alive[v as usize] && w.mesh.faces_of(v).next().is_some() && w.rank(v) == 0
            })
            .collect();
        let relaxed: Vec<[f64; 3]> = (0..w.mesh.pos.len() as u32)
            .map(|v| {
                let p = w.mesh.pos[v as usize];
                if !free[v as usize] {
                    return p;
                }
                let nb: Vec<[f64; 3]> = w
                    .mesh
                    .neighbours(v)
                    .iter()
                    .map(|&u| w.mesh.pos[u as usize])
                    .collect();
                let d = sub(centroid(&nb), p);
                let nrm = w.vertex_normal(v);
                add(p, sub(d, scale(nrm, dot(nrm, d))))
            })
            .collect();
        let moved: Vec<usize> = (0..w.mesh.pos.len()).filter(|&v| free[v]).collect();
        let targets: Vec<[f64; 3]> = moved.iter().map(|&v| relaxed[v]).collect();
        for (&v, c) in moved.iter().zip(index.closest(&targets)) {
            w.mesh.pos[v] = c.point;
        }
    }
    let (verts, tris, _, _) = w.mesh.compact(true);
    let centroids: Vec<[f64; 3]> = tris
        .iter()
        .map(|t| centroid(&t.map(|v| verts[v as usize])))
        .collect();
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
