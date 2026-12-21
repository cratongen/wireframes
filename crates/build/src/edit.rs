use wireframes_core::Mesh;

use crate::geom::{dist, ekey, face_normal};

/// Mutable triangle mesh with vertex-to-face adjacency for local topological
/// edits (edge collapse, split, flip).
pub(crate) struct EditMesh {
    pub pos: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub face_alive: Vec<bool>,
    pub vf: Vec<Vec<u32>>,
    pub alive: Vec<bool>,
}

impl EditMesh {
    pub fn from_mesh(mesh: &Mesh) -> EditMesh {
        let n = mesh.n_vertices();
        let mut vf = vec![vec![]; n];
        for (f, t) in mesh.triangles().iter().enumerate() {
            for &v in t {
                vf[v as usize].push(f as u32);
            }
        }
        EditMesh {
            pos: mesh.vertices().to_vec(),
            faces: mesh.triangles().to_vec(),
            face_alive: vec![true; mesh.n_faces()],
            vf,
            alive: vec![true; n],
        }
    }

    pub fn faces_of(&self, v: u32) -> impl Iterator<Item = u32> + '_ {
        self.vf[v as usize]
            .iter()
            .copied()
            .filter(|&f| self.face_alive[f as usize])
    }

    pub fn neighbours(&self, v: u32) -> Vec<u32> {
        let mut n: Vec<u32> = self
            .faces_of(v)
            .flat_map(|f| self.faces[f as usize])
            .filter(|&w| w != v)
            .collect();
        n.sort_unstable();
        n.dedup();
        n
    }

    pub fn edge_faces(&self, a: u32, b: u32) -> Vec<u32> {
        self.faces_of(a)
            .filter(|&f| self.faces[f as usize].contains(&b))
            .collect()
    }

    pub fn boundary_neighbours(&self, v: u32) -> Vec<u32> {
        self.neighbours(v)
            .into_iter()
            .filter(|&w| self.edge_faces(v, w).len() == 1)
            .collect()
    }

    pub fn on_boundary(&self, v: u32) -> bool {
        self.neighbours(v)
            .into_iter()
            .any(|w| self.edge_faces(v, w).len() == 1)
    }

    pub fn edges(&self) -> Vec<(u32, u32)> {
        let mut e: Vec<(u32, u32)> = (0..self.faces.len())
            .filter(|&f| self.face_alive[f])
            .flat_map(|f| {
                let t = self.faces[f];
                [ekey(t[0], t[1]), ekey(t[1], t[2]), ekey(t[2], t[0])]
            })
            .collect();
        e.sort_unstable();
        e.dedup();
        e
    }

    pub fn face_normal(&self, f: u32) -> [f64; 3] {
        face_normal(self.faces[f as usize].map(|v| self.pos[v as usize]))
    }

    pub fn edge_len(&self, a: u32, b: u32) -> f64 {
        dist(self.pos[a as usize], self.pos[b as usize])
    }

    /// Topological link condition for collapsing `(u, v)` with incident
    /// `shared` faces. Callers enforce their own `shared.len()` rule.
    pub fn link_ok(&self, u: u32, v: u32, shared: &[u32]) -> bool {
        let mut opposite: Vec<u32> = shared
            .iter()
            .map(|&f| {
                *self.faces[f as usize]
                    .iter()
                    .find(|&&w| w != u && w != v)
                    .unwrap()
            })
            .collect();
        opposite.sort_unstable();
        let (nu, nv) = (self.neighbours(u), self.neighbours(v));
        let common: Vec<u32> = nu
            .iter()
            .copied()
            .filter(|w| nv.binary_search(w).is_ok())
            .collect();
        if common != opposite {
            return false;
        }
        if shared.len() == 2 && self.on_boundary(u) && self.on_boundary(v) {
            return false;
        }
        opposite.iter().all(|&o| {
            let valence = self.neighbours(o).len();
            valence > 2 && (valence > 3 || self.on_boundary(o))
        })
    }

    /// Collapses `gone` into `keep` at `target`, removing `shared` faces.
    pub fn collapse(&mut self, keep: u32, gone: u32, target: [f64; 3], shared: &[u32]) {
        for &f in shared {
            self.face_alive[f as usize] = false;
        }
        let moved: Vec<u32> = self.faces_of(gone).collect();
        for f in moved {
            for w in &mut self.faces[f as usize] {
                if *w == gone {
                    *w = keep;
                }
            }
            self.vf[keep as usize].push(f);
        }
        self.vf[gone as usize].clear();
        let live = &self.face_alive;
        self.vf[keep as usize].retain(|&f| live[f as usize]);
        self.vf[keep as usize].sort_unstable();
        self.vf[keep as usize].dedup();
        self.pos[keep as usize] = target;
        self.alive[gone as usize] = false;
    }

    /// Compacts alive vertices and live faces, returning
    /// `(vertices, triangles, kept_vertex_ids, live_face_ids)`.
    /// When `only_used` is true, vertices with no live face are omitted.
    pub fn compact(&self, only_used: bool) -> (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<u32>, Vec<u32>) {
        let live: Vec<u32> = (0..self.faces.len() as u32)
            .filter(|&f| self.face_alive[f as usize])
            .collect();
        let mut keep = if only_used {
            vec![false; self.pos.len()]
        } else {
            self.alive.clone()
        };
        if only_used {
            for &f in &live {
                for v in self.faces[f as usize] {
                    keep[v as usize] = true;
                }
            }
        }
        let mut new_id = vec![u32::MAX; self.pos.len()];
        let mut kept = vec![];
        for (i, &k) in keep.iter().enumerate() {
            if k {
                new_id[i] = kept.len() as u32;
                kept.push(i as u32);
            }
        }
        let verts = kept.iter().map(|&i| self.pos[i as usize]).collect();
        let tris = live
            .iter()
            .map(|&f| self.faces[f as usize].map(|v| new_id[v as usize]))
            .collect();
        (verts, tris, kept, live)
    }
}
