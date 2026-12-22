use std::ops::{Deref, DerefMut};

use wireframes_core::Mesh;

use crate::geom::{dist, ekey, face_normal};

/// Stack-backed `u32` buffer avoiding heap allocation in the common low-valence case.
pub(crate) struct SmallU32<const N: usize> {
    inline: [u32; N],
    len: usize,
    overflow: Option<Vec<u32>>,
}

impl<const N: usize> SmallU32<N> {
    #[inline]
    pub fn new() -> Self {
        Self {
            inline: [0; N],
            len: 0,
            overflow: None,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        if let Some(ref mut v) = self.overflow {
            v.clear();
        }
    }

    #[inline]
    pub fn push(&mut self, val: u32) {
        if let Some(ref mut v) = self.overflow {
            v.push(val);
        } else if self.len < N {
            self.inline[self.len] = val;
            self.len += 1;
        } else {
            let mut v = Vec::with_capacity(N * 2);
            v.extend_from_slice(&self.inline[..self.len]);
            v.push(val);
            self.overflow = Some(v);
        }
    }

    #[inline]
    pub fn dedup(&mut self) {
        if let Some(ref mut v) = self.overflow {
            v.dedup();
        } else if self.len > 1 {
            let mut w = 1;
            for r in 1..self.len {
                if self.inline[r] != self.inline[w - 1] {
                    self.inline[w] = self.inline[r];
                    w += 1;
                }
            }
            self.len = w;
        }
    }
}

impl<const N: usize> Deref for SmallU32<N> {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &[u32] {
        match self.overflow {
            Some(ref v) => v.as_slice(),
            None => &self.inline[..self.len],
        }
    }
}

impl<const N: usize> DerefMut for SmallU32<N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u32] {
        match self.overflow {
            Some(ref mut v) => v.as_mut_slice(),
            None => &mut self.inline[..self.len],
        }
    }
}

pub(crate) type SmallFaces = SmallU32<8>;
pub(crate) type SmallVerts = SmallU32<32>;

/// Mutable triangle mesh with vertex-to-face adjacency and incrementally
/// maintained per-vertex `valence` and `is_boundary` for local topological edits.
pub(crate) struct EditMesh {
    pub pos: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub face_alive: Vec<bool>,
    pub vf: Vec<Vec<u32>>,
    pub alive: Vec<bool>,
    pub is_boundary: Vec<bool>,
    pub valence: Vec<u32>,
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
        let mut em = EditMesh {
            pos: mesh.vertices().to_vec(),
            faces: mesh.triangles().to_vec(),
            face_alive: vec![true; mesh.n_faces()],
            vf,
            alive: vec![true; n],
            is_boundary: vec![false; n],
            valence: vec![0; n],
        };
        let mut buf = SmallU32::<64>::new();
        for v in 0..n as u32 {
            em.recompute_vertex_with_buf(v, &mut buf);
        }
        em
    }

    #[inline]
    fn recompute_vertex_with_buf(&mut self, v: u32, buf: &mut SmallU32<64>) {
        buf.clear();
        for &f in &self.vf[v as usize] {
            if !self.face_alive[f as usize] {
                continue;
            }
            for &w in &self.faces[f as usize] {
                if w != v {
                    buf.push(w);
                }
            }
        }
        if buf.is_empty() {
            self.valence[v as usize] = 0;
            self.is_boundary[v as usize] = false;
            return;
        }
        buf.sort_unstable();
        let s = &buf[..];
        let mut distinct = 0u32;
        let mut boundary = false;
        let mut i = 0;
        while i < s.len() {
            let val = s[i];
            let mut j = i + 1;
            while j < s.len() && s[j] == val {
                j += 1;
            }
            distinct += 1;
            if j - i == 1 {
                boundary = true;
            }
            i = j;
        }
        self.valence[v as usize] = distinct;
        self.is_boundary[v as usize] = boundary;
    }

    pub fn recompute_vertex(&mut self, v: u32) {
        let mut buf = SmallU32::<64>::new();
        self.recompute_vertex_with_buf(v, &mut buf);
    }

    #[inline]
    pub fn faces_of(&self, v: u32) -> impl Iterator<Item = u32> + '_ {
        self.vf[v as usize]
            .iter()
            .copied()
            .filter(|&f| self.face_alive[f as usize])
    }

    pub fn neighbours_into(&self, v: u32, out: &mut SmallVerts) {
        out.clear();
        for f in self.faces_of(v) {
            for w in self.faces[f as usize] {
                if w != v {
                    out.push(w);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }

    #[inline]
    pub fn neighbours_small(&self, v: u32) -> SmallVerts {
        let mut out = SmallVerts::new();
        self.neighbours_into(v, &mut out);
        out
    }

    pub fn edge_faces(&self, a: u32, b: u32) -> SmallFaces {
        let mut out = SmallFaces::new();
        let (scan, other) = if self.vf[a as usize].len() <= self.vf[b as usize].len() {
            (a, b)
        } else {
            (b, a)
        };
        for f in self.faces_of(scan) {
            if self.faces[f as usize].contains(&other) {
                out.push(f);
            }
        }
        out
    }

    #[inline]
    pub fn has_edge(&self, a: u32, b: u32) -> bool {
        let (scan, other) = if self.vf[a as usize].len() <= self.vf[b as usize].len() {
            (a, b)
        } else {
            (b, a)
        };
        self.faces_of(scan)
            .any(|f| self.faces[f as usize].contains(&other))
    }

    pub fn boundary_neighbours_into(&self, v: u32, out: &mut SmallVerts) {
        out.clear();
        if !self.is_boundary[v as usize] {
            return;
        }
        let mut buf = SmallU32::<64>::new();
        for f in self.faces_of(v) {
            for w in self.faces[f as usize] {
                if w != v {
                    buf.push(w);
                }
            }
        }
        buf.sort_unstable();
        let s = &buf[..];
        let mut i = 0;
        while i < s.len() {
            let val = s[i];
            let mut j = i + 1;
            while j < s.len() && s[j] == val {
                j += 1;
            }
            if j - i == 1 {
                out.push(val);
            }
            i = j;
        }
    }

    pub fn edges(&self) -> Vec<(u32, u32)> {
        let mut e: Vec<(u32, u32)> = Vec::with_capacity(self.faces.len() * 3);
        for (f, t) in self.faces.iter().enumerate() {
            if self.face_alive[f] {
                e.push(ekey(t[0], t[1]));
                e.push(ekey(t[1], t[2]));
                e.push(ekey(t[2], t[0]));
            }
        }
        e.sort_unstable();
        e.dedup();
        e
    }

    #[inline]
    pub fn face_normal(&self, f: u32) -> [f64; 3] {
        face_normal(self.faces[f as usize].map(|v| self.pos[v as usize]))
    }

    #[inline]
    pub fn edge_len(&self, a: u32, b: u32) -> f64 {
        dist(self.pos[a as usize], self.pos[b as usize])
    }

    /// Topological link condition for collapsing `(u, v)` with incident
    /// `shared` faces. Callers enforce their own `shared.len()` rule.
    pub fn link_ok(&self, u: u32, v: u32, shared: &[u32]) -> bool {
        if shared.len() == 2 && self.is_boundary[u as usize] && self.is_boundary[v as usize] {
            return false;
        }
        let mut opposite = SmallFaces::new();
        for &f in shared {
            let o = *self.faces[f as usize]
                .iter()
                .find(|&&w| w != u && w != v)
                .unwrap();
            let val = self.valence[o as usize];
            if !(val > 2 && (val > 3 || self.is_boundary[o as usize])) {
                return false;
            }
            opposite.push(o);
        }
        opposite.sort_unstable();

        let nu = self.neighbours_small(u);
        let nv = self.neighbours_small(v);
        let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
        while i < nu.len() && j < nv.len() {
            let a = nu[i];
            let b = nv[j];
            if a < b {
                i += 1;
            } else if b < a {
                j += 1;
            } else {
                if k >= opposite.len() || opposite[k] != a {
                    return false;
                }
                k += 1;
                i += 1;
                j += 1;
            }
        }
        k == opposite.len()
    }

    /// Collapses `gone` into `keep` at `target`, removing `shared` faces.
    pub fn collapse(&mut self, keep: u32, gone: u32, target: [f64; 3], shared: &[u32]) {
        let mut opposite = SmallFaces::new();
        for &f in shared {
            for &w in &self.faces[f as usize] {
                if w != keep && w != gone {
                    opposite.push(w);
                }
            }
            self.face_alive[f as usize] = false;
        }
        let mut moved = SmallVerts::new();
        for f in self.faces_of(gone) {
            moved.push(f);
        }
        for &f in &*moved {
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
        self.valence[gone as usize] = 0;
        self.is_boundary[gone as usize] = false;

        let mut buf = SmallU32::<64>::new();
        self.recompute_vertex_with_buf(keep, &mut buf);
        opposite.sort_unstable();
        opposite.dedup();
        for &o in &*opposite {
            self.recompute_vertex_with_buf(o, &mut buf);
        }
    }

    pub fn push_vertex(&mut self, p: [f64; 3]) -> u32 {
        let id = self.pos.len() as u32;
        self.pos.push(p);
        self.alive.push(true);
        self.vf.push(Vec::new());
        self.is_boundary.push(false);
        self.valence.push(0);
        id
    }

    pub fn flip_edge(
        &mut self,
        ab: [u32; 2],
        cd: [u32; 2],
        fs: [u32; 2],
        new_faces: [[u32; 3]; 2],
    ) {
        let [a, b] = ab;
        let [c, d] = cd;
        let [f1, f2] = fs;
        self.faces[f1 as usize] = new_faces[0];
        self.faces[f2 as usize] = new_faces[1];
        self.vf[b as usize].retain(|&f| f != f1);
        self.vf[a as usize].retain(|&f| f != f2);
        self.vf[c as usize].push(f2);
        self.vf[d as usize].push(f1);
        self.valence[a as usize] -= 1;
        self.valence[b as usize] -= 1;
        self.valence[c as usize] += 1;
        self.valence[d as usize] += 1;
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
