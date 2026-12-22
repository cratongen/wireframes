use rayon::prelude::*;

use crate::exact::{self, Expansion, ImplicitPoint, V3};
use crate::intersect::point_in_triangle;
use crate::predicates::{Sign, orient2d, projection_axis, side_of_plane};
use crate::tolerance::key3;
use crate::{Aabb, Error, Mesh, Result};

/// Disjoint-set union over `0..n`, merging larger roots into smaller ones.
#[derive(Clone, Debug)]
pub struct UnionFind(Vec<u32>);

impl UnionFind {
    pub fn new(n: usize) -> Self {
        UnionFind((0..n as u32).collect())
    }

    pub fn find(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            let p = self.0[i as usize];
            self.0[i as usize] = self.0[p as usize];
            i = self.0[i as usize];
        }
        i
    }

    pub fn union(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b) as usize] = a.min(b);
    }
}

/// Undirected edges of a mesh with face and vertex incidence in CSR form.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeMap {
    /// Sorted endpoint pairs, ordered by `(min, max)`.
    pub edges: Vec<[u32; 2]>,
    /// Edge id of local edge `e` (corner `e` to `(e + 1) % 3`); `u32::MAX` for skipped faces.
    pub face_edges: Vec<[u32; 3]>,
    pub edge_face_offsets: Vec<u32>,
    /// Faces of each edge, ascending.
    pub edge_faces: Vec<u32>,
    pub vertex_face_offsets: Vec<u32>,
    pub vertex_faces: Vec<u32>,
}

impl EdgeMap {
    /// `skip` marks faces to leave out, such as degenerate ones.
    pub fn new(mesh: &Mesh, skip: Option<&[bool]>) -> EdgeMap {
        let tris = mesh.triangles();
        let nv = mesh.n_vertices();
        let nf = tris.len();
        let active_faces = match skip {
            None => nf,
            Some(s) => s.iter().filter(|&&b| !b).count(),
        };

        let mut keyed: Vec<(u64, u64)> = Vec::with_capacity(active_faces * 3);
        let mut vertex_face_offsets = vec![0u32; nv + 1];
        for (f, t) in tris.iter().enumerate() {
            if skip.is_some_and(|s| s[f]) {
                continue;
            }
            let f_hi = (f as u64) << 2;
            let [v0, v1, v2] = *t;
            let e0 = ((v0.min(v1) as u64) << 32) | (v0.max(v1) as u64);
            let e1 = ((v1.min(v2) as u64) << 32) | (v1.max(v2) as u64);
            let e2 = ((v2.min(v0) as u64) << 32) | (v2.max(v0) as u64);
            keyed.push((e0, f_hi));
            keyed.push((e1, f_hi | 1));
            keyed.push((e2, f_hi | 2));
            vertex_face_offsets[v0 as usize + 1] += 1;
            if v1 != v0 {
                vertex_face_offsets[v1 as usize + 1] += 1;
            }
            if v2 != v0 && v2 != v1 {
                vertex_face_offsets[v2 as usize + 1] += 1;
            }
        }

        if keyed.len() >= 16384 {
            keyed.par_sort_unstable();
        } else {
            keyed.sort_unstable();
        }

        let est_edges = active_faces * 3 / 2 + 16;
        let mut edges: Vec<[u32; 2]> = Vec::with_capacity(est_edges);
        let mut face_edges = vec![[u32::MAX; 3]; nf];
        let mut edge_face_offsets: Vec<u32> = Vec::with_capacity(est_edges + 1);
        edge_face_offsets.push(0);
        let mut edge_faces: Vec<u32> = Vec::with_capacity(keyed.len());

        let mut prev_key = u64::MAX;
        let mut cur_id = 0u32;
        let mut last_f = u32::MAX;
        for (key, fe) in keyed {
            let f = (fe >> 2) as u32;
            let e = (fe & 3) as usize;
            if key != prev_key {
                if prev_key != u64::MAX {
                    edge_face_offsets.push(edge_faces.len() as u32);
                }
                cur_id = edges.len() as u32;
                edges.push([(key >> 32) as u32, key as u32]);
                prev_key = key;
                last_f = u32::MAX;
            }
            face_edges[f as usize][e] = cur_id;
            if f != last_f {
                edge_faces.push(f);
                last_f = f;
            }
        }
        if !edges.is_empty() {
            edge_face_offsets.push(edge_faces.len() as u32);
        }

        for i in 0..nv {
            vertex_face_offsets[i + 1] += vertex_face_offsets[i];
        }
        let total_vf = vertex_face_offsets[nv] as usize;
        let mut vertex_faces = vec![0u32; total_vf];
        let mut cursor = vertex_face_offsets[..nv].to_vec();
        for (f, t) in tris.iter().enumerate() {
            if skip.is_some_and(|s| s[f]) {
                continue;
            }
            let fu = f as u32;
            let [v0, v1, v2] = *t;
            let p0 = cursor[v0 as usize] as usize;
            vertex_faces[p0] = fu;
            cursor[v0 as usize] += 1;
            if v1 != v0 {
                let p1 = cursor[v1 as usize] as usize;
                vertex_faces[p1] = fu;
                cursor[v1 as usize] += 1;
            }
            if v2 != v0 && v2 != v1 {
                let p2 = cursor[v2 as usize] as usize;
                vertex_faces[p2] = fu;
                cursor[v2 as usize] += 1;
            }
        }

        EdgeMap {
            edges,
            face_edges,
            edge_face_offsets,
            edge_faces,
            vertex_face_offsets,
            vertex_faces,
        }
    }

    pub fn faces_of_edge(&self, e: u32) -> &[u32] {
        let e = e as usize;
        &self.edge_faces[self.edge_face_offsets[e] as usize..self.edge_face_offsets[e + 1] as usize]
    }

    pub fn faces_of_vertex(&self, v: u32) -> &[u32] {
        let v = v as usize;
        &self.vertex_faces
            [self.vertex_face_offsets[v] as usize..self.vertex_face_offsets[v + 1] as usize]
    }

    pub fn boundary_edges(&self) -> Vec<u32> {
        (0..self.edges.len() as u32)
            .filter(|&e| self.faces_of_edge(e).len() == 1)
            .collect()
    }

    pub fn non_manifold_edges(&self) -> Vec<u32> {
        (0..self.edges.len() as u32)
            .filter(|&e| self.faces_of_edge(e).len() > 2)
            .collect()
    }

    /// Local edge index (`0..3`) of undirected edge `e` in face `f`.
    pub fn local_edge(&self, f: u32, e: u32) -> u8 {
        self.face_edges[f as usize]
            .iter()
            .position(|&id| id == e)
            .expect("face holds edge") as u8
    }

    /// Whether face `f` traverses undirected edge `e` from its smaller to its
    /// larger vertex index.
    pub fn is_forward(&self, mesh: &Mesh, f: u32, e: u32) -> bool {
        let t = mesh.triangles()[f as usize];
        let k = self.local_edge(f, e) as usize;
        t[k] < t[(k + 1) % 3]
    }

    /// Boundary loops in face direction and whether each is fillable (closed,
    /// at least 3 vertices, and no vertex with two outgoing boundary half-edges).
    pub fn boundary_loops(&self, mesh: &Mesh) -> Vec<(Vec<u32>, bool)> {
        let mut boundary: Vec<u32> = (0..self.edges.len() as u32)
            .filter_map(|e| match *self.faces_of_edge(e) {
                [f] => Some(3 * f + self.local_edge(f, e) as u32),
                _ => None,
            })
            .collect();
        boundary.sort_unstable();
        trace_boundary_loops(mesh, &boundary)
    }
}

/// Traces sorted boundary half-edges `h = 3 * f + e` into vertex loops,
/// returning `(vertices, fillable)` for each loop.
fn trace_boundary_loops(mesh: &Mesh, boundary: &[u32]) -> Vec<(Vec<u32>, bool)> {
    let tris = mesh.triangles();
    let origin = |h: u32| tris[(h / 3) as usize][(h % 3) as usize];
    let target = |h: u32| tris[(h / 3) as usize][((h % 3 + 1) % 3) as usize];
    let mut leaving: Vec<(u32, u32)> = boundary.iter().map(|&h| (origin(h), h)).collect();
    leaving.sort_unstable();
    let from_v = |v: u32| {
        let s = leaving.partition_point(|&(o, _)| o < v);
        let e = s + leaving[s..].iter().take_while(|&&(o, _)| o == v).count();
        &leaving[s..e]
    };
    let mut used = vec![false; 3 * tris.len()];
    let mut loops = vec![];
    for &start in boundary {
        if used[start as usize] {
            continue;
        }
        let first = origin(start);
        let mut ring = vec![];
        let mut h = start;
        let closed = loop {
            used[h as usize] = true;
            ring.push(origin(h));
            let v = target(h);
            match from_v(v).iter().find(|&&(_, g)| !used[g as usize]) {
                Some(&(_, g)) => h = g,
                None => break v == first,
            }
        };
        let fillable = closed && ring.len() >= 3 && ring.iter().all(|&v| from_v(v).len() == 1);
        loops.push((ring, fillable));
    }
    loops
}

/// Twin half-edges: half-edge `h = 3 * f + e` runs from corner `e` to `(e + 1) % 3`
/// of face `f`. Twins pair the two half-edges of an edge whatever their
/// directions; `u32::MAX` on the boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct HalfEdges {
    pub twin: Vec<u32>,
}

impl HalfEdges {
    /// `InvalidInput` when an edge has more than two faces.
    pub fn new(mesh: &Mesh) -> Result<HalfEdges> {
        let map = EdgeMap::new(mesh, None);
        let mut twin = vec![u32::MAX; 3 * mesh.n_faces()];
        let mut first_half = vec![u32::MAX; map.edges.len()];
        let mut has_overflow = false;
        for (f, ids) in map.face_edges.iter().enumerate() {
            let base = 3 * f as u32;
            for e in 0..3 {
                let id = ids[e] as usize;
                let h = base + e as u32;
                let prev = first_half[id];
                if prev == u32::MAX {
                    first_half[id] = h;
                } else if twin[prev as usize] == u32::MAX {
                    twin[prev as usize] = h;
                    twin[h as usize] = prev;
                } else {
                    has_overflow = true;
                }
            }
        }
        if has_overflow {
            let mut counts = vec![0u32; map.edges.len()];
            for ids in &map.face_edges {
                for &id in ids {
                    counts[id as usize] += 1;
                }
            }
            let (id, &cnt) = counts
                .iter()
                .enumerate()
                .find(|&(_, &c)| c > 2)
                .expect("overflow detected");
            let [u, v] = map.edges[id];
            return Err(Error::invalid(format!(
                "edge {u}-{v} has {cnt} half-edges; half-edges need at most 2"
            )));
        }
        Ok(HalfEdges { twin })
    }

    pub fn next(h: u32) -> u32 {
        h - h % 3 + (h + 1) % 3
    }

    pub fn prev(h: u32) -> u32 {
        h - h % 3 + (h + 2) % 3
    }

    pub fn face(h: u32) -> u32 {
        h / 3
    }

    pub fn origin(&self, mesh: &Mesh, h: u32) -> u32 {
        mesh.triangles()[(h / 3) as usize][(h % 3) as usize]
    }

    /// Vertex loops of boundary half-edges. Each loop starts at the smallest
    /// unused boundary half-edge and continues with the smallest unused one
    /// leaving the current vertex; a chain with no way on is returned open.
    pub fn boundary_loops(&self, mesh: &Mesh) -> Vec<Vec<u32>> {
        let boundary: Vec<u32> = (0..self.twin.len() as u32)
            .filter(|&h| self.twin[h as usize] == u32::MAX)
            .collect();
        trace_boundary_loops(mesh, &boundary)
            .into_iter()
            .map(|(ring, _)| ring)
            .collect()
    }

    /// Edge-connected component label per face, numbered by first face.
    pub fn components(&self, mesh: &Mesh) -> Vec<u32> {
        let n = mesh.n_faces();
        let mut label = vec![u32::MAX; n];
        let mut next = 0;
        let mut stack = vec![];
        for f in 0..n {
            if label[f] != u32::MAX {
                continue;
            }
            label[f] = next;
            stack.push(f as u32);
            while let Some(g) = stack.pop() {
                for e in 0..3 {
                    let t = self.twin[3 * g as usize + e];
                    if t != u32::MAX && label[(t / 3) as usize] == u32::MAX {
                        label[(t / 3) as usize] = next;
                        stack.push(t / 3);
                    }
                }
            }
            next += 1;
        }
        label
    }
}

/// How the oriented faces around one edge bound solid wedges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Radial {
    /// `[i, j]` per wedge of solid: face `i` runs against the edge and `j`,
    /// the next face counter-clockwise about the edge direction, runs along it.
    Paired(Vec<[usize; 2]>),
    /// Two faces lie in the same half-plane.
    Coincident,
    /// Directions do not alternate around the edge.
    Unbalanced,
}

/// Pairs oriented faces around one edge into the wedges of solid they bound.
/// `forward[i]`: face `i` runs the edge along its direction. `turn(a, b)`:
/// sign of the rotation from face `a`'s half-plane to face `b`'s about the
/// edge direction, positive when `b` lies less than a half turn
/// counter-clockwise. `same(a, b)`: whether two half-planes of one plane
/// coincide; asked only when `turn` is zero. Both must be exact.
pub fn radial_pairs(
    forward: &[bool],
    turn: impl Fn(usize, usize) -> Sign,
    same: impl Fn(usize, usize) -> bool,
) -> Radial {
    let n = forward.len();
    if n == 0 || n % 2 == 1 {
        return Radial::Unbalanced;
    }
    let half: Vec<u8> = (0..n)
        .map(|i| match (i, turn(0, i)) {
            (0, _) => 0,
            (_, Sign::Positive) => 1,
            (_, Sign::Negative) => 3,
            (_, Sign::Zero) if same(0, i) => 0,
            _ => 2,
        })
        .collect();
    if half[1..].contains(&0) || half.iter().filter(|&&h| h == 2).count() > 1 {
        return Radial::Coincident;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        half[a]
            .cmp(&half[b])
            .then_with(|| turn(a, b).flip().to_ordering().then(a.cmp(&b)))
    });
    if order
        .windows(2)
        .any(|w| half[w[0]] == half[w[1]] && turn(w[0], w[1]) != Sign::Positive)
    {
        return Radial::Coincident;
    }
    if (0..n).any(|k| forward[order[k]] == forward[order[(k + 1) % n]]) {
        return Radial::Unbalanced;
    }
    Radial::Paired(
        (0..n)
            .filter(|&k| !forward[order[k]])
            .map(|k| [order[k], order[(k + 1) % n]])
            .collect(),
    )
}

/// [`radial_pairs`] for faces of `mesh` around the edge whose endpoints have
/// the coordinates `p` and `q`, its direction `q - p`. A face without one
/// corner exactly at `p`, another at `q` and a third off their line bounds no
/// wedge, so the edge is [`Radial::Unbalanced`].
pub fn radial_pairs_at(mesh: &Mesh, faces: &[u32], p: [f64; 3], q: [f64; 3]) -> Radial {
    let (kp, kq) = (key3(p), key3(q));
    let o = |r: [f64; 3], k: usize| Sign::of(crate::predicates::orient2d_axis(p, q, r, k));
    let mut forward = vec![];
    let mut third = vec![];
    let mut axis = vec![];
    for &f in faces {
        let c = mesh.corners(f);
        let at = |k: [u64; 3]| (0..3).find(|&i| key3(c[i]) == k);
        let (Some(i), Some(j)) = (at(kp), at(kq)) else {
            return Radial::Unbalanced;
        };
        if i == j {
            return Radial::Unbalanced;
        }
        let r = c[3 - i - j];
        let Some(k) = (0..3).find(|&k| o(r, k) != Sign::Zero) else {
            return Radial::Unbalanced;
        };
        forward.push((i + 1) % 3 == j);
        third.push(r);
        axis.push(k);
    }
    let turn = |a: usize, b: usize| side_of_plane(third[b], p, q, third[a]);
    let same = |a: usize, b: usize| o(third[a], axis[a]) == o(third[b], axis[a]);
    radial_pairs(&forward, turn, same)
}

/// Shells of a mesh: faces joined across edges with two faces, and across
/// edges with more faces in the pairs [`radial_pairs_at`] finds there.
#[derive(Clone, Debug, PartialEq)]
pub struct Shells {
    /// Shell per face, numbered by first face; `u32::MAX` for faces `edges` skips.
    pub of: Vec<u32>,
    pub count: usize,
    /// Edges with more than two faces that do not pair into wedges of solid.
    pub non_manifold: Vec<u32>,
    /// Edges with more than two faces that pair into wedges of solid: shells
    /// touching each other, or one shell touching itself, along the edge.
    pub contacts: Vec<u32>,
    paired: std::collections::HashMap<u32, Vec<[u32; 2]>>,
}

impl Shells {
    pub fn new(mesh: &Mesh, edges: &EdgeMap) -> Shells {
        let n = mesh.n_faces();
        let mut uf = UnionFind::new(n);
        let mut paired = std::collections::HashMap::new();
        let (mut non_manifold, mut contacts) = (vec![], vec![]);
        for id in 0..edges.edges.len() as u32 {
            let fs = edges.faces_of_edge(id);
            if fs.len() > 2 {
                let [a, b] = edges.edges[id as usize].map(|i| mesh.vertices()[i as usize]);
                if let Radial::Paired(pairs) = radial_pairs_at(mesh, fs, a, b) {
                    let pairs: Vec<[u32; 2]> = pairs.iter().map(|p| p.map(|k| fs[k])).collect();
                    for &[x, y] in &pairs {
                        uf.union(x, y);
                    }
                    paired.insert(id, pairs);
                    contacts.push(id);
                    continue;
                }
                non_manifold.push(id);
            }
            for &g in fs.iter().skip(1) {
                uf.union(fs[0], g);
            }
        }
        let mut of = vec![u32::MAX; n];
        let mut root_label = vec![u32::MAX; n];
        let mut count = 0u32;
        for f in 0..n {
            if edges.face_edges[f][0] != u32::MAX {
                let r = uf.find(f as u32) as usize;
                let lbl = root_label[r];
                if lbl == u32::MAX {
                    root_label[r] = count;
                    of[f] = count;
                    count += 1;
                } else {
                    of[f] = lbl;
                }
            }
        }
        Shells {
            of,
            count: count as usize,
            non_manifold,
            contacts,
            paired,
        }
    }

    /// Whether each shell is closed and consistently wound (no boundary edges,
    /// no unpaired non-manifold edges, and no two-face edges with matching
    /// direction).
    pub fn closed_oriented(&self, mesh: &Mesh, edges: &EdgeMap) -> Vec<bool> {
        let mut closed = vec![true; self.count];
        for id in 0..edges.edges.len() as u32 {
            let fs = edges.faces_of_edge(id);
            let bad = match *fs {
                [_] => true,
                [a, b] => edges.is_forward(mesh, a, id) == edges.is_forward(mesh, b, id),
                _ => self.non_manifold.binary_search(&id).is_ok(),
            };
            if bad {
                for &f in fs {
                    closed[self.of[f as usize] as usize] = false;
                }
            }
        }
        closed
    }

    /// Zero-allocation iterator over face pairs joined across edge `id`.
    #[inline]
    pub fn for_each_link(&self, edges: &EdgeMap, id: u32, mut f: impl FnMut([u32; 2])) {
        if !self.paired.is_empty()
            && let Some(p) = self.paired.get(&id)
        {
            for &pair in p {
                f(pair);
            }
            return;
        }
        let fs = edges.faces_of_edge(id);
        if fs.len() == 2 {
            f([fs[0], fs[1]]);
        } else if fs.len() > 2 {
            for &g in &fs[1..] {
                f([fs[0], g]);
            }
        }
    }

    /// Face pairs joined across edge `id`: both faces of a two-face edge, the
    /// radial pairs of a contact, and every face with the first otherwise.
    pub fn links(&self, edges: &EdgeMap, id: u32) -> Vec<[u32; 2]> {
        if !self.paired.is_empty()
            && let Some(p) = self.paired.get(&id)
        {
            return p.clone();
        }
        let fs = edges.faces_of_edge(id);
        fs[1.min(fs.len())..].iter().map(|&g| [fs[0], g]).collect()
    }
}

fn perturb_tie(a: [f64; 2], b: [f64; 2]) -> Sign {
    match Sign::of(a[1] - b[1]) {
        Sign::Zero => Sign::of(b[0] - a[0]),
        s => s,
    }
}

/// Sign of `orient2d(a, b, p)` with `p` moved to `p + (e, e^2)` for an
/// infinitesimal `e > 0`, so it is never zero when `a != b`.
pub fn perturbed_orient(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> Sign {
    match Sign::of(orient2d(a, b, p)) {
        Sign::Zero => perturb_tie(a, b),
        s => s,
    }
}

#[inline]
fn tri_aabb_contains(c: [[f64; 3]; 3], p: [f64; 3]) -> bool {
    let min_x = c[0][0].min(c[1][0]).min(c[2][0]);
    let max_x = c[0][0].max(c[1][0]).max(c[2][0]);
    if p[0] < min_x || p[0] > max_x {
        return false;
    }
    let min_y = c[0][1].min(c[1][1]).min(c[2][1]);
    let max_y = c[0][1].max(c[1][1]).max(c[2][1]);
    if p[1] < min_y || p[1] > max_y {
        return false;
    }
    let min_z = c[0][2].min(c[1][2]).min(c[2][2]);
    let max_z = c[0][2].max(c[1][2]).max(c[2][2]);
    p[2] >= min_z && p[2] <= max_z
}

#[inline]
fn tri_aabb_hits_pos_z(c: [[f64; 3]; 3], p: [f64; 3]) -> bool {
    let min_x = c[0][0].min(c[1][0]).min(c[2][0]);
    let max_x = c[0][0].max(c[1][0]).max(c[2][0]);
    if p[0] < min_x || p[0] > max_x {
        return false;
    }
    let min_y = c[0][1].min(c[1][1]).min(c[2][1]);
    let max_y = c[0][1].max(c[1][1]).max(c[2][1]);
    if p[1] < min_y || p[1] > max_y {
        return false;
    }
    let max_z = c[0][2].max(c[1][2]).max(c[2][2]);
    p[2] <= max_z
}

/// Exact location of `p` against the closed triangle set `faces`: -1 inside,
/// 0 on a face, 1 outside. Counts crossings of the ray `+z` from `p` with
/// symbolic perturbation of `p` in plan; meaningful when `faces` bound a closed
/// set. Brute force over every face.
pub fn locate_point(vertices: &[[f64; 3]], faces: &[[u32; 3]], p: [f64; 3]) -> i8 {
    let corners = |t: &[u32; 3]| t.map(|i| vertices[i as usize]);
    if faces.iter().any(|t| {
        let c = corners(t);
        tri_aabb_contains(c, p)
            && !crate::predicates::collinear3(c[0], c[1], c[2])
            && point_in_triangle(p, c)
    }) {
        return 0;
    }
    let crossings = faces
        .iter()
        .filter(|t| {
            let c = corners(t);
            tri_aabb_hits_pos_z(c, p) && ray_crosses(c, p)
        })
        .count();
    if crossings % 2 == 1 { -1 } else { 1 }
}

/// Whether the ray `+z` from `p` (perturbed in plan) crosses face `c`. `p` must
/// not lie on the closed face.
pub fn ray_crosses(c: [[f64; 3]; 3], p: [f64; 3]) -> bool {
    let plan = c.map(|v| [v[0], v[1]]);
    let s = Sign::of(orient2d(plan[0], plan[1], plan[2]));
    if s == Sign::Zero {
        return false;
    }
    let q = [p[0], p[1]];
    if (0..3).any(|i| perturbed_orient(plan[i], plan[(i + 1) % 3], q) != s) {
        return false;
    }
    side_of_plane(p, c[0], c[1], c[2]) == s.flip()
}

/// [`ray_crosses`] for the exact homogeneous point `x / w` with `w > 0`, using
/// the same plan perturbation. The point must not lie on the closed face.
pub fn ray_crosses_h(c: [[f64; 3]; 3], x: &V3, w: &Expansion) -> bool {
    let iw = w.interval();
    let ix = [x[0].interval(), x[1].interval(), x[2].interval()];
    let iv_ok = iw.lo > 0.0 && iw.hi.is_finite();
    if iv_ok {
        let min_x = c[0][0].min(c[1][0]).min(c[2][0]);
        let max_x = c[0][0].max(c[1][0]).max(c[2][0]);
        if ix[0].sub(iw.mul(exact::Iv::exact(min_x))).hi < 0.0
            || ix[0].sub(iw.mul(exact::Iv::exact(max_x))).lo > 0.0
        {
            return false;
        }
        let min_y = c[0][1].min(c[1][1]).min(c[2][1]);
        let max_y = c[0][1].max(c[1][1]).max(c[2][1]);
        if ix[1].sub(iw.mul(exact::Iv::exact(min_y))).hi < 0.0
            || ix[1].sub(iw.mul(exact::Iv::exact(max_y))).lo > 0.0
        {
            return false;
        }
        let max_z = c[0][2].max(c[1][2]).max(c[2][2]);
        if ix[2].sub(iw.mul(exact::Iv::exact(max_z))).lo > 0.0 {
            return false;
        }
    }

    let plan = c.map(|v| [v[0], v[1]]);
    let s = Sign::of(orient2d(plan[0], plan[1], plan[2]));
    if s == Sign::Zero {
        return false;
    }
    let side = |a: [f64; 2], b: [f64; 2]| {
        if iv_ok {
            let o_iv = exact::Iv::exact(b[0])
                .sub(exact::Iv::exact(a[0]))
                .mul(ix[1].sub(iw.mul(exact::Iv::exact(a[1]))))
                .sub(
                    exact::Iv::exact(b[1])
                        .sub(exact::Iv::exact(a[1]))
                        .mul(ix[0].sub(iw.mul(exact::Iv::exact(a[0])))),
                );
            if let Some(t) = o_iv.sign()
                && t != Sign::Zero
            {
                return t;
            }
        }
        let o = Expansion::diff_f64(b[0], a[0])
            .product(&x[1].diff(&w.scale(a[1])))
            .diff(&Expansion::diff_f64(b[1], a[1]).product(&x[0].diff(&w.scale(a[0]))));
        match o.sign() {
            Sign::Zero => perturb_tie(a, b),
            t => t,
        }
    };
    if (0..3).any(|i| side(plan[i], plan[(i + 1) % 3]) != s) {
        return false;
    }
    if iv_ok {
        let below_iv = [0, 1, 2].map(|k| iw.mul(exact::Iv::exact(c[0][k])).sub(ix[k]));
        if let Some(ps) = exact::iv_dot(exact::iv_normal(c[0], c[1], c[2]), below_iv).sign()
            && ps != Sign::Zero
        {
            return ps == s;
        }
    }
    let below = [0, 1, 2].map(|k| w.scale(c[0][k]).diff(&x[k]));
    exact::dot(&exact::normal(c[0], c[1], c[2]), &below).sign() == s
}

/// [`locate_point`] for the exact homogeneous point `hp / hw` with `hw > 0`.
fn locate_homogeneous(vertices: &[[f64; 3]], faces: &[[u32; 3]], hp: &V3, hw: &Expansion) -> i8 {
    let corners = |t: &[u32; 3]| t.map(|i| vertices[i as usize]);
    let on = |c: [[f64; 3]; 3]| {
        let rel = [0, 1, 2].map(|k| hw.scale(c[0][k]).diff(&hp[k]));
        exact::dot(&exact::normal(c[0], c[1], c[2]), &rel).sign() == Sign::Zero
            && projection_axis(c).is_some_and(|drop| {
                let (ii, jj) = crate::predicates::kept_axes(drop);
                let s = Sign::of(crate::predicates::orient2d_axis(c[0], c[1], c[2], drop));
                (0..3).all(|e| {
                    let (a, b) = (c[e], c[(e + 1) % 3]);
                    let o = Expansion::diff_f64(b[ii], a[ii])
                        .product(&hp[jj].diff(&hw.scale(a[jj])))
                        .diff(
                            &Expansion::diff_f64(b[jj], a[jj])
                                .product(&hp[ii].diff(&hw.scale(a[ii]))),
                        );
                    o.sign() != s.flip()
                })
            })
    };
    if faces.iter().any(|t| on(corners(t))) {
        return 0;
    }
    if faces
        .iter()
        .filter(|t| ray_crosses_h(corners(t), hp, hw))
        .count()
        % 2
        == 1
    {
        -1
    } else {
        1
    }
}

/// [`locate_point`] for an exact implicit point, with the same ray and
/// perturbation.
pub fn locate_implicit(vertices: &[[f64; 3]], faces: &[[u32; 3]], p: &ImplicitPoint) -> i8 {
    let (hp, hw) = p.pos_homogeneous();
    locate_homogeneous(vertices, faces, &hp, &hw)
}

/// An exact point strictly inside the segment `pq`: where it meets the axis
/// plane through a float strictly between two of its coordinates.
fn inside_segment(p: [f64; 3], q: [f64; 3]) -> Option<ImplicitPoint> {
    (0..3).find_map(|k| {
        let (lo, hi) = (p[k].min(q[k]), p[k].max(q[k]));
        let c = lo * 0.5 + hi * 0.5;
        (lo < c && c < hi).then(|| {
            let mut r = [0.0; 3];
            r[k] = c;
            let (mut s, mut t) = (r, r);
            s[(k + 1) % 3] = 1.0;
            t[(k + 2) % 3] = 1.0;
            ImplicitPoint::Lpi { p, q, r, s, t }
        })
    })
}

/// Location of the closed shell `inner` against the closed shell `outer`: -1
/// inside, 1 outside. Taken from the first vertex of `inner` off `outer`,
/// else from an exact point inside the first edge of `inner` off `outer`,
/// else from the exact centroid of the first face of `inner` off `outer`
/// (shells may touch at every vertex and edge); `None` when all of those lie
/// on `outer`.
pub fn shell_location(vertices: &[[f64; 3]], inner: &[[u32; 3]], outer: &[[u32; 3]]) -> Option<i8> {
    let v = |i: u32| vertices[i as usize];
    if let Some(l) = inner
        .iter()
        .flatten()
        .map(|&i| locate_point(vertices, outer, v(i)))
        .find(|&l| l != 0)
    {
        return Some(l);
    }
    if let Some(l) = inner
        .iter()
        .flat_map(|t| (0..3).map(move |e| (t[e], t[(e + 1) % 3])))
        .filter_map(|(a, b)| inside_segment(v(a), v(b)))
        .map(|p| locate_implicit(vertices, outer, &p))
        .find(|&l| l != 0)
    {
        return Some(l);
    }
    let hw = Expansion::from_f64(3.0);
    inner
        .iter()
        .map(|t| t.map(v))
        .filter(|c| projection_axis(*c).is_some())
        .map(|c| {
            let hp = [0, 1, 2].map(|k| {
                Expansion::from_f64(c[0][k])
                    .sum(&Expansion::from_f64(c[1][k]))
                    .sum(&Expansion::from_f64(c[2][k]))
            });
            locate_homogeneous(vertices, outer, &hp, &hw)
        })
        .find(|&l| l != 0)
}

/// For each closed shell in `shells`, how many other shells in `shells`
/// strictly contain it.
pub fn shell_depths(vertices: &[[f64; 3]], shells: &[Vec<[u32; 3]>]) -> Vec<usize> {
    let boxes: Vec<Aabb> = shells
        .iter()
        .map(|faces| {
            faces.iter().flatten().fold(Aabb::empty(), |b, &i| {
                let p = vertices[i as usize];
                b.union(&Aabb { min: p, max: p })
            })
        })
        .collect();
    (0..shells.len())
        .into_par_iter()
        .map(|s| {
            (0..shells.len())
                .filter(|&t| {
                    t != s
                        && boxes[t].contains_box(&boxes[s])
                        && shell_location(vertices, &shells[s], &shells[t]) == Some(-1)
                })
                .count()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn edge_map_of_a_cube() {
        let m = fixtures::cube();
        let e = EdgeMap::new(&m, None);
        assert_eq!(e.edges.len(), 18);
        assert!(e.boundary_edges().is_empty() && e.non_manifold_edges().is_empty());
        assert!(e.edges.windows(2).all(|w| w[0] < w[1]));
        for (f, ids) in e.face_edges.iter().enumerate() {
            for &id in ids {
                assert!(e.faces_of_edge(id).contains(&(f as u32)));
            }
        }
        let fan: usize = (0..8).map(|v| e.faces_of_vertex(v).len()).sum();
        assert_eq!(fan, 36);
        let skip: Vec<bool> = (0..12).map(|f| f == 0).collect();
        let e = EdgeMap::new(&m, Some(&skip));
        assert_eq!(e.boundary_edges().len(), 3);
        assert_eq!(e.face_edges[0], [u32::MAX; 3]);
    }

    #[test]
    fn half_edges_twins_loops_and_components() {
        let m = fixtures::open_cube();
        let h = HalfEdges::new(&m).unwrap();
        for (a, &b) in h.twin.iter().enumerate() {
            if b != u32::MAX {
                assert_eq!(h.twin[b as usize], a as u32);
            }
        }
        let loops = h.boundary_loops(&m);
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].len(), 4);
        let two = Mesh::concat(&[&fixtures::cube(), &fixtures::tetrahedron()]).unwrap();
        let labels = HalfEdges::new(&two).unwrap().components(&two);
        assert_eq!(labels.iter().filter(|&&l| l == 0).count(), 12);
        assert_eq!(labels.iter().filter(|&&l| l == 1).count(), 4);
        assert!(HalfEdges::new(&fixtures::broken::non_manifold_fin()).is_err());
        assert_eq!(
            (HalfEdges::next(5), HalfEdges::prev(3), HalfEdges::face(7)),
            (3, 5, 2)
        );
    }

    #[test]
    fn locate_point_in_a_cube() {
        let m = fixtures::cube();
        let loc = |p| locate_point(m.vertices(), m.triangles(), p);
        assert_eq!(loc([0.5, 0.5, 0.5]), -1);
        assert_eq!(loc([0.5, 0.5, 1.5]), 1);
        assert_eq!(loc([1.0, 1.0, 1.0]), 0);
        assert_eq!(loc([0.5, 0.5, 1.0]), 0);
        assert_eq!(loc([0.0, 0.0, 0.5]), 0);
        assert_eq!(loc([0.5, 0.5, -0.5]), 1);
        assert_eq!(loc([1.0, 0.5, -0.5]), 1);
        assert_eq!(loc([0.5, 0.5, 0.5f64.next_up()]), -1);
    }

    proptest::proptest! {
        #[test]
        fn locate_matches_box_test_on_grid_points(g in proptest::array::uniform3(-2i32..=6)) {
            let m = fixtures::cube();
            let p = g.map(|x| x as f64 * 0.25);
            let inside = p.iter().all(|&x| 0.0 < x && x < 1.0);
            let on = p.iter().all(|&x| (0.0..=1.0).contains(&x)) && !inside;
            let want = if inside { -1 } else if on { 0 } else { 1 };
            proptest::prop_assert_eq!(locate_point(m.vertices(), m.triangles(), p), want);
        }

        #[test]
        fn locate_implicit_matches_locate_point(g in proptest::array::uniform3(-2i32..=14), which in 0usize..3) {
            let m = [fixtures::cube(), fixtures::nested_shells(), fixtures::sphere(1)][which].clone();
            let p = g.map(|x| x as f64 * 0.25 - 0.5);
            let want = locate_point(m.vertices(), m.triangles(), p);
            proptest::prop_assert_eq!(locate_implicit(m.vertices(), m.triangles(), &ImplicitPoint::Explicit(p)), want);
            let q = [p[0] + 0.5, p[1], p[2] + 0.25];
            let x = inside_segment(p, q).expect("coordinates far apart");
            let at = x.to_f64();
            proptest::prop_assert!(at[0] > p[0] && at[0] < q[0]);
        }
    }
}
