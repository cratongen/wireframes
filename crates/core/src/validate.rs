use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use rayon::prelude::*;

use crate::exact::shell_volume_sign;
use crate::intersect::{SegTri, TriTri, seg_tri, tri_tri_with_signs};
use crate::predicates::{Sign, collinear3, side_of_plane};
use crate::tolerance::{self, key3};
use crate::topology::{Radial, Shells, UnionFind, radial_pairs_at, shell_depths};
use crate::{Aabb, Bvh, EdgeMap, Mesh, Result};

/// Fast non-cryptographic 64-bit hasher for integer/coordinate-key hash maps.
#[derive(Clone, Default)]
pub(crate) struct FxBuildHasher;

pub(crate) struct FxHasher(u64);

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;
    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.0;
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(K);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(K);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;

/// Declaration order is the sort order of problems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MeshProblemKind {
    /// Repeated corner index, or three exactly collinear corners.
    DegenerateFace,
    /// Same corner set as an earlier face.
    DuplicateFace,
    /// Within the tolerance of an earlier vertex.
    DuplicateVertex,
    /// Edge of exactly one face.
    BoundaryEdge,
    /// Edge of three or more faces.
    NonManifoldEdge,
    /// Its faces form more than one edge-connected fan.
    NonManifoldVertex,
    /// Edge whose two faces run it the same way.
    InconsistentWinding,
    /// Closed shell wound against its nesting parity.
    InwardShell,
    /// Two faces meet where they should not (crossing or touching).
    SelfIntersection,
    /// Two coplanar faces overlap with positive area.
    CoplanarOverlap,
    /// No face uses the vertex.
    UnusedVertex,
}

impl MeshProblemKind {
    pub fn name(&self) -> &'static str {
        match self {
            MeshProblemKind::DegenerateFace => "degenerate_face",
            MeshProblemKind::DuplicateFace => "duplicate_face",
            MeshProblemKind::DuplicateVertex => "duplicate_vertex",
            MeshProblemKind::BoundaryEdge => "boundary_edge",
            MeshProblemKind::NonManifoldEdge => "non_manifold_edge",
            MeshProblemKind::NonManifoldVertex => "non_manifold_vertex",
            MeshProblemKind::InconsistentWinding => "inconsistent_winding",
            MeshProblemKind::InwardShell => "inward_shell",
            MeshProblemKind::SelfIntersection => "self_intersection",
            MeshProblemKind::CoplanarOverlap => "coplanar_overlap",
            MeshProblemKind::UnusedVertex => "unused_vertex",
        }
    }
}

/// One defect. Edge problems give the `face` holding the edge, its local `edge`
/// (corner `edge` to `(edge + 1) % 3`) and that edge's first `vertex`.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshProblem {
    pub kind: MeshProblemKind,
    pub face: Option<u32>,
    pub vertex: Option<u32>,
    pub edge: Option<u8>,
    /// Earlier duplicate, other face of an edge, or earlier face of a pair.
    pub other: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct MeshSummary {
    pub degenerate_faces: usize,
    pub duplicate_faces: usize,
    pub duplicate_vertices: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub non_manifold_vertices: usize,
    pub inconsistent_edges: usize,
    pub shells: usize,
    pub inward_shells: usize,
    pub self_intersections: usize,
    pub coplanar_overlaps: usize,
    pub unused_vertices: usize,
    /// Edge locations where closed shells touch each other or themselves:
    /// exactly coincident edges with more than two faces that pair into
    /// wedges of solid. Information, not a defect.
    pub touching_shell_edges: usize,
    /// Point locations where more than one vertex umbrella of closed shells
    /// meets, ends of touching edges included. Information, not a defect.
    pub touching_shell_vertices: usize,
    pub is_closed: bool,
}

impl MeshSummary {
    fn defect_pairs(&self) -> [(&'static str, usize); 10] {
        [
            ("degenerate_faces", self.degenerate_faces),
            ("duplicate_faces", self.duplicate_faces),
            ("duplicate_vertices", self.duplicate_vertices),
            ("boundary_edges", self.boundary_edges),
            ("non_manifold_edges", self.non_manifold_edges),
            ("non_manifold_vertices", self.non_manifold_vertices),
            ("inconsistent_edges", self.inconsistent_edges),
            ("inward_shells", self.inward_shells),
            ("self_intersections", self.self_intersections),
            ("coplanar_overlaps", self.coplanar_overlaps),
        ]
    }

    /// Closed, and every count except `shells`, `unused_vertices` and the
    /// touching counts is zero.
    pub fn is_solid(&self) -> bool {
        self.is_closed && self.defect_pairs().iter().all(|&(_, n)| n == 0)
    }

    /// The nonzero defect counts as `name=count`, comma separated, with
    /// `not closed` when open and nothing else is counted; `no defects` for a
    /// solid.
    pub fn defects(&self) -> String {
        let out: Vec<String> = self
            .defect_pairs()
            .into_iter()
            .filter(|&(_, v)| v != 0)
            .map(|(n, v)| format!("{n}={v}"))
            .collect();
        if !out.is_empty() {
            out.join(", ")
        } else if !self.is_closed {
            "not closed".into()
        } else {
            "no defects".into()
        }
    }

    /// Counts in a stable order, `is_closed` last as 0 or 1.
    pub fn to_pairs(&self) -> Vec<(&'static str, i64)> {
        let d = self.defect_pairs();
        let mut out: Vec<_> = d[..7].iter().map(|&(k, v)| (k, v as i64)).collect();
        out.push(("shells", self.shells as i64));
        out.extend(d[7..].iter().map(|&(k, v)| (k, v as i64)));
        out.extend([
            ("unused_vertices", self.unused_vertices as i64),
            ("touching_shell_edges", self.touching_shell_edges as i64),
            (
                "touching_shell_vertices",
                self.touching_shell_vertices as i64,
            ),
            ("is_closed", self.is_closed as i64),
        ]);
        out
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeshReport {
    pub summary: MeshSummary,
    /// Sorted by kind, then face, vertex, other and edge.
    pub problems: Vec<MeshProblem>,
}

/// True for faces with a repeated corner index or exactly collinear corners.
pub fn degenerate_mask(mesh: &Mesh) -> Vec<bool> {
    let tris = mesh.triangles();
    let v = mesh.vertices();
    let is_degen = |&[a, b, c]: &[u32; 3]| {
        a == b || b == c || a == c || collinear3(v[a as usize], v[b as usize], v[c as usize])
    };
    if tris.len() >= 4096 {
        tris.par_iter().map(is_degen).collect()
    } else {
        tris.iter().map(is_degen).collect()
    }
}

fn sort_dedup<T: Ord>(v: &mut Vec<T>) {
    v.sort_unstable();
    v.dedup();
}

fn within_tol(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    let d = [0, 1, 2].map(|k| (a[k] - b[k]).abs());
    let m = d[0].max(d[1]).max(d[2]);
    if m == 0.0 {
        return true;
    }
    if m > tol {
        return false;
    }
    let s = [d[0] / m, d[1] / m, d[2] / m];
    m * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt() <= tol
}

/// Calls `f(i, j)` for every pair of vertices with `j < i` within Euclidean
/// distance `tol` (`tol > 0`).
pub fn for_each_pair_within(vertices: &[[f64; 3]], tol: f64, mut f: impl FnMut(u32, u32)) {
    debug_assert!(tol > 0.0);
    let cell = |x: f64| (x / tol).floor() as i64;
    let mut grid: FxHashMap<[i64; 3], Vec<u32>> =
        FxHashMap::with_capacity_and_hasher(vertices.len(), FxBuildHasher);
    for (i, &p) in vertices.iter().enumerate() {
        let c = p.map(cell);
        for dx in -1..=1i64 {
            let Some(kx) = c[0].checked_add(dx) else {
                continue;
            };
            for dy in -1..=1i64 {
                let Some(ky) = c[1].checked_add(dy) else {
                    continue;
                };
                for dz in -1..=1i64 {
                    let Some(kz) = c[2].checked_add(dz) else {
                        continue;
                    };
                    for &j in grid.get(&[kx, ky, kz]).into_iter().flatten() {
                        if within_tol(p, vertices[j as usize], tol) {
                            f(i as u32, j);
                        }
                    }
                }
            }
        }
        grid.entry(c).or_default().push(i as u32);
    }
}

/// For each vertex, the earliest vertex within `tolerance` of it (itself if none).
pub fn earliest_within(vertices: &[[f64; 3]], tolerance: f64) -> Vec<u32> {
    if tolerance == 0.0 {
        let mut seen: FxHashMap<[u64; 3], u32> =
            FxHashMap::with_capacity_and_hasher(vertices.len(), FxBuildHasher);
        return vertices
            .iter()
            .enumerate()
            .map(|(i, &p)| *seen.entry(key3(p)).or_insert(i as u32))
            .collect();
    }
    earliest_within_by(vertices, tolerance, |_, _| true)
}

/// For each vertex `i`, the earliest vertex `j` within `tolerance` of it with
/// `keep(i, j)` (itself if none).
fn earliest_within_by(
    vertices: &[[f64; 3]],
    tolerance: f64,
    keep: impl Fn(u32, u32) -> bool,
) -> Vec<u32> {
    if tolerance == 0.0 {
        let mut seen: FxHashMap<[u64; 3], Vec<u32>> =
            FxHashMap::with_capacity_and_hasher(vertices.len(), FxBuildHasher);
        return vertices
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let group = seen.entry(key3(p)).or_default();
                let w = group
                    .iter()
                    .copied()
                    .find(|&j| keep(i as u32, j))
                    .unwrap_or(i as u32);
                group.push(i as u32);
                w
            })
            .collect();
    }
    let mut out: Vec<u32> = (0..vertices.len() as u32).collect();
    for_each_pair_within(vertices, tolerance, |i, j| {
        if j < out[i as usize] && keep(i, j) {
            out[i as usize] = j;
        }
    });
    out
}

fn mp(
    kind: MeshProblemKind,
    face: Option<u32>,
    vertex: Option<u32>,
    edge: Option<u8>,
    other: Option<u32>,
) -> MeshProblem {
    MeshProblem {
        kind,
        face,
        vertex,
        edge,
        other,
    }
}

#[inline]
fn find_in_fan(fan: &[u32], target: u32) -> usize {
    if fan.len() <= 16 {
        fan.iter()
            .position(|&g| g == target)
            .expect("g holds the vertex")
    } else {
        fan.binary_search(&target).expect("g holds the vertex")
    }
}

#[inline]
fn small_uf_find(parent: &mut [u8; 32], mut i: u8) -> u8 {
    while parent[i as usize] != i {
        let p = parent[i as usize];
        parent[i as usize] = parent[p as usize];
        i = p;
    }
    i
}

/// Computes `(umbrella_count, is_non_manifold)` for one vertex without heap
/// allocation for vertices of degree <= 32.
#[inline]
fn vertex_umbrella(
    vert: u32,
    used: bool,
    tris: &[[u32; 3]],
    edges: &EdgeMap,
    shells: &Shells,
    closed_shell: &[bool],
) -> (usize, bool) {
    let fan = edges.faces_of_vertex(vert);
    let n = fan.len();
    if n < 2 {
        return (used as usize, false);
    }
    if n <= 32 {
        let mut parent = [0u8; 32];
        for i in 0..n {
            parent[i] = i as u8;
        }
        for (fi, &f) in fan.iter().enumerate() {
            let t = tris[f as usize];
            let fids = edges.face_edges[f as usize];
            for e in 0..3 {
                if t[e] == vert || t[(e + 1) % 3] == vert {
                    let id = fids[e];
                    let fs = edges.faces_of_edge(id);
                    if fs.len() >= 2 && fs[0] == f {
                        shells.for_each_link(edges, id, |[a, b]| {
                            let ia = if a == f { fi } else { find_in_fan(fan, a) } as u8;
                            let ib = if b == f { fi } else { find_in_fan(fan, b) } as u8;
                            let ra = small_uf_find(&mut parent, ia);
                            let rb = small_uf_find(&mut parent, ib);
                            parent[ra.max(rb) as usize] = ra.min(rb);
                        });
                    }
                }
            }
        }
        let mut n_fans = 0usize;
        let mut has_open = false;
        for i in 0..n {
            if small_uf_find(&mut parent, i as u8) == i as u8 {
                n_fans += 1;
                if !closed_shell[shells.of[fan[i] as usize] as usize] {
                    has_open = true;
                }
            }
        }
        return (n_fans, n_fans >= 2 && has_open);
    }

    let mut uf = UnionFind::new(n);
    for (fi, &f) in fan.iter().enumerate() {
        let t = tris[f as usize];
        let fids = edges.face_edges[f as usize];
        for e in 0..3 {
            if t[e] == vert || t[(e + 1) % 3] == vert {
                let id = fids[e];
                let fs = edges.faces_of_edge(id);
                if fs.len() >= 2 && fs[0] == f {
                    shells.for_each_link(edges, id, |[a, b]| {
                        let ia = if a == f { fi } else { find_in_fan(fan, a) } as u32;
                        let ib = if b == f { fi } else { find_in_fan(fan, b) } as u32;
                        uf.union(ia, ib);
                    });
                }
            }
        }
    }
    let mut n_fans = 0usize;
    let mut has_open = false;
    for i in 0..n as u32 {
        if uf.find(i) == i {
            n_fans += 1;
            if !closed_shell[shells.of[fan[i as usize] as usize] as usize] {
                has_open = true;
            }
        }
    }
    (n_fans, n_fans >= 2 && has_open)
}

/// Degenerate, duplicate, edge, vertex, orientation and intersection problems,
/// and the contacts between closed shells. `tolerance` is the distance within
/// which a vertex duplicates an earlier one of its own shell.
///
/// Closed shells may touch each other, and a closed shell may touch itself, at
/// exactly coincident vertices and edges, by shared or by separate vertex
/// indices, when their interiors do not overlap there; such contacts are
/// counted in `touching_shell_vertices` and `touching_shell_edges` and are not
/// problems.
pub fn validate(mesh: &Mesh, tolerance: f64) -> Result<MeshReport> {
    Ok(validate_with_bvh(mesh, tolerance)?.0)
}

/// Like [`validate`], also returning the face [`Bvh`] built over non-degenerate
/// faces so callers such as spatial indices can reuse it without rebuilding.
pub fn validate_with_bvh(mesh: &Mesh, tolerance: f64) -> Result<(MeshReport, Bvh)> {
    use MeshProblemKind::*;
    let tolerance = tolerance::check("tolerance", tolerance)?;
    let (v, tris) = (mesh.vertices(), mesh.triangles());
    let degenerate = degenerate_mask(mesh);
    let mut problems: Vec<MeshProblem> = (0..tris.len())
        .filter(|&f| degenerate[f])
        .map(|f| mp(DegenerateFace, Some(f as u32), None, None, None))
        .collect();
    let valid = || (0..tris.len()).filter(|&f| !degenerate[f]);

    let mut seen: FxHashMap<[u32; 3], u32> =
        FxHashMap::with_capacity_and_hasher(tris.len(), FxBuildHasher);
    for f in valid() {
        let mut s = tris[f];
        s.sort_unstable();
        let first = *seen.entry(s).or_insert(f as u32);
        if first != f as u32 {
            problems.push(mp(DuplicateFace, Some(f as u32), None, None, Some(first)));
        }
    }
    let mut used = vec![false; v.len()];
    for &i in tris.as_flattened() {
        used[i as usize] = true;
    }
    for i in (0..v.len()).filter(|&i| !used[i]) {
        problems.push(mp(UnusedVertex, None, Some(i as u32), None, None));
    }

    let edges = EdgeMap::new(mesh, Some(&degenerate));
    let shells = Shells::new(mesh, &edges);
    for id in 0..edges.edges.len() as u32 {
        let fs = edges.faces_of_edge(id);
        let at = |kind, f: u32, other| {
            let e = edges.local_edge(f, id);
            mp(
                kind,
                Some(f),
                Some(tris[f as usize][e as usize]),
                Some(e),
                other,
            )
        };
        match *fs {
            [one] => problems.push(at(BoundaryEdge, one, None)),
            [a, b] if edges.is_forward(mesh, a, id) == edges.is_forward(mesh, b, id) => {
                problems.push(at(InconsistentWinding, b, Some(a)));
            }
            _ if fs.len() > 2 && shells.non_manifold.binary_search(&id).is_ok() => {
                problems.push(at(NonManifoldEdge, fs[0], None));
            }
            _ => {}
        }
    }
    let closed_shell = shells.closed_oriented(mesh, &edges);

    let umbrella_res: Vec<(usize, bool)> = if v.len() >= 4096 {
        (0..v.len() as u32)
            .into_par_iter()
            .map(|vert| {
                vertex_umbrella(
                    vert,
                    used[vert as usize],
                    tris,
                    &edges,
                    &shells,
                    &closed_shell,
                )
            })
            .collect()
    } else {
        (0..v.len() as u32)
            .map(|vert| {
                vertex_umbrella(
                    vert,
                    used[vert as usize],
                    tris,
                    &edges,
                    &shells,
                    &closed_shell,
                )
            })
            .collect()
    };
    let mut umbrellas = Vec::with_capacity(v.len());
    for (vert, (cnt, bad)) in umbrella_res.into_iter().enumerate() {
        umbrellas.push(cnt);
        if bad {
            problems.push(mp(NonManifoldVertex, None, Some(vert as u32), None, None));
        }
    }

    // Bit 0: vertex has at least one non-degenerate face.
    // Bit 1: vertex belongs to at least one open/inconsistent shell.
    // Therefore `vert_flags[i] == 1` iff all incident shells are closed (and non-empty).
    let mut vert_flags = vec![0u8; v.len()];
    if shells.count == 1 {
        let flag = 1u8 | (u8::from(!closed_shell[0]) << 1);
        for i in 0..v.len() {
            if !edges.faces_of_vertex(i as u32).is_empty() {
                vert_flags[i] = flag;
            }
        }
    } else if shells.count > 1 {
        for i in 0..v.len() {
            let fs = edges.faces_of_vertex(i as u32);
            if !fs.is_empty() {
                let open = fs
                    .iter()
                    .any(|&f| !closed_shell[shells.of[f as usize] as usize]);
                vert_flags[i] = 1u8 | (u8::from(open) << 1);
            }
        }
    }

    let mut seen_coords: FxHashMap<[u64; 3], u32> =
        FxHashMap::with_capacity_and_hasher(v.len(), FxBuildHasher);
    let mut canon = Vec::with_capacity(v.len());
    let mut has_dup_coords = false;
    for (i, &p) in v.iter().enumerate() {
        let first = *seen_coords.entry(key3(p)).or_insert(i as u32);
        if first != i as u32 {
            has_dup_coords = true;
        }
        canon.push(first);
    }

    if tolerance == 0.0 {
        if has_dup_coords {
            let mut first_not_closed = vec![u32::MAX; v.len()];
            for i in 0..v.len() {
                let c = canon[i];
                let closed_i = vert_flags[i] == 1;
                if c != i as u32 {
                    let dup_of = if closed_i {
                        first_not_closed[c as usize]
                    } else {
                        c
                    };
                    if dup_of != u32::MAX {
                        problems.push(mp(
                            DuplicateVertex,
                            None,
                            Some(i as u32),
                            None,
                            Some(dup_of),
                        ));
                    }
                }
                if !closed_i && first_not_closed[c as usize] == u32::MAX {
                    first_not_closed[c as usize] = i as u32;
                }
            }
        }
    } else {
        let apart = |i: u32, j: u32| {
            canon[i as usize] == canon[j as usize]
                && vert_flags[i as usize] == 1
                && vert_flags[j as usize] == 1
        };
        for (i, &w) in earliest_within_by(v, tolerance, |i, j| !apart(i, j))
            .iter()
            .enumerate()
        {
            if w != i as u32 {
                problems.push(mp(DuplicateVertex, None, Some(i as u32), None, Some(w)));
            }
        }
    }

    let contact_points: Vec<u32> = if !has_dup_coords {
        (0..v.len() as u32)
            .filter(|&i| umbrellas[i as usize] > 1 && vert_flags[i as usize] == 1)
            .collect()
    } else {
        let mut acc = vec![(0usize, 0u8); v.len()];
        for i in 0..v.len() {
            let c = canon[i] as usize;
            acc[c].0 += umbrellas[i];
            acc[c].1 |= vert_flags[i];
        }
        (0..v.len() as u32)
            .filter(|&c| acc[c as usize].0 > 1 && acc[c as usize].1 == 1)
            .collect()
    };

    let mut touching_shell_edges = 0usize;
    let touching_shell_vertices = if contact_points.is_empty() && shells.contacts.is_empty() {
        0
    } else {
        let mut is_contact_pt = vec![false; v.len()];
        for &c in &contact_points {
            is_contact_pt[c as usize] = true;
        }
        let mut at_edge: FxHashMap<[u32; 2], Vec<u32>> = FxHashMap::with_hasher(FxBuildHasher);
        for f in valid() {
            let t = tris[f];
            let fids = edges.face_edges[f];
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                let id = fids[e];
                if is_contact_pt[canon[a as usize] as usize]
                    || is_contact_pt[canon[b as usize] as usize]
                    || (!shells.contacts.is_empty() && shells.contacts.binary_search(&id).is_ok())
                {
                    let (ca, cb) = (canon[a as usize], canon[b as usize]);
                    at_edge
                        .entry([ca.min(cb), ca.max(cb)])
                        .or_default()
                        .push(f as u32);
                }
            }
        }
        let mut contact_edges: Vec<([u32; 2], Vec<u32>)> = at_edge
            .into_iter()
            .filter(|(_, fs)| {
                fs.len() > 2
                    && fs
                        .iter()
                        .all(|&f| closed_shell[shells.of[f as usize] as usize])
            })
            .collect();
        contact_edges.sort_unstable();
        let mut edge_ends = contact_points;
        for ([a, b], fs) in &contact_edges {
            match radial_pairs_at(mesh, fs, v[*a as usize], v[*b as usize]) {
                Radial::Paired(_) => {
                    touching_shell_edges += 1;
                    edge_ends.extend([*a, *b]);
                }
                Radial::Coincident => {}
                Radial::Unbalanced => {
                    problems.push(mp(
                        SelfIntersection,
                        Some(fs[0].max(fs[1])),
                        None,
                        None,
                        Some(fs[0].min(fs[1])),
                    ));
                }
            }
        }
        sort_dedup(&mut edge_ends);
        edge_ends.len()
    };

    let mut members: Vec<Vec<u32>> = vec![vec![]; shells.count];
    for f in valid() {
        members[shells.of[f] as usize].push(f as u32);
    }
    let closed_ids: Vec<usize> = (0..shells.count).filter(|&s| closed_shell[s]).collect();
    let closed_faces: Vec<Vec<[u32; 3]>> = closed_ids
        .iter()
        .map(|&s| members[s].iter().map(|&f| tris[f as usize]).collect())
        .collect();
    let depths = shell_depths(v, &closed_faces);
    for ((&s, faces), depth) in closed_ids.iter().zip(&closed_faces).zip(depths) {
        if (depth % 2 == 0) != (shell_volume_sign(v, faces) == Sign::Positive) {
            problems.push(mp(InwardShell, Some(members[s][0]), None, None, None));
        }
    }

    let boxes: Vec<Aabb> = if tris.len() >= 4096 {
        (0..tris.len())
            .into_par_iter()
            .map(|f| {
                if degenerate[f] {
                    Aabb::empty()
                } else {
                    let [a, b, c] = tris[f];
                    Aabb::from_triangle(v[a as usize], v[b as usize], v[c as usize])
                }
            })
            .collect()
    } else {
        (0..tris.len())
            .map(|f| {
                if degenerate[f] {
                    Aabb::empty()
                } else {
                    let [a, b, c] = tris[f];
                    Aabb::from_triangle(v[a as usize], v[b as usize], v[c as usize])
                }
            })
            .collect()
    };
    let bvh = Bvh::from_owned(boxes);
    let found = bvh.par_self_pairs(|f, g| {
        pair_problem(mesh, f, g, has_dup_coords).map(|k| mp(k, Some(g), None, None, Some(f)))
    });
    problems.extend(found);

    problems.sort_by_key(|p| (p.kind, p.face, p.vertex, p.other, p.edge));
    problems.dedup();
    let count = |kind| problems.iter().filter(|p| p.kind == kind).count();
    let summary = MeshSummary {
        degenerate_faces: count(DegenerateFace),
        duplicate_faces: count(DuplicateFace),
        duplicate_vertices: count(DuplicateVertex),
        boundary_edges: count(BoundaryEdge),
        non_manifold_edges: count(NonManifoldEdge),
        non_manifold_vertices: count(NonManifoldVertex),
        inconsistent_edges: count(InconsistentWinding),
        shells: shells.count,
        inward_shells: count(InwardShell),
        self_intersections: count(SelfIntersection),
        coplanar_overlaps: count(CoplanarOverlap),
        unused_vertices: count(UnusedVertex),
        touching_shell_edges,
        touching_shell_vertices,
        is_closed: degenerate.contains(&false)
            && count(BoundaryEdge) == 0
            && count(NonManifoldEdge) == 0,
    };
    Ok((MeshReport { summary, problems }, bvh))
}

/// The problem a pair of non-degenerate faces `f < g` forms, if any. Corners
/// are shared when they have the same index or exactly equal coordinates.
fn pair_problem(mesh: &Mesh, f: u32, g: u32, has_dup_coords: bool) -> Option<MeshProblemKind> {
    let (a, b) = (mesh.corners(f), mesh.corners(g));
    let (ta, tb) = (mesh.triangles()[f as usize], mesh.triangles()[g as usize]);
    let mut shared = [(0usize, 0usize); 3];
    let mut n_shared = 0usize;
    let mut b_shared = [false; 3];
    for i in 0..3 {
        for j in 0..3 {
            if ta[i] == tb[j] || (has_dup_coords && key3(a[i]) == key3(b[j])) {
                if n_shared < 3 {
                    shared[n_shared] = (i, j);
                }
                n_shared += 1;
                b_shared[j] = true;
            }
        }
    }

    match n_shared {
        0 => {
            let sb = [
                side_of_plane(b[0], a[0], a[1], a[2]),
                side_of_plane(b[1], a[0], a[1], a[2]),
                side_of_plane(b[2], a[0], a[1], a[2]),
            ];
            if sb[0] != Sign::Zero && sb[1] == sb[0] && sb[2] == sb[0] {
                return None;
            }
            match tri_tri_with_signs(a, b, sb) {
                TriTri::Disjoint => None,
                TriTri::CoplanarOverlap => Some(MeshProblemKind::CoplanarOverlap),
                TriTri::Touch | TriTri::Cross => Some(MeshProblemKind::SelfIntersection),
            }
        }
        1 => {
            let (i, j) = shared[0];
            let j1 = (j + 1) % 3;
            let j2 = (j + 2) % 3;
            let s1 = side_of_plane(b[j1], a[0], a[1], a[2]);
            let s2 = side_of_plane(b[j2], a[0], a[1], a[2]);
            if s1 != Sign::Zero && s1 == s2 {
                // `b` only meets `plane(a)` at the shared vertex `a[i]`, so neither
                // opposite edge can meet the other triangle.
                return None;
            }
            if s1 == Sign::Zero && s2 == Sign::Zero {
                let sb = [Sign::Zero; 3];
                if tri_tri_with_signs(a, b, sb) == TriTri::CoplanarOverlap {
                    return Some(MeshProblemKind::CoplanarOverlap);
                }
            }
            let (p, q) = (a[(i + 1) % 3], a[(i + 2) % 3]);
            let (r, s) = (b[j1], b[j2]);
            (seg_tri(p, q, b).0 != SegTri::Miss || seg_tri(r, s, a).0 != SegTri::Miss)
                .then_some(MeshProblemKind::SelfIntersection)
        }
        2 => {
            let j_other = if !b_shared[0] {
                0
            } else if !b_shared[1] {
                1
            } else {
                2
            };
            if side_of_plane(b[j_other], a[0], a[1], a[2]) != Sign::Zero {
                return None;
            }
            (tri_tri_with_signs(a, b, [Sign::Zero; 3]) == TriTri::CoplanarOverlap)
                .then_some(MeshProblemKind::CoplanarOverlap)
        }
        _ => {
            let same_corners = ta.iter().all(|i| tb.contains(i));
            (!same_corners).then_some(MeshProblemKind::CoplanarOverlap)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{self, broken};
    use proptest::prelude::*;

    fn summary(m: &Mesh) -> MeshSummary {
        validate(m, 0.0).unwrap().summary
    }

    #[test]
    fn defects_list_only_nonzero_defect_counts() {
        assert_eq!(summary(&fixtures::cube()).defects(), "no defects");
        let open = MeshSummary {
            is_closed: false,
            shells: 1,
            unused_vertices: 2,
            ..MeshSummary::default()
        };
        assert_eq!(open.defects(), "not closed");
        let bad = MeshSummary {
            boundary_edges: 18,
            self_intersections: 29,
            touching_shell_edges: 1,
            ..open
        };
        assert_eq!(bad.defects(), "boundary_edges=18, self_intersections=29");
    }

    #[test]
    fn clean_solids_are_solid() {
        for m in [
            fixtures::cube(),
            fixtures::tetrahedron(),
            fixtures::sphere(2),
            fixtures::torus(12, 8),
        ] {
            let r = validate(&m, 0.0).unwrap();
            assert!(r.problems.is_empty(), "{:?}", r.problems);
            assert!(r.summary.is_solid());
            assert_eq!(r.summary.shells, 1);
        }
        let nested = fixtures::nested_shells();
        let s = summary(&nested);
        assert!(s.is_solid(), "{s:?}");
        assert_eq!(s.shells, 2);
    }

    #[test]
    fn removing_one_face_opens_three_edges() {
        for m in [fixtures::cube(), fixtures::sphere(1)] {
            let keep: Vec<bool> = (0..m.n_faces()).map(|f| f != 0).collect();
            let s = summary(&m.filter_faces(&keep).unwrap());
            assert_eq!(s.boundary_edges, 3);
            assert!(!s.is_closed && !s.is_solid());
        }
    }

    #[test]
    fn broken_meshes_report_their_problem() {
        use MeshProblemKind::*;
        let cases = [
            (broken::degenerate_face(), DegenerateFace),
            (broken::duplicate_face(), DuplicateFace),
            (broken::duplicate_vertex(), DuplicateVertex),
            (fixtures::open_cube(), BoundaryEdge),
            (broken::non_manifold_fin(), NonManifoldEdge),
            (broken::bowtie(), NonManifoldVertex),
            (broken::flipped_face(), InconsistentWinding),
            (broken::inward_cube(), InwardShell),
            (broken::overlapping_cubes(), SelfIntersection),
            (broken::folded_face(), CoplanarOverlap),
            (broken::unused_vertex(), UnusedVertex),
        ];
        for (m, kind) in cases {
            let r = validate(&m, 0.0).unwrap();
            assert!(
                r.problems.iter().any(|p| p.kind == kind),
                "{kind:?} not in {:?}",
                r.problems
            );
            assert!(!r.summary.is_solid() || kind == UnusedVertex, "{kind:?}");
        }
        assert!(summary(&broken::unused_vertex()).is_solid());
    }

    #[test]
    fn counts_of_the_broken_cases() {
        let s = summary(&broken::flipped_face());
        assert_eq!(s.inconsistent_edges, 3);
        let s = summary(&broken::bowtie());
        assert_eq!((s.non_manifold_vertices, s.shells), (1, 2), "{s:?}");
        let s = summary(&broken::overlapping_cubes());
        assert!(s.self_intersections > 0 && s.is_closed);
        let s = summary(&broken::touching_cubes());
        assert!(
            s.self_intersections > 0 && s.coplanar_overlaps > 0 && !s.is_solid(),
            "{s:?}"
        );
        for (name, a, b) in fixtures::coplanar_pairs() {
            let s = summary(&Mesh::concat(&[&a, &b]).unwrap());
            assert!(
                s.self_intersections + s.coplanar_overlaps > 0,
                "{name}: {s:?}"
            );
        }
        let s = summary(&broken::non_manifold_fin());
        assert_eq!(s.non_manifold_edges, 1);
    }

    #[test]
    fn closed_shells_touching_at_edges_and_vertices_are_solid() {
        for (name, m, edges, points) in [
            ("tetrahedra by index", fixtures::touching_tetrahedra(), 0, 1),
            ("cubes at a vertex", fixtures::vertex_touching_cubes(), 0, 1),
            (
                "cubes at an edge",
                fixtures::edge_touching_cubes(false),
                1,
                2,
            ),
            (
                "welded cubes at an edge",
                fixtures::edge_touching_cubes(true),
                1,
                2,
            ),
        ] {
            let r = validate(&m, 0.0).unwrap();
            let s = &r.summary;
            assert!(s.is_solid(), "{name}: {:?}", r.problems);
            assert!(r.problems.is_empty(), "{name}: {:?}", r.problems);
            assert_eq!(s.shells, 2, "{name}");
            assert_eq!(
                (s.touching_shell_edges, s.touching_shell_vertices),
                (edges, points),
                "{name}"
            );
        }
        let s = summary(&fixtures::cube());
        assert_eq!((s.touching_shell_edges, s.touching_shell_vertices), (0, 0));
    }

    /// `m` with a separate copy of each vertex per umbrella of faces around it.
    fn split_umbrellas(m: &Mesh) -> Mesh {
        let edges = EdgeMap::new(m, None);
        let shells = Shells::new(m, &edges);
        let tris = m.triangles();
        let mut uf = UnionFind::new(3 * tris.len());
        let corner =
            |f: u32, i: u32| 3 * f + tris[f as usize].iter().position(|&x| x == i).unwrap() as u32;
        for id in 0..edges.edges.len() as u32 {
            for [f, g] in shells.links(&edges, id) {
                for i in edges.edges[id as usize] {
                    uf.union(corner(f, i), corner(g, i));
                }
            }
        }
        let mut v = vec![];
        let mut ids: HashMap<u32, u32> = HashMap::new();
        let t = (0..tris.len() as u32)
            .map(|f| {
                tris[f as usize].map(|i| {
                    let r = uf.find(corner(f, i));
                    *ids.entry(r).or_insert_with(|| {
                        v.push(m.vertices()[i as usize]);
                        v.len() as u32 - 1
                    })
                })
            })
            .collect();
        Mesh::new(v, t).unwrap()
    }

    #[test]
    fn a_closed_shell_touching_itself_is_solid() {
        for (name, cells, edges, points) in [
            ("edge", &fixtures::EDGE_LOOP[..], 1, 2),
            ("vertex", &fixtures::VERTEX_CHAIN[..], 0, 1),
        ] {
            let shared = fixtures::voxels(cells);
            let apart = split_umbrellas(&shared);
            assert!(apart.n_vertices() > shared.n_vertices(), "{name}");
            for m in [shared, apart] {
                let r = validate(&m, 0.0).unwrap();
                let s = &r.summary;
                assert!(
                    s.is_solid() && r.problems.is_empty(),
                    "{name}: {:?}",
                    r.problems
                );
                assert_eq!(s.shells, 1, "{name}");
                assert_eq!(
                    (s.touching_shell_edges, s.touching_shell_vertices),
                    (edges, points),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn a_shell_touching_itself_along_an_edge_with_single_umbrella_ends_is_solid() {
        let mut cells = fixtures::EDGE_LOOP.to_vec();
        cells.extend([[0, 0, -1], [1, 0, -1], [1, 1, -1]]);
        let r = validate(&fixtures::voxels(&cells), 0.0).unwrap();
        let s = &r.summary;
        assert!(s.is_solid() && r.problems.is_empty(), "{:?}", r.problems);
        assert_eq!(
            (s.shells, s.touching_shell_edges, s.touching_shell_vertices),
            (1, 1, 2)
        );
    }

    #[test]
    fn a_shell_touching_itself_with_overlapping_interiors_stays_a_defect() {
        let mut cells = fixtures::EDGE_LOOP.to_vec();
        cells.push([1, 0, 0]);
        let whole = fixtures::voxels(&cells);
        assert!(summary(&whole).is_solid());
        let loop_ = fixtures::voxels(&fixtures::EDGE_LOOP);
        let both = Mesh::concat(&[&loop_, &fixtures::voxels(&[[1, 0, 0]])]).unwrap();
        assert!(!summary(&both).is_solid());
    }

    #[test]
    fn a_cavity_touching_at_every_vertex_nests_by_an_edge_point() {
        let m = fixtures::vertex_touching_cavity();
        let r = validate(&m, 0.0).unwrap();
        assert!(r.summary.is_solid(), "{:?}", r.problems);
        assert_eq!(
            (r.summary.shells, r.summary.touching_shell_vertices),
            (2, 4)
        );
        let outward: Vec<[u32; 3]> = m
            .triangles()
            .iter()
            .enumerate()
            .map(|(f, &[a, b, c])| if f < 12 { [a, b, c] } else { [a, c, b] })
            .collect();
        let s = summary(&Mesh::new(m.vertices().to_vec(), outward).unwrap());
        assert_eq!(s.inward_shells, 1, "{s:?}");
    }

    #[test]
    fn cavities_touching_along_an_edge_are_solid() {
        for (m, shells) in [
            (fixtures::edge_touching_cavity(), 2),
            (fixtures::edge_touching_cavities(), 3),
        ] {
            let r = validate(&m, 0.0).unwrap();
            assert!(
                r.summary.is_solid() && r.problems.is_empty(),
                "{:?}",
                r.problems
            );
            assert_eq!(
                (
                    r.summary.shells,
                    r.summary.touching_shell_edges,
                    r.summary.touching_shell_vertices
                ),
                (shells, 1, 2)
            );
        }
        let outward = Mesh::concat(&[
            &fixtures::box_mesh([0.0; 3], [4.0; 3]),
            &fixtures::box_mesh([1.0; 3], [2.0; 3]),
            &fixtures::flipped(&fixtures::box_mesh([2.0, 2.0, 1.0], [3.0, 3.0, 2.0])),
        ])
        .unwrap();
        assert!(!summary(&outward).is_solid());
    }

    #[test]
    fn contacts_with_overlapping_interiors_stay_defects() {
        let r = validate(&broken::edge_overlapping_shells(), 0.0).unwrap();
        assert!(!r.summary.is_solid(), "{:?}", r.summary);
        assert!(r.summary.self_intersections > 0, "{:?}", r.summary);
        assert_eq!(r.summary.touching_shell_edges, 0);
        let s = summary(&broken::touching_cubes());
        assert!(s.coplanar_overlaps > 0 && !s.is_solid(), "{s:?}");
        let shared = Mesh::concat(&[
            &fixtures::cube(),
            &fixtures::translated(&fixtures::cube(), [1.0, 0.0, 0.0]),
        ])
        .unwrap();
        let s = summary(&shared);
        assert!(s.coplanar_overlaps > 0 && !s.is_solid(), "{s:?}");
    }

    #[test]
    fn duplicates_inside_one_shell_stay_defects() {
        let m = fixtures::edge_touching_cubes(false);
        let mut v = m.vertices().to_vec();
        v.push(v[0]);
        let mut t = m.triangles().to_vec();
        let k = t.iter().position(|t| t.contains(&0)).unwrap();
        t[k] = t[k].map(|i| if i == 0 { v.len() as u32 - 1 } else { i });
        let s = summary(&Mesh::new(v, t).unwrap());
        assert!(s.duplicate_vertices > 0 && !s.is_solid(), "{s:?}");
    }

    #[test]
    fn radial_pairs_follow_the_wedges() {
        use crate::topology::{Radial, radial_pairs_at};
        let m = fixtures::edge_touching_cubes(false);
        let (p, q) = ([1.0, 1.0, 0.0], [1.0, 1.0, 1.0]);
        let on: Vec<u32> = (0..m.n_faces() as u32)
            .filter(|&f| {
                let c = m.corners(f);
                c.contains(&p) && c.contains(&q)
            })
            .collect();
        assert_eq!(on.len(), 4);
        let Radial::Paired(pairs) = radial_pairs_at(&m, &on, p, q) else {
            panic!("not paired")
        };
        for [a, b] in pairs {
            assert_eq!(on[a] < 12, on[b] < 12, "{pairs:?}", pairs = (on[a], on[b]));
        }
        let flipped = fixtures::flipped(&m);
        let Radial::Paired(again) = radial_pairs_at(&flipped, &on, p, q) else {
            panic!("not paired")
        };
        assert!(
            again.iter().all(|&[a, b]| (on[a] < 12) != (on[b] < 12)),
            "{again:?}"
        );
        let one: Vec<u32> = on
            .iter()
            .copied()
            .filter(|&f| f < 12)
            .chain([on[3]])
            .collect();
        assert_eq!(radial_pairs_at(&m, &one, p, q), Radial::Unbalanced);
    }

    #[test]
    fn faces_that_bound_no_wedge_leave_an_edge_unpaired() {
        use crate::topology::{EdgeMap, Radial, Shells, radial_pairs_at};
        let (p, q) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        let v = vec![p, q, [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [2.0, 0.0, 0.0], q];
        let flat = vec![[0, 1, 2], [1, 0, 3], [0, 1, 4], [1, 0, 2]];
        let m = Mesh::new(v.clone(), flat).unwrap();
        assert_eq!(radial_pairs_at(&m, &[0, 1, 2, 3], p, q), Radial::Unbalanced);
        let shells = Shells::new(&m, &EdgeMap::new(&m, None));
        assert_eq!(shells.non_manifold.len(), 1);
        let off = Mesh::new(v.clone(), vec![[0, 1, 2], [1, 0, 3], [2, 3, 4]]).unwrap();
        assert_eq!(radial_pairs_at(&off, &[0, 1, 2], p, q), Radial::Unbalanced);
        let collapsed = vec![[1, 5, 2], [5, 1, 3], [1, 5, 4], [5, 1, 2]];
        let m = Mesh::new(v, collapsed).unwrap();
        assert_eq!(radial_pairs_at(&m, &[0, 1, 2, 3], q, q), Radial::Unbalanced);
        let shells = Shells::new(&m, &EdgeMap::new(&m, None));
        assert_eq!(shells.non_manifold.len(), 1);
    }

    #[test]
    fn soup_reports_duplicates_not_crossings() {
        let soup = fixtures::soup(&fixtures::cube());
        let s = summary(&soup);
        assert_eq!(s.self_intersections, 0);
        assert_eq!(s.coplanar_overlaps, 0);
        assert_eq!(s.boundary_edges, 36);
        assert_eq!(s.duplicate_vertices, 36 - 8);
    }

    #[test]
    fn tolerance_merges_near_vertices() {
        let v = [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.09, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ];
        assert_eq!(earliest_within(&v, 0.1), vec![0, 0, 0, 3]);
        assert_eq!(earliest_within(&v, 0.0), vec![0, 1, 2, 3]);
        assert_eq!(
            earliest_within(&[[0.0; 3], [-0.0, 0.0, 0.0]], 0.0),
            vec![0, 0]
        );
        assert!(validate(&fixtures::cube(), -1.0).is_err());
    }

    #[test]
    fn pairs_and_names_are_stable() {
        let p = MeshSummary::default().to_pairs();
        assert_eq!(p.len(), 15);
        assert_eq!(p.last().unwrap().0, "is_closed");
        assert_eq!(MeshProblemKind::CoplanarOverlap.name(), "coplanar_overlap");
    }

    fn pair_problem_always_tri_tri(mesh: &Mesh, f: u32, g: u32) -> Option<MeshProblemKind> {
        let (a, b) = (mesh.corners(f), mesh.corners(g));
        let (ta, tb) = (mesh.triangles()[f as usize], mesh.triangles()[g as usize]);
        let same = |i: usize, j: usize| ta[i] == tb[j] || key3(a[i]) == key3(b[j]);
        let shared: Vec<(usize, usize)> = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .filter(|&(i, j)| same(i, j))
            .collect();
        let k = crate::intersect::tri_tri(a, b);
        if k == TriTri::CoplanarOverlap {
            return (!ta.iter().all(|i| tb.contains(i)))
                .then_some(MeshProblemKind::CoplanarOverlap);
        }
        let hit = match shared[..] {
            [] => k != TriTri::Disjoint,
            [(i, j)] => {
                let opposite = |t: [[f64; 3]; 3], c: usize| (t[(c + 1) % 3], t[(c + 2) % 3]);
                let (p, q) = opposite(a, i);
                let (r, s) = opposite(b, j);
                seg_tri(p, q, b).0 != SegTri::Miss || seg_tri(r, s, a).0 != SegTri::Miss
            }
            _ => false,
        };
        hit.then_some(MeshProblemKind::SelfIntersection)
    }

    #[test]
    fn pair_problem_skips_tri_tri_only_where_it_cannot_change_the_answer() {
        let mut rng = fixtures::Rng::new(7);
        let mut kinds = HashMap::new();
        for _ in 0..20_000 {
            let v: Vec<[f64; 3]> = (0..6)
                .map(|_| [0, 1, 2].map(|_| rng.below(3) as f64))
                .collect();
            let tb = [0, 1, 2].map(|_| rng.below(6) as u32);
            let tris = vec![[0, 1, 2], tb];
            let Ok(m) = Mesh::new(v, tris) else { continue };
            if degenerate_mask(&m).contains(&true) {
                continue;
            }
            let got = pair_problem(&m, 0, 1, true);
            assert_eq!(got, pair_problem_always_tri_tri(&m, 0, 1), "{:?}", m);
            *kinds.entry(got).or_insert(0) += 1;
        }
        assert!(
            kinds.len() == 3 && kinds.values().all(|&n| n > 100),
            "{kinds:?}"
        );
    }

    #[test]
    fn same_result_on_one_and_four_threads() {
        let m = broken::overlapping_cubes();
        let run = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| validate(&m, 0.0).unwrap())
        };
        assert_eq!(run(1), run(4));
    }

    fn permuted(m: &Mesh, seed: u64) -> Mesh {
        let mut rng = fixtures::Rng::new(seed);
        let mut fo: Vec<usize> = (0..m.n_faces()).collect();
        rng.shuffle(&mut fo);
        let mut vo: Vec<usize> = (0..m.n_vertices()).collect();
        rng.shuffle(&mut vo);
        let mut inv = vec![0u32; vo.len()];
        for (new, &old) in vo.iter().enumerate() {
            inv[old] = new as u32;
        }
        let verts = vo.iter().map(|&i| m.vertices()[i]).collect();
        let tris = fo
            .iter()
            .map(|&f| m.triangles()[f].map(|i| inv[i as usize]))
            .collect();
        Mesh::new(verts, tris).unwrap()
    }

    proptest! {
        #[test]
        fn counts_survive_relabelling_and_integer_shifts(seed in 0u64..1000, which in 0usize..6, shift in proptest::array::uniform3(-1000i32..1000)) {
            let m = [
                fixtures::cube(),
                broken::flipped_face(),
                broken::overlapping_cubes(),
                broken::non_manifold_fin(),
                fixtures::nested_shells(),
                fixtures::pit_surface(6, 7),
            ][which].clone();
            let base = summary(&m);
            prop_assert_eq!(&summary(&permuted(&m, seed)), &base);
            let moved: Vec<[f64; 3]> = m.vertices().iter().map(|p| [0, 1, 2].map(|k| p[k] + shift[k] as f64)).collect();
            prop_assert_eq!(&summary(&m.clone().with_vertices(moved).unwrap()), &base);
        }
    }
}
