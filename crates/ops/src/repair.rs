use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

use rayon::prelude::*;
use wireframes_core::exact::shell_volume_sign;
use wireframes_core::predicates::{Sign, collinear3, coords_in_robust_range};
use wireframes_core::topology::{Shells, UnionFind, shell_depths};
use wireframes_core::validate::{degenerate_mask, earliest_within, for_each_pair_within};
use wireframes_core::{
    EdgeMap, Mesh, MeshProblemKind, MeshSummary, Result, tolerance, validate, vec3,
};

#[derive(Clone, Default)]
struct FxBuildHasher;

struct FxHasher(u64);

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
}

type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
type FxHashSet<K> = HashSet<K, FxBuildHasher>;

const NONDEGEN_FACTOR: f64 = 1e-24;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HoleFill {
    Fan,
    MinArea,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RepairOptions {
    /// None: no weld; `Some(0.0)`: exactly equal coordinates.
    pub weld: Option<f64>,
    pub remove_degenerate: bool,
    pub remove_duplicate_faces: bool,
    pub remove_unused_vertices: bool,
    /// Consistent winding, outward by nesting parity.
    pub orient: bool,
    pub fill_holes: Option<HoleFill>,
    /// Weld also merges the coincident vertices where closed shells touch,
    /// which makes their contact share vertex indices. By default each closed
    /// shell keeps its own vertices there.
    pub weld_touching_shells: bool,
}

impl Default for RepairOptions {
    fn default() -> RepairOptions {
        RepairOptions {
            weld: Some(0.0),
            remove_degenerate: true,
            remove_duplicate_faces: true,
            remove_unused_vertices: true,
            orient: true,
            fill_holes: None,
            weld_touching_shells: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum RepairAction {
    VertexMerged {
        vertex: u32,
        into: u32,
    },
    VertexRemoved {
        vertex: u32,
    },
    /// Input `vertex` was shared by closed shells that touch there; output
    /// vertex `copy` is the copy it gets for one more of them.
    VertexSplit {
        vertex: u32,
        copy: u32,
    },
    /// `reason` is `DegenerateFace` or `DuplicateFace`; `face` indexes the input.
    FaceRemoved {
        face: u32,
        reason: MeshProblemKind,
    },
    /// `face` indexes the input.
    FaceFlipped {
        face: u32,
    },
    /// `face` indexes the output.
    FaceAdded {
        face: u32,
        hole: u32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct RepairReport {
    /// In step order: weld (merges, then splits), degenerate, duplicate,
    /// unused, orient, fill.
    pub actions: Vec<RepairAction>,
    /// Output vertex of each input vertex; a split vertex maps to its first copy.
    pub vertex_map: Vec<Option<u32>>,
    pub face_map: Vec<Option<u32>>,
    pub before: MeshSummary,
    pub after: MeshSummary,
    /// Loops not filled: pinched at a vertex used by two boundary edges, or
    /// whose fill would add a degenerate face, a duplicate face, or a diagonal
    /// on an edge the mesh already has.
    pub holes_left: usize,
}

/// Smallest index of each vertex's cluster, the transitive closure of pairs
/// within `tol`.
fn clusters(v: &[[f64; 3]], tol: f64) -> Vec<u32> {
    if tol == 0.0 {
        return earliest_within(v, 0.0);
    }
    let mut uf = UnionFind::new(v.len());
    for_each_pair_within(v, tol, |i, j| uf.union(i, j));
    (0..v.len() as u32).map(|i| uf.find(i)).collect()
}

struct Component {
    faces: Vec<u32>,
    parity: Vec<bool>,
    orientable: bool,
    closed: bool,
}

/// Edge-connected components through edges with two faces and radially paired
/// contact edges, each face's winding parity relative to the component's first
/// face.
fn components(mesh: &Mesh, skip: &[bool], edges: &EdgeMap, shells: &Shells) -> Vec<Component> {
    let tris = mesh.triangles();
    let mut parity: Vec<Option<bool>> = vec![None; tris.len()];
    let mut out = vec![];
    for start in (0..tris.len() as u32).filter(|&f| !skip[f as usize]) {
        if parity[start as usize].is_some() {
            continue;
        }
        parity[start as usize] = Some(false);
        let mut c = Component {
            faces: vec![],
            parity: vec![],
            orientable: true,
            closed: true,
        };
        let mut stack = vec![start];
        while let Some(f) = stack.pop() {
            c.faces.push(f);
            let pf = parity[f as usize].expect("set before push");
            for &e in &edges.face_edges[f as usize] {
                let g = match *edges.faces_of_edge(e) {
                    [a, b] => {
                        if a == f {
                            b
                        } else {
                            a
                        }
                    }
                    _ if shells.contacts.binary_search(&e).is_ok() => {
                        let pair = shells
                            .links(edges, e)
                            .into_iter()
                            .find(|&[a, b]| a == f || b == f)
                            .expect("face on contact edge is paired");
                        if pair[0] == f { pair[1] } else { pair[0] }
                    }
                    _ => {
                        c.closed = false;
                        continue;
                    }
                };
                let want = pf ^ (edges.is_forward(mesh, f, e) == edges.is_forward(mesh, g, e));
                match parity[g as usize] {
                    None => {
                        parity[g as usize] = Some(want);
                        stack.push(g);
                    }
                    Some(p) if p != want => c.orientable = false,
                    Some(_) => {}
                }
            }
        }
        c.faces.sort_unstable();
        c.parity = c
            .faces
            .iter()
            .map(|&f| parity[f as usize].expect("visited"))
            .collect();
        out.push(c);
    }
    out
}

/// Per face, whether `orient` flips it.
fn orient_with(mesh: &Mesh, skip: &[bool], edges: &EdgeMap) -> Vec<bool> {
    let tris = mesh.triangles();
    let v = mesh.vertices();
    let shells = Shells::new(mesh, edges);
    let comps = components(mesh, skip, edges, &shells);
    let closed: Vec<usize> = (0..comps.len())
        .filter(|&c| comps[c].orientable && comps[c].closed)
        .collect();
    let face_lists: Vec<Vec<[u32; 3]>> = closed
        .iter()
        .map(|&c| comps[c].faces.iter().map(|&f| tris[f as usize]).collect())
        .collect();
    let depths = shell_depths(v, &face_lists);
    let flip_closed: Vec<bool> = (0..closed.len())
        .into_par_iter()
        .map(|s| {
            let c = &comps[closed[s]];
            let wound: Vec<[u32; 3]> = c
                .faces
                .iter()
                .zip(&c.parity)
                .map(|(&g, &flip)| {
                    let t = tris[g as usize];
                    if flip { [t[0], t[2], t[1]] } else { t }
                })
                .collect();
            let vol = shell_volume_sign(v, &wound);
            vol != Sign::Zero && depths[s].is_multiple_of(2) != (vol == Sign::Positive)
        })
        .collect();
    let mut flip = vec![false; tris.len()];
    for (k, c) in comps.iter().enumerate() {
        if !c.orientable {
            continue;
        }
        let all = match closed.binary_search(&k) {
            Ok(s) => flip_closed[s],
            Err(_) => 2 * c.parity.iter().filter(|&&p| p).count() > c.parity.len(),
        };
        for (&f, &p) in c.faces.iter().zip(&c.parity) {
            flip[f as usize] = p != all;
        }
    }
    flip
}

/// Per face, whether `orient` flips it.
fn orient(mesh: &Mesh) -> Vec<bool> {
    let skip = degenerate_mask(mesh);
    let edges = EdgeMap::new(mesh, Some(&skip));
    orient_with(mesh, &skip, &edges)
}

/// Triangles closing polygon `p` (already in the winding the new faces take).
fn fill(v: &[[f64; 3]], p: &[u32], how: HoleFill) -> Vec<[u32; 3]> {
    let n = p.len();
    if how == HoleFill::Fan || n > 256 {
        return (1..n - 1).map(|i| [p[0], p[i], p[i + 1]]).collect();
    }
    let mut o = v[p[0] as usize];
    for &idx in &p[1..] {
        let pt = v[idx as usize];
        o[0] = o[0].min(pt[0]);
        o[1] = o[1].min(pt[1]);
        o[2] = o[2].min(pt[2]);
    }
    let local: Vec<[f64; 3]> = p.iter().map(|&i| vec3::sub(v[i as usize], o)).collect();
    let robust_all = coords_in_robust_range(&local);
    let mut w = vec![(0usize, 0.0f64); n * n];
    let mut choice = vec![0usize; n * n];
    for len in 2..n {
        for i in 0..n - len {
            let j = i + len;
            let li = local[i];
            let lj = local[j];
            let e2 = vec3::sub(lj, li);
            let n2_e2 = vec3::norm2(e2);
            let row_i = i * n;
            let mut best: Option<((usize, f64), usize)> = None;
            for m in i + 1..j {
                let lm = local[m];
                let e1 = vec3::sub(lm, li);
                let cr = vec3::cross(e1, e2);
                let len2 = vec3::dot(cr, cr);
                let degenerate = if robust_all && len2 > NONDEGEN_FACTOR * vec3::norm2(e1) * n2_e2 {
                    0usize
                } else {
                    collinear3(li, lm, lj) as usize
                };
                let (a, b) = (w[row_i + m], w[m * n + j]);
                let total = (a.0 + b.0 + degenerate, a.1 + b.1 + len2.sqrt());
                if best.is_none_or(|(b, _)| total < b) {
                    best = Some((total, m));
                }
            }
            let (total, m) = best.expect("len >= 2");
            w[row_i + j] = total;
            choice[row_i + j] = m;
        }
    }
    let mut out = Vec::with_capacity(n - 2);
    let mut stack = vec![(0, n - 1)];
    while let Some((i, j)) = stack.pop() {
        if j - i < 2 {
            continue;
        }
        let m = choice[i * n + j];
        out.push([p[i], p[m], p[j]]);
        stack.push((m, j));
        stack.push((i, m));
    }
    out
}

const MULTI: u32 = u32::MAX - 2;
const OPEN: u32 = u32::MAX - 1;
const UNUSED: u32 = u32::MAX;

struct ShellBucketResult {
    bucket: Vec<u32>,
    welded_flip: Option<Vec<bool>>,
    welded_loops: Option<Vec<(Vec<u32>, bool)>>,
}

/// Per face, the closed shell of `welded` it lies in when `split`, so each
/// closed shell keeps its own vertices where it touches another; `OPEN` for
/// every other face.
fn shell_buckets(
    welded: &Mesh,
    keep: &[bool],
    degenerate: &[bool],
    split: bool,
    orient_faces: bool,
) -> ShellBucketResult {
    let nf = welded.n_faces();
    if !split {
        return ShellBucketResult {
            bucket: vec![OPEN; nf],
            welded_flip: None,
            welded_loops: None,
        };
    }
    let skip: Vec<bool> = (0..nf).map(|f| !keep[f] || degenerate[f]).collect();
    let edges = EdgeMap::new(welded, Some(&skip));
    let oriented;
    let mut welded_flip = None;
    let (m, edges) = if orient_faces {
        let flip = orient_with(welded, &skip, &edges);
        let any_flip = flip.iter().any(|&f| f);
        welded_flip = Some(flip);
        if any_flip {
            let flip_ref = welded_flip.as_ref().expect("set above");
            let tris = welded
                .triangles()
                .iter()
                .zip(flip_ref)
                .map(|(&t, &f)| if f { [t[0], t[2], t[1]] } else { t })
                .collect();
            oriented =
                Mesh::new(welded.vertices().to_vec(), tris).expect("same vertices and faces");
            let new_edges = EdgeMap::new(&oriented, Some(&skip));
            (&oriented, new_edges)
        } else {
            (welded, edges)
        }
    } else {
        (welded, edges)
    };
    let shells = Shells::new(m, &edges);
    let closed = shells.closed_oriented(m, &edges);
    let welded_loops = Some(edges.boundary_loops(m));
    let bucket = (0..nf)
        .map(|f| match shells.of[f] {
            s if s != u32::MAX && closed[s as usize] => s,
            _ => OPEN,
        })
        .collect();
    ShellBucketResult {
        bucket,
        welded_flip,
        welded_loops,
    }
}

pub fn repair(mesh: &Mesh, opts: &RepairOptions) -> Result<(Mesh, RepairReport)> {
    use MeshProblemKind::{DegenerateFace, DuplicateFace};
    let weld = opts.weld.map(|t| tolerance::check("weld", t)).transpose()?;
    let tol = weld.unwrap_or(0.0);
    let before = validate(mesh, tol)?.summary;
    let (nv, nf) = (mesh.n_vertices(), mesh.n_faces());
    let mut actions = vec![];

    let rep: Vec<u32> = match weld {
        Some(t) => clusters(mesh.vertices(), t),
        None => (0..nv as u32).collect(),
    };
    let rep_is_identity = weld.is_none() || rep.iter().enumerate().all(|(i, &r)| r == i as u32);
    let welded_owned;
    let welded: &Mesh = if rep_is_identity {
        mesh
    } else {
        welded_owned = Mesh::new(
            mesh.vertices().to_vec(),
            mesh.triangles()
                .iter()
                .map(|t| t.map(|i| rep[i as usize]))
                .collect(),
        )?;
        &welded_owned
    };
    let tris = welded.triangles();

    let degenerate = degenerate_mask(welded);
    let mut keep = vec![true; nf];
    if opts.remove_degenerate {
        for f in (0..nf).filter(|&f| degenerate[f]) {
            keep[f] = false;
            actions.push(RepairAction::FaceRemoved {
                face: f as u32,
                reason: DegenerateFace,
            });
        }
    }
    if opts.remove_duplicate_faces {
        let mut seen: FxHashMap<[u32; 3], u32> =
            FxHashMap::with_capacity_and_hasher(nf, FxBuildHasher);
        for f in 0..nf {
            if !keep[f] || degenerate[f] {
                continue;
            }
            let mut s = tris[f];
            s.sort_unstable();
            if *seen.entry(s).or_insert(f as u32) != f as u32 {
                keep[f] = false;
                actions.push(RepairAction::FaceRemoved {
                    face: f as u32,
                    reason: DuplicateFace,
                });
            }
        }
    }

    let split = weld.is_some() && !opts.weld_touching_shells;
    let ShellBucketResult {
        bucket,
        welded_flip,
        welded_loops,
    } = shell_buckets(welded, &keep, &degenerate, split, opts.orient);

    let orig = mesh.triangles();
    let kept_faces: Vec<u32> = (0..nf as u32).filter(|&f| keep[f as usize]).collect();

    // Flat cluster->(bucket, first_row) mapping; overflow map is only used for
    // clusters shared by multiple buckets (touching closed shells).
    let mut single_bucket = vec![UNUSED; nv];
    let mut single_row = vec![u32::MAX; nv];
    let mut first_face = vec![u32::MAX; nv];
    let mut overflow: FxHashMap<(u32, u32), u32> = FxHashMap::with_hasher(FxBuildHasher);
    let mut multi_clusters: Vec<u32> = vec![];
    for &f in &kept_faces {
        let b = bucket[f as usize];
        for &j in &orig[f as usize] {
            let ju = j as usize;
            if first_face[ju] == u32::MAX {
                first_face[ju] = f;
            }
            let c = rep[ju];
            let cu = c as usize;
            let sb = single_bucket[cu];
            if sb == b {
                if j < single_row[cu] {
                    single_row[cu] = j;
                }
            } else if sb == UNUSED {
                single_bucket[cu] = b;
                single_row[cu] = j;
            } else {
                if sb != MULTI {
                    overflow.insert((c, sb), single_row[cu]);
                    multi_clusters.push(c);
                    single_bucket[cu] = MULTI;
                }
                let entry = overflow.entry((c, b)).or_insert(j);
                *entry = (*entry).min(j);
            }
        }
    }

    let mut idents: Vec<(u32, u32, u32)> = Vec::with_capacity(nv + multi_clusters.len());
    for c in 0..nv as u32 {
        let sb = single_bucket[c as usize];
        if sb == UNUSED {
            if rep[c as usize] == c && !opts.remove_unused_vertices {
                idents.push((c, UNUSED, c));
            }
        } else if sb != MULTI {
            idents.push((c, sb, c));
        }
    }
    if !multi_clusters.is_empty() {
        let mut by_multi: FxHashMap<u32, Vec<(u32, u32)>> =
            FxHashMap::with_capacity_and_hasher(multi_clusters.len(), FxBuildHasher);
        for (&(c, b), &row) in &overflow {
            by_multi.entry(c).or_default().push((row, b));
        }
        for (&c, list) in by_multi.iter_mut() {
            list.sort_unstable();
            for (k, &(row, b)) in list.iter().enumerate() {
                idents.push((if k == 0 { c } else { row }, b, c));
            }
        }
        idents.sort_unstable();
    }

    let mut out_single = vec![u32::MAX; nv];
    let mut out_multi: FxHashMap<(u32, u32), u32> = if multi_clusters.is_empty() {
        FxHashMap::with_hasher(FxBuildHasher)
    } else {
        FxHashMap::with_capacity_and_hasher(overflow.len(), FxBuildHasher)
    };
    let mut first_of_cluster = vec![u32::MAX; nv];
    let mut seen_row = vec![u32::MAX; nv];
    let mut kept_vertices = Vec::with_capacity(idents.len());
    let mut splits = vec![];
    for (k, &(row, b, c)) in idents.iter().enumerate() {
        let ku = k as u32;
        if single_bucket[c as usize] == MULTI {
            out_multi.insert((c, b), ku);
        } else {
            out_single[c as usize] = ku;
        }
        if first_of_cluster[c as usize] == u32::MAX {
            first_of_cluster[c as usize] = ku;
        }
        kept_vertices.push(row);
        if seen_row[row as usize] != u32::MAX {
            splits.push(RepairAction::VertexSplit {
                vertex: row,
                copy: ku,
            });
        } else {
            seen_row[row as usize] = ku;
        }
    }

    let has_multi = !multi_clusters.is_empty();
    let out_idx = |c: u32, b: u32| -> u32 {
        if has_multi && single_bucket[c as usize] == MULTI {
            out_multi[&(c, b)]
        } else {
            out_single[c as usize]
        }
    };

    let vertex_map: Vec<Option<u32>> = (0..nv)
        .map(|i| {
            let c = rep[i];
            let f = first_face[i];
            if f != u32::MAX {
                Some(out_idx(c, bucket[f as usize]))
            } else {
                let k = first_of_cluster[c as usize];
                (k != u32::MAX).then_some(k)
            }
        })
        .collect();
    let mut weld_actions = vec![];
    for i in 0..nv {
        let into = match vertex_map[i] {
            Some(k) if first_face[i] != u32::MAX => kept_vertices[k as usize],
            _ => rep[i],
        };
        if into != i as u32 {
            weld_actions.push(RepairAction::VertexMerged {
                vertex: i as u32,
                into,
            });
        }
    }
    weld_actions.extend(splits);
    actions.splice(0..0, weld_actions);
    for c in 0..nv as u32 {
        if rep[c as usize] == c && first_of_cluster[c as usize] == u32::MAX {
            actions.push(RepairAction::VertexRemoved { vertex: c });
        }
    }
    let mut face_map = vec![None; nf];
    for (k, &f) in kept_faces.iter().enumerate() {
        face_map[f as usize] = Some(k as u32);
    }
    let vertices: Vec<[f64; 3]> = kept_vertices
        .iter()
        .map(|&i| mesh.vertices()[i as usize])
        .collect();
    let mut out_tris: Vec<[u32; 3]> = if !has_multi {
        kept_faces
            .iter()
            .map(|&f| orig[f as usize].map(|j| out_single[rep[j as usize] as usize]))
            .collect()
    } else {
        kept_faces
            .iter()
            .map(|&f| {
                let b = bucket[f as usize];
                orig[f as usize].map(|j| out_idx(rep[j as usize], b))
            })
            .collect()
    };

    let reverse = |t: &mut [u32; 3]| *t = [t[0], t[2], t[1]];
    // When `shell_buckets` ran and no cluster was split across multiple buckets,
    // `(vertices, out_tris)` is strictly order-preserving isomorphic to the kept
    // faces of `welded`, so orientation and boundary loops can be reused directly.
    let (mut flipped, loops) = if !has_multi && split {
        let flipped = if let Some(wf) = welded_flip {
            let f_out: Vec<bool> = kept_faces.iter().map(|&f| wf[f as usize]).collect();
            for (t, &fl) in out_tris.iter_mut().zip(&f_out) {
                if fl {
                    reverse(t);
                }
            }
            f_out
        } else {
            vec![false; out_tris.len()]
        };
        let loops = welded_loops
            .expect("computed when split")
            .into_iter()
            .map(|(mut ring, ok)| {
                for v in &mut ring {
                    *v = out_single[*v as usize];
                }
                (ring, ok)
            })
            .collect();
        (flipped, loops)
    } else if opts.orient {
        let cur = Mesh::new(vertices.clone(), out_tris.clone())?;
        let skip = degenerate_mask(&cur);
        let edges = EdgeMap::new(&cur, Some(&skip));
        let fl = orient_with(&cur, &skip, &edges);
        let loops = if fl.iter().any(|&f| f) {
            for (t, &f) in out_tris.iter_mut().zip(&fl) {
                if f {
                    reverse(t);
                }
            }
            let cur2 = Mesh::new(vertices.clone(), out_tris.clone())?;
            EdgeMap::new(&cur2, Some(&skip)).boundary_loops(&cur2)
        } else {
            edges.boundary_loops(&cur)
        };
        (fl, loops)
    } else {
        let cur = Mesh::new(vertices.clone(), out_tris.clone())?;
        let skip = degenerate_mask(&cur);
        let loops = EdgeMap::new(&cur, Some(&skip)).boundary_loops(&cur);
        (vec![false; out_tris.len()], loops)
    };

    let mut holes_left = 0;
    let mut added = vec![];
    let can_fill = opts.fill_holes.is_some() && loops.iter().any(|(_, ok)| *ok);
    if !can_fill {
        holes_left = loops.len();
    } else {
        let how = opts.fill_holes.expect("checked above");
        let edge = |a: u32, b: u32| [a.min(b), a.max(b)];
        let sorted = |mut t: [u32; 3]| {
            t.sort_unstable();
            t
        };
        let mut edges: FxHashSet<[u32; 2]> =
            FxHashSet::with_capacity_and_hasher(out_tris.len() * 3 / 2 + 16, FxBuildHasher);
        let mut faces: FxHashSet<[u32; 3]> =
            FxHashSet::with_capacity_and_hasher(out_tris.len(), FxBuildHasher);
        for &t in &out_tris {
            edges.insert(edge(t[0], t[1]));
            edges.insert(edge(t[1], t[2]));
            edges.insert(edge(t[2], t[0]));
            faces.insert(sorted(t));
        }
        for (hole, (ring, ok)) in loops.iter().enumerate() {
            if !*ok {
                holes_left += 1;
                continue;
            }
            let mut p = ring.clone();
            p[1..].reverse();
            let new = fill(&vertices, &p, how);
            let rim: FxHashSet<[u32; 2]> = (0..p.len())
                .map(|k| edge(p[k], p[(k + 1) % p.len()]))
                .collect();
            let valid = new.iter().all(|&t| {
                let [a, b, c] = t.map(|i| vertices[i as usize]);
                !collinear3(a, b, c)
                    && !faces.contains(&sorted(t))
                    && (0..3)
                        .map(|k| edge(t[k], t[(k + 1) % 3]))
                        .all(|e| rim.contains(&e) || !edges.contains(&e))
            });
            if !valid {
                holes_left += 1;
                continue;
            }
            for t in new {
                edges.insert(edge(t[0], t[1]));
                edges.insert(edge(t[1], t[2]));
                edges.insert(edge(t[2], t[0]));
                faces.insert(sorted(t));
                added.push(RepairAction::FaceAdded {
                    face: out_tris.len() as u32,
                    hole: hole as u32,
                });
                out_tris.push(t);
            }
        }
    }
    // A fill can close a shell or change nesting, so orient again to keep
    // repair idempotent; a face flipped twice nets to no action.
    if opts.orient && !added.is_empty() {
        let again = orient(&Mesh::new(vertices.clone(), out_tris.clone())?);
        for (k, t) in out_tris.iter_mut().enumerate().filter(|&(k, _)| again[k]) {
            reverse(t);
            if let Some(f) = flipped.get_mut(k) {
                *f = !*f;
            }
        }
    }
    actions.extend(
        (0..flipped.len())
            .filter(|&k| flipped[k])
            .map(|k| RepairAction::FaceFlipped {
                face: kept_faces[k],
            }),
    );
    actions.extend(added);

    if actions.is_empty() {
        return Ok((
            mesh.clone(),
            RepairReport {
                actions,
                vertex_map,
                face_map,
                before: before.clone(),
                after: before,
                holes_left,
            },
        ));
    }

    let n_out = out_tris.len();
    let out = Mesh::new(vertices, out_tris)?
        .with_attributes(
            mesh.vertex_attributes().take(&kept_vertices),
            mesh.face_attributes().take(&kept_faces).pad_nulls(n_out),
        )?
        .with_meta_from(mesh);
    let after = validate(&out, tol)?.summary;
    Ok((
        out,
        RepairReport {
            actions,
            vertex_map,
            face_map,
            before,
            after,
            holes_left,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measure::volume;
    use proptest::prelude::*;
    use wireframes_core::fixtures::{self, Rng, broken};
    use wireframes_core::{Column, Error};

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * 1f64.max(a.abs()).max(b.abs())
    }

    fn fix(m: &Mesh) -> (Mesh, RepairReport) {
        repair(m, &RepairOptions::default()).unwrap()
    }

    fn check_maps(input: &Mesh, out: &Mesh, r: &RepairReport) {
        assert_eq!(r.vertex_map.len(), input.n_vertices());
        assert_eq!(r.face_map.len(), input.n_faces());
        for (f, m) in r.face_map.iter().enumerate() {
            let Some(g) = m else { continue };
            let mut want: Vec<u32> = input.triangles()[f]
                .iter()
                .map(|&i| r.vertex_map[i as usize].expect("corner of a kept face"))
                .collect();
            let mut got = out.triangles()[*g as usize].to_vec();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(want, got, "face {f}");
        }
        for (i, m) in r.vertex_map.iter().enumerate() {
            if let Some(j) = m {
                let (a, b) = (input.vertices()[i], out.vertices()[*j as usize]);
                let tol = 1e-12;
                assert!((0..3).all(|k| (a[k] - b[k]).abs() <= tol) || r.actions.iter().any(
                    |x| matches!(x, RepairAction::VertexMerged { vertex, .. } if *vertex == i as u32)
                ));
            }
        }
    }

    #[test]
    fn inward_shells_are_found_at_any_scale() {
        for k in [-1064, 498] {
            let m = broken::inward_cube();
            let v = m
                .vertices()
                .iter()
                .map(|p| p.map(|x| x * 2f64.powi(k / 2) * 2f64.powi(k - k / 2)))
                .collect();
            let m = m.with_vertices(v).unwrap();
            assert_eq!(m.validate(0.0).unwrap().summary.inward_shells, 1, "2^{k}");
            let (_, r) = fix(&m);
            let want: Vec<_> = (0..12)
                .map(|face| RepairAction::FaceFlipped { face })
                .collect();
            assert_eq!(r.actions, want, "2^{k}");
            assert!(r.after.is_solid(), "2^{k}: {:?}", r.after);
        }
    }

    #[test]
    fn valid_meshes_are_unchanged() {
        for m in [
            fixtures::cube(),
            fixtures::tetrahedron(),
            fixtures::sphere(2),
            fixtures::torus(12, 8),
            fixtures::nested_shells(),
            fixtures::vertex_touching_cavity(),
            fixtures::open_cube(),
            fixtures::pit_surface(12, 3),
        ] {
            let (out, r) = fix(&m);
            assert!(r.actions.is_empty(), "{:?}", r.actions);
            assert_eq!(out, m);
            assert_eq!(r.before, r.after);
            assert!(
                r.vertex_map
                    .iter()
                    .enumerate()
                    .all(|(i, x)| *x == Some(i as u32))
            );
        }
    }

    #[test]
    fn broken_fixtures_become_solids_and_report_every_change() {
        use RepairAction::*;
        let cases: Vec<(Mesh, Vec<RepairAction>)> = vec![
            (
                broken::degenerate_face(),
                vec![
                    FaceRemoved {
                        face: 12,
                        reason: MeshProblemKind::DegenerateFace,
                    },
                    VertexRemoved { vertex: 8 },
                ],
            ),
            (
                broken::duplicate_face(),
                vec![FaceRemoved {
                    face: 12,
                    reason: MeshProblemKind::DuplicateFace,
                }],
            ),
            (
                broken::duplicate_vertex(),
                vec![VertexMerged { vertex: 8, into: 0 }],
            ),
            (broken::unused_vertex(), vec![VertexRemoved { vertex: 8 }]),
            (broken::flipped_face(), vec![FaceFlipped { face: 0 }]),
            (
                broken::inward_cube(),
                (0..12).map(|face| FaceFlipped { face }).collect(),
            ),
        ];
        for (m, want) in cases {
            let s = m.validate(0.0).unwrap().summary;
            assert!(!s.is_solid() || s.unused_vertices > 0);
            let (out, r) = fix(&m);
            assert_eq!(out.validate(0.0).unwrap().summary.unused_vertices, 0);
            assert_eq!(r.actions, want);
            assert!(r.after.is_solid(), "{:?}", r.after);
            assert!(close(volume(&out).unwrap(), 1.0));
            check_maps(&m, &out, &r);
        }
    }

    #[test]
    fn unrepairable_defects_stay_reported() {
        for m in [
            broken::non_manifold_fin(),
            broken::bowtie(),
            broken::edge_overlapping_shells(),
            broken::overlapping_cubes(),
            broken::touching_cubes(),
        ] {
            let (out, r) = fix(&m);
            assert!(!r.after.is_solid());
            let (_, again) = fix(&out);
            assert!(again.actions.is_empty(), "{:?}", again.actions);
        }
    }

    #[test]
    fn touching_shells_keep_their_own_vertices() {
        let apart = fixtures::edge_touching_cubes(false);
        let (out, r) = fix(&apart);
        assert!(r.actions.is_empty(), "{:?}", r.actions);
        assert_eq!(out, apart);

        let welded = fixtures::edge_touching_cubes(true);
        let (out, r) = fix(&welded);
        let splits: Vec<&RepairAction> = r
            .actions
            .iter()
            .filter(|a| matches!(a, RepairAction::VertexSplit { .. }))
            .collect();
        assert_eq!(splits.len(), 2, "{:?}", r.actions);
        assert_eq!(r.actions.len(), 2, "{:?}", r.actions);
        assert_eq!(out.n_vertices(), 16);
        assert!(r.after.is_solid() && r.before.is_solid(), "{:?}", r.after);
        assert_eq!(
            (
                r.after.touching_shell_edges,
                r.after.touching_shell_vertices
            ),
            (1, 2)
        );
        let (again, r2) = fix(&out);
        assert!(r2.actions.is_empty(), "{:?}", r2.actions);
        assert_eq!(again, out);

        let soup = fixtures::soup(&apart);
        let (out, r) = fix(&soup);
        assert!(r.after.is_solid(), "{:?}", r.after);
        assert_eq!((out.n_vertices(), r.after.shells), (16, 2));
        assert!(close(volume(&out).unwrap(), 2.0));
        assert!(fix(&out).1.actions.is_empty());

        let opts = RepairOptions {
            weld_touching_shells: true,
            ..RepairOptions::default()
        };
        let (out, r) = repair(&apart, &opts).unwrap();
        assert_eq!(out.n_vertices(), 14);
        assert_eq!(
            r.actions
                .iter()
                .filter(|a| matches!(a, RepairAction::VertexMerged { .. }))
                .count(),
            2
        );
        assert!(r.after.is_solid(), "{:?}", r.after);
        check_maps(&apart, &out, &r);
    }

    #[test]
    fn soup_welds_back_into_the_solid() {
        let m = fixtures::soup(&fixtures::sphere(2));
        let (out, r) = fix(&m);
        assert!(r.after.is_solid());
        assert_eq!(out.n_vertices(), fixtures::sphere(2).n_vertices());
        assert!(close(
            volume(&out).unwrap(),
            volume(&fixtures::sphere(2)).unwrap()
        ));
        check_maps(&m, &out, &r);
    }

    #[test]
    fn tolerance_weld_is_transitive() {
        let m = Mesh::new(
            vec![[0.0; 3], [0.6, 0.0, 0.0], [1.2, 0.0, 0.0], [5.0, 0.0, 0.0]],
            vec![],
        )
        .unwrap();
        let opts = RepairOptions {
            weld: Some(1.0),
            remove_unused_vertices: false,
            ..RepairOptions::default()
        };
        let (out, r) = repair(&m, &opts).unwrap();
        assert_eq!(out.n_vertices(), 2);
        assert_eq!(r.vertex_map, vec![Some(0), Some(0), Some(0), Some(1)]);
        let bad = RepairOptions {
            weld: Some(-1.0),
            ..RepairOptions::default()
        };
        assert!(matches!(repair(&m, &bad), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn holes_are_filled_with_outward_faces() {
        for how in [HoleFill::Fan, HoleFill::MinArea] {
            let m = fixtures::open_cube()
                .with_face_column("id", Column::i64((0..10).collect()))
                .unwrap();
            let opts = RepairOptions {
                fill_holes: Some(how),
                ..RepairOptions::default()
            };
            let (out, r) = repair(&m, &opts).unwrap();
            assert_eq!(r.holes_left, 0);
            assert_eq!(
                r.actions,
                vec![
                    RepairAction::FaceAdded { face: 10, hole: 0 },
                    RepairAction::FaceAdded { face: 11, hole: 0 },
                ]
            );
            assert!(r.after.is_solid(), "{:?}", r.after);
            assert!(close(volume(&out).unwrap(), 1.0));
            let id = out.face_attributes().column("id").unwrap();
            assert!(id.is_valid(9) && !id.is_valid(10) && !id.is_valid(11));
            let (_, again) = repair(&out, &opts).unwrap();
            assert!(again.actions.is_empty());
        }
        let (_, r) = fix(&fixtures::open_cube());
        assert_eq!(r.holes_left, 1);
    }

    fn fan_fill_twice(v: Vec<[f64; 3]>, t: Vec<[u32; 3]>) -> (RepairReport, RepairReport) {
        let opts = RepairOptions {
            fill_holes: Some(HoleFill::Fan),
            ..RepairOptions::default()
        };
        let (out, r) = repair(&Mesh::new(v, t).unwrap(), &opts).unwrap();
        let (_, again) = repair(&out, &opts).unwrap();
        (r, again)
    }

    #[test]
    fn fan_fill_of_a_flat_surface_is_idempotent() {
        let square = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let (r, again) = fan_fill_twice(square.clone(), vec![[0, 1, 2], [0, 2, 3]]);
        assert!(r.actions.is_empty(), "{:?}", r.actions);
        assert_eq!(r.holes_left, 1);
        assert_eq!(r.after.duplicate_faces, 0);
        assert!(again.actions.is_empty(), "{:?}", again.actions);
        let (r, again) = fan_fill_twice(square, vec![[0, 1, 2]]);
        assert_eq!(r.holes_left, 1);
        assert!(again.actions.is_empty(), "{:?}", again.actions);
    }

    #[test]
    fn fan_fill_does_not_add_degenerate_faces() {
        let (r, again) = fan_fill_twice(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            vec![[0, 1, 3], [1, 2, 3]],
        );
        assert_eq!(r.after.degenerate_faces, 0);
        assert_eq!(r.holes_left, 1);
        assert!(again.actions.is_empty(), "{:?}", again.actions);
    }

    #[test]
    fn min_area_avoids_collinear_triangles() {
        let ring = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let p: Vec<u32> = (0..5).collect();
        let t = fill(&ring, &p, HoleFill::MinArea);
        assert_eq!(t.len(), 3);
        for f in t {
            let c = f.map(|i| ring[i as usize]);
            assert!(!wireframes_core::predicates::collinear3(c[0], c[1], c[2]));
        }
    }

    fn scrambled(seed: u64, base: &Mesh) -> Mesh {
        let mut rng = Rng::new(seed);
        let mut faces = base.triangles().to_vec();
        let extra = rng.below(4);
        for _ in 0..extra {
            let f = faces[rng.below(faces.len())];
            faces.push(f);
        }
        rng.shuffle(&mut faces);
        for t in faces.iter_mut() {
            if rng.below(3) == 0 {
                *t = [t[0], t[2], t[1]];
            }
        }
        let mut perm: Vec<u32> = (0..base.n_vertices() as u32).collect();
        rng.shuffle(&mut perm);
        let mut v = vec![[0.0; 3]; base.n_vertices()];
        for (i, &p) in perm.iter().enumerate() {
            v[p as usize] = base.vertices()[i];
        }
        let t = faces.iter().map(|t| t.map(|i| perm[i as usize])).collect();
        let m = Mesh::new(v, t).unwrap();
        fixtures::soup(&m)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn repair_restores_scrambled_solids(seed in any::<u64>(), which in 0usize..4) {
            let base = match which {
                0 => fixtures::cube(),
                1 => fixtures::sphere(1),
                2 => fixtures::torus(8, 6),
                _ => fixtures::nested_shells(),
            };
            let m = scrambled(seed, &base);
            let (out, r) = fix(&m);
            prop_assert!(r.after.is_solid(), "{:?}", r.after);
            prop_assert!(close(volume(&out).unwrap(), volume(&base).unwrap()));
            check_maps(&m, &out, &r);
            let (again, r2) = fix(&out);
            prop_assert!(r2.actions.is_empty(), "{:?}", r2.actions);
            prop_assert_eq!(again, out);
        }
    }
}
