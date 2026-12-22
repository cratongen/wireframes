use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use rayon::prelude::*;
use spade::handles::FixedVertexHandle;
use spade::{ConstrainedDelaunayTriangulation, HasPosition, Point2, Triangulation};
use wireframes_core::predicates::{kept_axes, orient2d};
use wireframes_core::tolerance::key2;
pub use wireframes_core::vec3::{add, cross, dist, dot, face_normal, norm, normalize, scale, sub};
use wireframes_core::{Error, Result};

const FX_K: u64 = 0x517cc1b727220a95;

#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let v = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_to_hash(v);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let v = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add_to_hash(v);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let v = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            self.add_to_hash(v);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub(crate) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(crate) type FxHashSet<K> = HashSet<K, FxBuildHasher>;

/// Reverses winding of every triangle in place.
pub(crate) fn flip_tris(tris: &mut [[u32; 3]]) {
    for t in tris {
        t.swap(1, 2);
    }
}

/// Newell normal of a closed ring, length twice the vector area, about the
/// ring's first vertex.
pub fn newell(ring: &[[f64; 3]]) -> [f64; 3] {
    let o = ring[0];
    let mut n = [0.0; 3];
    for i in 0..ring.len() {
        let a = sub(ring[i], o);
        let b = sub(ring[(i + 1) % ring.len()], o);
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    n
}

pub fn centroid(points: &[[f64; 3]]) -> [f64; 3] {
    let s = points.iter().fold([0.0; 3], |s, &p| add(s, p));
    scale(s, 1.0 / points.len() as f64)
}

pub fn check_distinct_corners(triangles: &[[u32; 3]]) -> Result<()> {
    match triangles
        .iter()
        .position(|t| t[0] == t[1] || t[1] == t[2] || t[2] == t[0])
    {
        Some(f) => Err(Error::invalid(format!(
            "mesh triangles must use three distinct vertices: face {f} is {:?}",
            triangles[f]
        ))),
        None => Ok(()),
    }
}

/// Exact crossing test of horizontal ray `(p[0], +inf)` at `y = p[1]` against
/// segment `a -> b`. The X-range filter is exact because the crossing `x` lies
/// in `[min(a_x, b_x), max(a_x, b_x)]` whenever `a_y, b_y` straddle `p_y`.
#[inline]
fn edge_crosses(a: [f64; 2], b: [f64; 2], min_x: f64, max_x: f64, p: [f64; 2]) -> bool {
    if (a[1] > p[1]) != (b[1] > p[1]) {
        if p[0] > max_x {
            return false;
        }
        if p[0] < min_x {
            return true;
        }
        let o = orient2d(a, b, p);
        (o > 0.0) == (b[1] > a[1])
    } else {
        false
    }
}

/// Even-odd inside test of `p` against closed rings; exact through `orient2d`.
#[allow(dead_code)]
pub fn even_odd(rings: &[Vec<[f64; 2]>], p: [f64; 2]) -> bool {
    let mut inside = false;
    for ring in rings {
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            let (min_x, max_x) = if a[0] <= b[0] {
                (a[0], b[0])
            } else {
                (b[0], a[0])
            };
            if edge_crosses(a, b, min_x, max_x, p) {
                inside = !inside;
            }
        }
    }
    inside
}

#[derive(Clone, Copy)]
struct Edge2 {
    a: [f64; 2],
    b: [f64; 2],
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

#[derive(Clone, Copy)]
struct RingBvhNode {
    min_y: f64,
    max_y: f64,
    max_x: f64,
    first: u32,
    count: u32,
}

const RING_LEAF_SIZE: usize = 8;
const RING_BVH_THRESHOLD: usize = 32;

struct RingEntry {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    root: u32,
    edge_start: u32,
    edge_end: u32,
}

/// Spatial index over closed 2D rings for exact `O(log B)` even-odd queries.
pub(crate) struct RingIndex {
    global_min_x: f64,
    global_max_x: f64,
    global_min_y: f64,
    global_max_y: f64,
    entries: Vec<RingEntry>,
    edges: Vec<Edge2>,
    nodes: Vec<RingBvhNode>,
}

fn build_ring_bvh(edges: &mut [Edge2], base: u32, nodes: &mut Vec<RingBvhNode>) -> u32 {
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for e in edges.iter() {
        min_y = min_y.min(e.min_y);
        max_y = max_y.max(e.max_y);
        max_x = max_x.max(e.max_x);
    }
    let idx = nodes.len() as u32;
    if edges.len() <= RING_LEAF_SIZE {
        nodes.push(RingBvhNode {
            min_y,
            max_y,
            max_x,
            first: base,
            count: edges.len() as u32,
        });
        return idx;
    }
    let mid = edges.len() / 2;
    edges.select_nth_unstable_by(mid, |a, b| {
        let ya = 0.5 * a.min_y + 0.5 * a.max_y;
        let yb = 0.5 * b.min_y + 0.5 * b.max_y;
        ya.total_cmp(&yb)
    });
    nodes.push(RingBvhNode {
        min_y,
        max_y,
        max_x,
        first: 0,
        count: 0,
    });
    let (left, right) = edges.split_at_mut(mid);
    build_ring_bvh(left, base, nodes);
    let right_idx = build_ring_bvh(right, base + mid as u32, nodes);
    nodes[idx as usize].first = right_idx;
    idx
}

impl RingIndex {
    pub fn new(rings: &[Vec<[f64; 2]>]) -> RingIndex {
        let total: usize = rings.iter().map(Vec::len).sum();
        let mut edges = Vec::with_capacity(total);
        let mut nodes = Vec::new();
        let mut entries = Vec::new();
        let mut g_min_x = f64::INFINITY;
        let mut g_max_x = f64::NEG_INFINITY;
        let mut g_min_y = f64::INFINITY;
        let mut g_max_y = f64::NEG_INFINITY;

        let per_ring = rings.len() <= 16;
        for ring in rings {
            let n = ring.len();
            if n < 2 {
                continue;
            }
            let start = edges.len();
            let mut r_min_x = f64::INFINITY;
            let mut r_max_x = f64::NEG_INFINITY;
            let mut r_min_y = f64::INFINITY;
            let mut r_max_y = f64::NEG_INFINITY;
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                if a[1] == b[1] {
                    continue;
                }
                let (min_x, max_x) = if a[0] <= b[0] {
                    (a[0], b[0])
                } else {
                    (b[0], a[0])
                };
                let (min_y, max_y) = if a[1] <= b[1] {
                    (a[1], b[1])
                } else {
                    (b[1], a[1])
                };
                r_min_x = r_min_x.min(min_x);
                r_max_x = r_max_x.max(max_x);
                r_min_y = r_min_y.min(min_y);
                r_max_y = r_max_y.max(max_y);
                edges.push(Edge2 {
                    a,
                    b,
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                });
            }
            let end = edges.len();
            if start == end {
                continue;
            }
            g_min_x = g_min_x.min(r_min_x);
            g_max_x = g_max_x.max(r_max_x);
            g_min_y = g_min_y.min(r_min_y);
            g_max_y = g_max_y.max(r_max_y);
            if per_ring {
                let root = if end - start > RING_BVH_THRESHOLD {
                    build_ring_bvh(&mut edges[start..end], start as u32, &mut nodes)
                } else {
                    u32::MAX
                };
                entries.push(RingEntry {
                    min_x: r_min_x,
                    max_x: r_max_x,
                    min_y: r_min_y,
                    max_y: r_max_y,
                    root,
                    edge_start: start as u32,
                    edge_end: end as u32,
                });
            }
        }
        if !per_ring && !edges.is_empty() {
            let len = edges.len();
            build_ring_bvh(&mut edges[..len], 0, &mut nodes);
        }
        RingIndex {
            global_min_x: g_min_x,
            global_max_x: g_max_x,
            global_min_y: g_min_y,
            global_max_y: g_max_y,
            entries,
            edges,
            nodes,
        }
    }

    #[inline]
    fn query_bvh(&self, root: u32, p: [f64; 2]) -> bool {
        let mut inside = false;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = root;
        let (px, py) = (p[0], p[1]);
        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let node = self.nodes[idx as usize];
            if py < node.min_y || py >= node.max_y || px > node.max_x {
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for e in &self.edges[start..end] {
                    if edge_crosses(e.a, e.b, e.min_x, e.max_x, p) {
                        inside = !inside;
                    }
                }
            } else {
                stack[sp] = node.first;
                stack[sp + 1] = idx + 1;
                sp += 2;
            }
        }
        inside
    }

    #[inline]
    pub fn contains(&self, p: [f64; 2]) -> bool {
        if self.edges.is_empty() {
            return false;
        }
        let (px, py) = (p[0], p[1]);
        // A ray to +inf crosses every closed ring strictly to its right an even number of times.
        if px < self.global_min_x
            || px > self.global_max_x
            || py < self.global_min_y
            || py >= self.global_max_y
        {
            return false;
        }
        if !self.entries.is_empty() {
            let mut inside = false;
            for r in &self.entries {
                if px < r.min_x || px > r.max_x || py < r.min_y || py >= r.max_y {
                    continue;
                }
                if r.root != u32::MAX {
                    inside ^= self.query_bvh(r.root, p);
                } else {
                    for e in &self.edges[r.edge_start as usize..r.edge_end as usize] {
                        if edge_crosses(e.a, e.b, e.min_x, e.max_x, p) {
                            inside = !inside;
                        }
                    }
                }
            }
            inside
        } else {
            self.query_bvh(0, p)
        }
    }
}

#[derive(Clone, Copy)]
struct CdtVertex {
    pos: Point2<f64>,
    id: u32,
}

impl HasPosition for CdtVertex {
    type Scalar = f64;

    #[inline]
    fn position(&self) -> Point2<f64> {
        self.pos
    }
}

/// Planar constrained Delaunay triangulation in a frame `(u, v, w)`: `u, v` are
/// the plan coordinates and `w` is carried along, interpolated on split vertices.
pub struct Cdt {
    tri: ConstrainedDelaunayTriangulation<CdtVertex>,
    pub verts: Vec<[f64; 3]>,
    handle_of: Vec<FixedVertexHandle>,
    id_of: Vec<u32>,
    pinned: Vec<bool>,
}

impl Cdt {
    /// Bulk-loads distinct plan positions; `verts[i]` keeps id `i`.
    pub fn new(verts: Vec<[f64; 3]>) -> Result<Cdt> {
        let pts: Vec<CdtVertex> = verts
            .iter()
            .enumerate()
            .map(|(i, p)| CdtVertex {
                pos: Point2::new(p[0], p[1]),
                id: i as u32,
            })
            .collect();
        let tri = ConstrainedDelaunayTriangulation::<CdtVertex>::bulk_load(pts)
            .map_err(|e| Error::invalid(format!("coordinates out of range: {e:?}")))?;
        if tri.num_vertices() != verts.len() {
            return Err(Error::invalid("cdt vertices must be distinct in plan"));
        }
        let mut handle_of = vec![FixedVertexHandle::from_index(0); verts.len()];
        let mut id_of = vec![u32::MAX; tri.num_vertices()];
        for v in tri.fixed_vertices() {
            let id = tri.vertex(v).data().id;
            handle_of[id as usize] = v;
            id_of[v.index()] = id;
        }
        let pinned = vec![false; verts.len()];
        Ok(Cdt {
            tri,
            verts,
            handle_of,
            id_of,
            pinned,
        })
    }

    /// Keeps `w` of vertex `id` when a later constraint passes through it.
    pub fn pin(&mut self, id: u32) {
        self.pinned[id as usize] = true;
    }

    fn push(&mut self, p: [f64; 3], h: FixedVertexHandle) -> u32 {
        let id = self.verts.len() as u32;
        self.verts.push(p);
        self.pinned.push(true);
        self.handle_of.push(h);
        if self.id_of.len() <= h.index() {
            self.id_of.resize(h.index() + 1, u32::MAX);
        }
        self.id_of[h.index()] = id;
        id
    }

    /// Adds the constraint `a -> b`, splitting crossed constraints; a split
    /// vertex takes `w` interpolated along the constraint it splits (the one
    /// inserted first). An unpinned vertex the constraint passes through takes
    /// `w` interpolated along `a -> b`. Every vertex on the constraint is then
    /// pinned.
    pub fn constrain(&mut self, a: u32, b: u32) {
        if a == b {
            return;
        }
        let (ha, hb) = (self.handle_of[a as usize], self.handle_of[b as usize]);
        let crossed: Vec<[u32; 2]> = self
            .tri
            .get_conflicting_edges_between_vertices(ha, hb)
            .map(|e| [e.from().fix(), e.to().fix()].map(|h| self.id_of[h.index()]))
            .collect();
        let before = self.tri.num_vertices();
        let chain = self
            .tri
            .add_constraint_and_split(ha, hb, |pos| CdtVertex { pos, id: u32::MAX });
        let on_line: Vec<FixedVertexHandle> = chain
            .iter()
            .flat_map(|&e| self.tri.directed_edge(e).vertices().map(|v| v.fix()))
            .filter(|h| h.index() < before)
            .collect();
        for h in on_line {
            let id = self.id_of[h.index()];
            if id != a && id != b && !self.pinned[id as usize] {
                let w = self.lerp_w([a, b], self.uv(id));
                self.verts[id as usize][2] = w;
            }
            self.pinned[id as usize] = true;
        }
        let after = self.tri.num_vertices();
        for i in before..after {
            let h = FixedVertexHandle::from_index(i);
            let p = self.tri.vertex(h).position();
            let p = [p.x, p.y];
            let along = crossed
                .iter()
                .map(|&[u, v]| (seg_dist2(self.uv(u), self.uv(v), p), [u, v]))
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .map_or([a, b], |(_, e)| e);
            let w = self.lerp_w(along, p);
            self.push([p[0], p[1], w], h);
        }
    }

    #[inline]
    fn uv(&self, id: u32) -> [f64; 2] {
        let p = self.verts[id as usize];
        [p[0], p[1]]
    }

    fn lerp_w(&self, [u, v]: [u32; 2], p: [f64; 2]) -> f64 {
        let (a, b) = (self.verts[u as usize], self.verts[v as usize]);
        let t = seg_param_2d([a[0], a[1]], [b[0], b[1]], p);
        a[2] + t * (b[2] - a[2])
    }

    /// Counter-clockwise triangles in `(u, v)`, in spade's face order.
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        let mut out = Vec::with_capacity(self.tri.num_inner_faces());
        for f in self.tri.inner_faces() {
            out.push(f.vertices().map(|v| self.id_of[v.fix().index()]));
        }
        out
    }
}

fn seg_param_2d(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l2 = d[0] * d[0] + d[1] * d[1];
    if l2 > 0.0 {
        (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn seg_dist2(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    let t = seg_param_2d(a, b, p);
    let q = [
        a[0] + t * (b[0] - a[0]) - p[0],
        a[1] + t * (b[1] - a[1]) - p[1],
    ];
    q[0] * q[0] + q[1] * q[1]
}

/// Triangulates closed rings (even-odd holes) in the projection dropping axis
/// `drop`. Returns the vertices (every ring vertex in order, then vertices
/// created where rings cross) and triangles wound so their normal's `drop`
/// component is positive. Vertices sharing a projected position share an id.
pub fn triangulate_rings(
    rings: &[Vec<[f64; 3]>],
    drop: usize,
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>)> {
    let (i, j) = kept_axes(drop);
    let to_uvw = |p: [f64; 3]| [p[i], p[j], p[drop]];
    let total_pts: usize = rings.iter().map(Vec::len).sum();
    let mut first: Vec<[f64; 3]> = Vec::with_capacity(total_pts);
    let mut seen: FxHashMap<[u64; 2], u32> =
        FxHashMap::with_capacity_and_hasher(total_pts, FxBuildHasher::default());
    let mut ids: Vec<Vec<u32>> = Vec::with_capacity(rings.len());
    let mut out: Vec<[f64; 3]> = Vec::with_capacity(total_pts);
    let mut alias: Vec<u32> = Vec::with_capacity(total_pts);
    for ring in rings {
        let mut r = Vec::with_capacity(ring.len());
        for &p in ring {
            let q = to_uvw(p);
            let id = *seen.entry(key2([q[0], q[1]])).or_insert_with(|| {
                first.push(q);
                (first.len() - 1) as u32
            });
            alias.push(id);
            out.push(p);
            r.push(id);
        }
        ids.push(r);
    }
    let mut cdt = Cdt::new(first)?;
    for r in &ids {
        for k in 0..r.len() {
            cdt.constrain(r[k], r[(k + 1) % r.len()]);
        }
    }
    let rings2: Vec<Vec<[f64; 2]>> = rings
        .iter()
        .map(|r| r.iter().map(|p| [p[i], p[j]]).collect())
        .collect();
    let ring_index = RingIndex::new(&rings2);
    let n_first = seen.len();
    let mut out_id: Vec<u32> = vec![u32::MAX; cdt.verts.len()];
    for (k, &a) in alias.iter().enumerate() {
        if out_id[a as usize] == u32::MAX {
            out_id[a as usize] = k as u32;
        }
    }
    for k in n_first..cdt.verts.len() {
        let q = cdt.verts[k];
        let mut p = [0.0; 3];
        p[i] = q[0];
        p[j] = q[1];
        p[drop] = q[2];
        out_id[k] = out.len() as u32;
        out.push(p);
    }
    let raw_tris = cdt.triangles();
    let verts = &cdt.verts;
    let classify = |t: &[u32; 3]| -> Option<[u32; 3]> {
        let c0 = verts[t[0] as usize];
        let c1 = verts[t[1] as usize];
        let c2 = verts[t[2] as usize];
        let m = [(c0[0] + c1[0] + c2[0]) / 3.0, (c0[1] + c1[1] + c2[1]) / 3.0];
        ring_index
            .contains(m)
            .then(|| t.map(|v| out_id[v as usize]))
    };
    let tris: Vec<[u32; 3]> = if raw_tris.len() >= 1024 {
        raw_tris.par_iter().filter_map(classify).collect()
    } else {
        raw_tris.iter().filter_map(classify).collect()
    };
    Ok((out, tris))
}

/// Undirected edge key.
#[inline]
pub fn ekey(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wireframes_core::fixtures::Rng;

    #[test]
    fn cdt_rejects_duplicate_plan_positions() {
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 5.0],
        ];
        assert!(Cdt::new(verts).is_err());
    }

    #[test]
    fn ring_index_matches_even_odd_bvh_and_multi_ring() {
        let mut rng = Rng::new(42);
        let star = |cx: f64, cy: f64, r0: f64, r1: f64, n: usize| -> Vec<[f64; 2]> {
            (0..n)
                .map(|k| {
                    let a = std::f64::consts::TAU * k as f64 / n as f64;
                    let r = if k % 2 == 0 { r1 } else { r0 };
                    [cx + r * a.cos(), cy + r * a.sin()]
                })
                .collect()
        };
        let big_rings = vec![
            star(0.0, 0.0, 6.0, 10.0, 200),
            star(0.0, 0.0, 2.0, 4.0, 100),
        ];
        let idx_big = RingIndex::new(&big_rings);
        for _ in 0..1000 {
            let p = [rng.uniform(-12.0, 12.0), rng.uniform(-12.0, 12.0)];
            assert_eq!(idx_big.contains(p), even_odd(&big_rings, p), "p={p:?}");
        }
        // Test exact vertex y-levels (horizontal ray passing through vertices)
        for ring in &big_rings {
            for &v in ring.iter().step_by(7) {
                for dx in [-15.0, -1.0, 0.0, 1.0, 15.0] {
                    let p = [v[0] + dx, v[1]];
                    assert_eq!(idx_big.contains(p), even_odd(&big_rings, p), "p={p:?}");
                }
            }
        }
        // Test > 16 rings (global BVH path)
        let mut many_rings = vec![star(0.0, 0.0, 45.0, 50.0, 40)];
        for i in 0..20 {
            let cx = -30.0 + (i % 5) as f64 * 15.0;
            let cy = -30.0 + (i / 5) as f64 * 15.0;
            many_rings.push(star(cx, cy, 2.0, 4.0, 12));
        }
        let idx_many = RingIndex::new(&many_rings);
        for _ in 0..1000 {
            let p = [rng.uniform(-55.0, 55.0), rng.uniform(-55.0, 55.0)];
            assert_eq!(idx_many.contains(p), even_odd(&many_rings, p), "p={p:?}");
        }
    }
}
