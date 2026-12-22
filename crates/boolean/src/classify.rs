//! Patch labelling. A patch is a maximal edge-connected set of sub-triangles
//! of one mesh that does not cross the other mesh's surface. A patch with an
//! input vertex off the other mesh is labelled from that vertex by an exact
//! axis-aligned ray; other patches by an exact side test across an
//! intersection edge.

use std::ops::ControlFlow;

use rayon::prelude::*;
use wireframes_core::predicates::{Sign, kept_axes, orient2d, side_of_plane};
use wireframes_core::topology::perturbed_orient;
use wireframes_core::{Aabb, Bvh, Error, Result};

use crate::arrangement::{Arrangement, Sub};
use crate::hp::{self, Pt};
use crate::util::{UnionFind, ekey, pack_edge, sort_dedup};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    In,
    Out,
    OnSame,
    OnOpp,
}

/// Flat CSR index from undirected edge `pack_edge(a, b)` to incident sub-triangles.
pub(crate) struct EdgeIndex {
    keys: Vec<u64>,
    offsets: Vec<u32>,
    subs: Vec<u32>,
}

impl EdgeIndex {
    fn from_subs(subs: &[Sub], base: u32) -> Self {
        let mut pairs: Vec<(u64, u32)> = vec![(0, 0); 3 * subs.len()];
        pairs.par_chunks_mut(3).enumerate().for_each(|(i, slot)| {
            let s = &subs[i];
            let id = base + i as u32;
            slot[0] = (pack_edge(s.v[0], s.v[1]), id);
            slot[1] = (pack_edge(s.v[1], s.v[2]), id);
            slot[2] = (pack_edge(s.v[2], s.v[0]), id);
        });
        pairs.par_sort_unstable();
        let mut keys = Vec::with_capacity(pairs.len() / 2 + 1);
        let mut offsets = Vec::with_capacity(pairs.len() / 2 + 2);
        let mut flat = Vec::with_capacity(pairs.len());
        let mut i = 0;
        while i < pairs.len() {
            let k = pairs[i].0;
            keys.push(k);
            offsets.push(flat.len() as u32);
            while i < pairs.len() && pairs[i].0 == k {
                flat.push(pairs[i].1);
                i += 1;
            }
        }
        offsets.push(flat.len() as u32);
        EdgeIndex {
            keys,
            offsets,
            subs: flat,
        }
    }

    #[inline]
    pub(crate) fn contains_key(&self, e: (u32, u32)) -> bool {
        self.keys.binary_search(&pack_edge(e.0, e.1)).is_ok()
    }

    #[inline]
    pub(crate) fn get(&self, e: (u32, u32)) -> Option<&[u32]> {
        let idx = self.keys.binary_search(&pack_edge(e.0, e.1)).ok()?;
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        Some(&self.subs[start..end])
    }
}

pub(crate) struct Patches {
    /// Patch id per sub-triangle; `u32::MAX` for sub-triangles on the other mesh.
    pub of: Vec<u32>,
    /// Sub-triangle ids of each patch, ascending.
    pub members: Vec<Vec<u32>>,
    /// Coplanar status per sub-triangle.
    pub on: Vec<Option<bool>>,
    /// Undirected edge to sub-triangles, per mesh.
    pub edges: [EdgeIndex; 2],
}

pub(crate) fn mesh_of(arr: &Arrangement, s: &Sub) -> usize {
    arr.faces[s.face as usize].mesh as usize
}

/// Union-find over sub-triangles of one mesh across edges not present in `other`.
fn union_non_shared(
    mine: &EdgeIndex,
    other: &EdgeIndex,
    on: &[Option<bool>],
    base: usize,
    len: usize,
) -> UnionFind {
    let mut uf = UnionFind::new(len);
    let my_keys = &mine.keys;
    let other_keys = &other.keys;
    let mut j = 0usize;
    for i in 0..my_keys.len() {
        let k = my_keys[i];
        while j < other_keys.len() && other_keys[j] < k {
            j += 1;
        }
        if j < other_keys.len() && other_keys[j] == k {
            continue;
        }
        let start = mine.offsets[i] as usize;
        let end = mine.offsets[i + 1] as usize;
        let run = &mine.subs[start..end];
        let mut first: Option<u32> = None;
        for &s in run {
            if on[s as usize].is_some() {
                continue;
            }
            let local = (s as usize - base) as u32;
            match first {
                None => first = Some(local),
                Some(f) => {
                    uf.union(f, local);
                }
            }
        }
    }
    uf
}

pub(crate) fn patches(arr: &Arrangement) -> Patches {
    let n_subs = arr.subs.len();
    let n0 = arr.subs.partition_point(|s| mesh_of(arr, s) == 0);
    let n1 = n_subs - n0;
    let (on, (e0, e1)) = rayon::join(
        || {
            arr.subs
                .par_iter()
                .map(|s| arr.on_other(s))
                .collect::<Vec<_>>()
        },
        || {
            rayon::join(
                || EdgeIndex::from_subs(&arr.subs[..n0], 0),
                || EdgeIndex::from_subs(&arr.subs[n0..], n0 as u32),
            )
        },
    );
    let (mut uf0, mut uf1) = rayon::join(
        || union_non_shared(&e0, &e1, &on, 0, n0),
        || union_non_shared(&e1, &e0, &on, n0, n1),
    );
    let mut of = vec![u32::MAX; n_subs];
    let mut root_to_patch0 = vec![u32::MAX; n0];
    let mut root_to_patch1 = vec![u32::MAX; n1];
    let mut members: Vec<Vec<u32>> = vec![];
    for s in 0..n0 {
        if on[s].is_some() {
            continue;
        }
        let r = uf0.find(s as u32) as usize;
        let pid = if root_to_patch0[r] == u32::MAX {
            let id = members.len() as u32;
            root_to_patch0[r] = id;
            members.push(vec![]);
            id
        } else {
            root_to_patch0[r]
        };
        of[s] = pid;
        members[pid as usize].push(s as u32);
    }
    for s in 0..n1 {
        let gs = n0 + s;
        if on[gs].is_some() {
            continue;
        }
        let r = uf1.find(s as u32) as usize;
        let pid = if root_to_patch1[r] == u32::MAX {
            let id = members.len() as u32;
            root_to_patch1[r] = id;
            members.push(vec![]);
            id
        } else {
            root_to_patch1[r]
        };
        of[gs] = pid;
        members[pid as usize].push(gs as u32);
    }
    Patches {
        of,
        members,
        on,
        edges: [e0, e1],
    }
}

/// A point strictly inside a patch, with the axis along which its other two
/// coordinates are explicit `f64` values.
pub(crate) struct Sample {
    pub p: Pt,
    pub axis: usize,
    /// The explicit coordinates of `p` on the kept axes of `axis`.
    pub uv: [f64; 2],
}

impl Sample {
    pub(crate) fn explicit(p: [f64; 3]) -> Sample {
        Sample {
            p: Pt::E(p),
            axis: 2,
            uv: [p[0], p[1]],
        }
    }
}

fn vertex_sample(arr: &Arrangement, members: &[u32]) -> Option<Sample> {
    let n_input = arr.n_vert[0] + arr.n_vert[1];
    members.iter().find_map(|&s| {
        arr.subs[s as usize]
            .v
            .iter()
            .find(|&&v| (v as usize) < n_input && !arr.touched[v as usize])
            .map(|&v| Sample::explicit(arr.pts[v as usize].explicit().expect("input vertex")))
    })
}

/// Side of the other mesh's surface holding sub-triangle `s` next to its
/// edge `e`, which lies on that surface: `Some(true)` for the side the
/// normals point to, `None` when `s` is coplanar with the faces at `e`.
fn wedge_side(arr: &Arrangement, p: &Patches, other: usize, s: u32, e: (u32, u32)) -> Option<bool> {
    let w = *arr.subs[s as usize]
        .v
        .iter()
        .find(|&&v| v != e.0 && v != e.1)
        .expect("edge of the sub-triangle");
    let w = &arr.pts[w as usize];
    let mut faces: Vec<u32> = p.edges[other]
        .get(e)
        .expect("shared edge")
        .iter()
        .map(|&t| arr.subs[t as usize].face)
        .collect();
    sort_dedup(&mut faces);
    let side = |f: u32| hp::side(w, arr.plane(f as usize));
    let decided = |s: Sign| (s != Sign::Zero).then_some(s == Sign::Positive);
    match faces[..] {
        [g] => decided(side(g)),
        [g1, g2] => {
            let c1 = arr.faces[g1 as usize].v;
            let far = arr.faces[g2 as usize]
                .v
                .iter()
                .position(|v| !c1.contains(v))
                .expect("faces sharing an edge");
            let far = Pt::E(arr.faces[g2 as usize].c[far]);
            let (s1, s2) = (side(g1), side(g2));
            match hp::side(&far, arr.plane(g1 as usize)) {
                Sign::Positive => Some(s1 == Sign::Positive && s2 == Sign::Positive),
                Sign::Negative => Some(!(s1 == Sign::Negative && s2 == Sign::Negative)),
                Sign::Zero => decided(s1),
            }
        }
        _ => None,
    }
}

/// Side of the other mesh's surface holding a patch, from the first edge of
/// the patch on that surface where the exact side test of the opposite
/// vertex is decisive: `Some(true)` for the side the normals point to.
pub(crate) fn curve_side(arr: &Arrangement, p: &Patches, members: &[u32]) -> Option<bool> {
    let other = 1 - mesh_of(arr, &arr.subs[members[0] as usize]);
    members.iter().find_map(|&s| {
        let v = arr.subs[s as usize].v;
        (0..3)
            .map(|k| ekey(v[k], v[(k + 1) % 3]))
            .filter(|e| p.edges[other].contains_key(*e))
            .find_map(|e| wedge_side(arr, p, other, s, e))
    })
}

/// Exact containment of a patch in the closed mesh `target`: from an input
/// vertex off `target`, else from a neighbour across an intersection edge,
/// else from an `f64` point strictly inside the patch.
pub(crate) fn patch_inside(
    arr: &Arrangement,
    p: &Patches,
    members: &[u32],
    target: &Target<'_>,
) -> Result<bool> {
    if let Some(s) = vertex_sample(arr, members) {
        return target.inside(&s);
    }
    if let Some(above) = curve_side(arr, p, members) {
        return Ok(!above);
    }
    target.inside(&sample(arr, members)?)
}

/// Prefers an input vertex that does not lie on the other mesh, else a point
/// strictly inside one of the patch's sub-triangles, largest first.
pub(crate) fn sample(arr: &Arrangement, members: &[u32]) -> Result<Sample> {
    if let Some(s) = vertex_sample(arr, members) {
        return Ok(s);
    }
    let mut order: Vec<(f64, u32)> = members
        .iter()
        .map(|&s| {
            let sub = &arr.subs[s as usize];
            let drop = arr.faces[sub.face as usize].drop;
            let (i, j) = kept_axes(drop);
            let q = sub.v.map(|v| {
                let a = arr.pts[v as usize].approx();
                [a[i], a[j]]
            });
            (orient2d(q[0], q[1], q[2]).abs(), s)
        })
        .collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    const WEIGHTS: [[f64; 3]; 5] = [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.5, 0.25, 0.25],
        [0.25, 0.5, 0.25],
        [0.25, 0.25, 0.5],
        [0.6, 0.2, 0.2],
    ];
    for (_, s) in order {
        let sub = &arr.subs[s as usize];
        let face = &arr.faces[sub.face as usize];
        let drop = face.drop;
        let (i, j) = kept_axes(drop);
        let q = sub.v.map(|v| &arr.pts[v as usize]);
        let a = q.map(Pt::approx);
        let orient = hp::orient2d(q[0], q[1], q[2], drop);
        for w in WEIGHTS {
            let u = w[0] * a[0][i] + w[1] * a[1][i] + w[2] * a[2][i];
            let v = w[0] * a[0][j] + w[1] * a[1][j] + w[2] * a[2][j];
            if !u.is_finite() || !v.is_finite() {
                continue;
            }
            let mut flat = [0.0; 3];
            flat[i] = u;
            flat[j] = v;
            let f = Pt::E(flat);
            if (0..3).all(|k| hp::orient2d(q[k], q[(k + 1) % 3], &f, drop) == orient) {
                return Ok(Sample {
                    p: Pt::on_plane(arr.plane(sub.face as usize), drop, u, v),
                    axis: drop,
                    uv: [u, v],
                });
            }
        }
    }
    Err(Error::kernel(
        "no f64 point lies strictly inside a patch; it is thinner than f64 resolution",
    ))
}

/// Triangles of one mesh borrowing its box hierarchy from the arrangement,
/// for exact ray queries.
pub(crate) struct Target<'a> {
    arr: &'a Arrangement,
    face_offset: usize,
    bvh: &'a Bvh,
}

pub(crate) struct Hit {
    pub face: u32,
    /// Sign of the face normal's component along the ray axis.
    pub facing: Sign,
}

impl<'a> Target<'a> {
    pub(crate) fn from_mesh(arr: &'a Arrangement, mesh: u8) -> Target<'a> {
        let face_offset = if mesh == 0 { 0 } else { arr.n_face[0] };
        Target {
            arr,
            face_offset,
            bvh: &arr.bvhs[mesh as usize],
        }
    }

    /// Faces crossed by the rays `+axis` (first list) and `-axis` (second)
    /// from `p`, with `p` perturbed symbolically in the plane of the other two
    /// axes so that no ray meets an edge or a vertex. `p` must have explicit
    /// coordinates on those two axes and must not lie on any face.
    pub(crate) fn crossings(&self, s: &Sample) -> Result<(Vec<Hit>, Vec<Hit>)> {
        let (p, axis) = (&s.p, s.axis);
        let (i, j) = kept_axes(axis);
        let [pi, pj] = s.uv;
        let (mut min, mut max) = ([-f64::MAX; 3], [f64::MAX; 3]);
        (min[i], max[i], min[j], max[j]) = (pi, pi, pj, pj);
        let mut cand = vec![];
        self.bvh.query(&Aabb { min, max }, |f| cand.push(f));
        cand.sort_unstable();
        let (mut up, mut down) = (vec![], vec![]);
        for f in cand {
            let gf = self.face_offset + f as usize;
            let c = self.arr.faces[gf].c;
            let plan = c.map(|v| [v[i], v[j]]);
            let sg = Sign::of(orient2d(plan[0], plan[1], plan[2]));
            if sg == Sign::Zero
                || (0..3).any(|e| perturbed_orient(plan[e], plan[(e + 1) % 3], [pi, pj]) != sg)
            {
                continue;
            }
            let side = match p {
                Pt::E(q) => side_of_plane(*q, c[0], c[1], c[2]),
                Pt::H(_) => hp::side(p, self.arr.plane(gf)),
            };
            let hit = Hit {
                face: f,
                facing: sg,
            };
            if side == sg.flip() {
                up.push(hit);
            } else if side == sg {
                down.push(hit);
            } else {
                return Err(Error::kernel("classification point lies on the other mesh"));
            }
        }
        Ok((up, down))
    }

    /// Exact containment of a point off the surface of a closed mesh.
    pub(crate) fn inside(&self, s: &Sample) -> Result<bool> {
        let (p, axis) = (&s.p, s.axis);
        let (i, j) = kept_axes(axis);
        let [pi, pj] = s.uv;
        let mut up_count = 0usize;
        let mut on_mesh = false;
        let visit = |f: u32| -> ControlFlow<()> {
            let gf = self.face_offset + f as usize;
            let c = self.arr.faces[gf].c;
            let plan = c.map(|v| [v[i], v[j]]);
            let sg = Sign::of(orient2d(plan[0], plan[1], plan[2]));
            if sg == Sign::Zero
                || (0..3).any(|e| perturbed_orient(plan[e], plan[(e + 1) % 3], [pi, pj]) != sg)
            {
                return ControlFlow::Continue(());
            }
            let side = match p {
                Pt::E(q) => side_of_plane(*q, c[0], c[1], c[2]),
                Pt::H(_) => hp::side(p, self.arr.plane(gf)),
            };
            if side == sg.flip() {
                up_count += 1;
            } else if side == Sign::Zero {
                on_mesh = true;
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        };
        if axis == 2
            && let Pt::E(q) = *p
        {
            let _ = self.bvh.ray_pos_z_until(q, visit);
        } else {
            let (mut min, mut max) = ([-f64::MAX; 3], [f64::MAX; 3]);
            (min[i], max[i], min[j], max[j]) = (pi, pi, pj, pj);
            let _ = self.bvh.query_until(&Aabb { min, max }, visit);
        }
        if on_mesh {
            return Err(Error::kernel("classification point lies on the other mesh"));
        }
        Ok(up_count % 2 == 1)
    }

    /// The nearest crossed face along `+axis` (`up`) or `-axis`.
    pub(crate) fn nearest(&self, s: &Sample, hits: &[Hit], up: bool) -> Option<usize> {
        let at: Vec<Pt> = hits
            .iter()
            .map(|h| {
                Pt::on_plane(
                    self.arr.plane(self.face_offset + h.face as usize),
                    s.axis,
                    s.uv[0],
                    s.uv[1],
                )
            })
            .collect();
        (0..hits.len()).reduce(|best, k| {
            let o = hp::cmp_axis(&at[k], &at[best], s.axis);
            let closer = if up { o.is_lt() } else { o.is_gt() };
            if closer { k } else { best }
        })
    }
}

/// Labels every sub-triangle against the other mesh, which must be closed.
pub(crate) fn solid_status(arr: &Arrangement, p: &Patches) -> Result<Vec<Status>> {
    let targets = [0u8, 1].map(|m| Target::from_mesh(arr, m));
    let labels: Vec<Result<bool>> = p
        .members
        .par_iter()
        .map(|members| {
            let m = mesh_of(arr, &arr.subs[members[0] as usize]);
            patch_inside(arr, p, members, &targets[1 - m])
        })
        .collect();
    let labels: Vec<bool> = labels.into_iter().collect::<Result<_>>()?;
    Ok((0..arr.subs.len())
        .map(|s| match p.on[s] {
            Some(true) => Status::OnSame,
            Some(false) => Status::OnOpp,
            None => {
                if labels[p.of[s] as usize] {
                    Status::In
                } else {
                    Status::Out
                }
            }
        })
        .collect())
}
