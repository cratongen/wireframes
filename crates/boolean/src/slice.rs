use std::cmp::Ordering;

use rayon::prelude::*;
use wireframes_core::predicates::{Sign, orient2d_axis};
use wireframes_core::topology::Shells;
use wireframes_core::{Column, ColumnData, EdgeMap, Error, Mesh, Polylines, Result, Table, vec3};

use crate::hp::{self, Pt};
use crate::ops::{BooleanOptions, Op, boolean, is_closed_result, solid_result_validated};
use crate::round::{self, Draft, RoundingReport};
use crate::triangulate::{PtGeom, cdt, even_odd};
use crate::util::{FxHashMap, FxHashSet, UnionFind, ekey, sort_dedup};

/// A section point: an input vertex on the plane, or the exact crossing of an
/// edge whose endpoints lie strictly on opposite sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key {
    V(u32),
    E(u32, u32),
}

/// The plane `(p - origin) . normal = 0`, perturbed toward its negative side
/// so that a vertex on the plane counts as positive.
struct Section {
    negative: Vec<bool>,
    on: Vec<bool>,
    keys: Vec<Key>,
    index: FxHashMap<Key, u32>,
    /// Per face crossed, the directed segment (inside on its left seen from
    /// the normal side when the face is outward) and the face.
    segs: Vec<(u32, u32, u32)>,
}

impl Section {
    fn intern(&mut self, k: Key) -> u32 {
        let n = self.keys.len() as u32;
        *self.index.entry(k).or_insert_with(|| {
            self.keys.push(k);
            n
        })
    }
}

fn check_plane(origin: [f64; 3], normal: [f64; 3]) -> Result<()> {
    if origin.iter().chain(&normal).any(|x| !x.is_finite()) {
        return Err(Error::invalid("origin and normal must be finite"));
    }
    if normal.iter().all(|x| *x == 0.0) {
        return Err(Error::invalid("normal must be nonzero"));
    }
    Ok(())
}

/// Conservative `[lo, hi]` interval containing exact `(p - origin) . normal`.
#[inline]
fn project_point(p: [f64; 3], origin: [f64; 3], normal: [f64; 3]) -> (f64, f64) {
    let t0 = (p[0] - origin[0]) * normal[0];
    let t1 = (p[1] - origin[1]) * normal[1];
    let t2 = (p[2] - origin[2]) * normal[2];
    let s = (t0 + t1) + t2;
    let abs_sum = (t0.abs() + t1.abs()) + t2.abs();
    let err = (8.0 * f64::EPSILON) * abs_sum + 8.0 * f64::MIN_POSITIVE;
    let lo = s - err;
    let hi = s + err;
    if lo.is_finite() && hi.is_finite() {
        (lo, hi)
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn project_chunk_avx2(
    verts: &[[f64; 3]],
    origin: [f64; 3],
    normal: [f64; 3],
    lo_out: &mut [f64],
    hi_out: &mut [f64],
) {
    use std::arch::x86_64::*;

    let ox = _mm256_set1_pd(origin[0]);
    let oy = _mm256_set1_pd(origin[1]);
    let oz = _mm256_set1_pd(origin[2]);
    let nx = _mm256_set1_pd(normal[0]);
    let ny = _mm256_set1_pd(normal[1]);
    let nz = _mm256_set1_pd(normal[2]);
    let sign_mask = _mm256_set1_pd(-0.0);
    let eps8 = _mm256_set1_pd(8.0 * f64::EPSILON);
    let min_pos8 = _mm256_set1_pd(8.0 * f64::MIN_POSITIVE);
    let zero = _mm256_setzero_pd();

    let mut i = 0usize;
    let n = verts.len();
    while i + 4 <= n {
        let p0 = verts[i];
        let p1 = verts[i + 1];
        let p2 = verts[i + 2];
        let p3 = verts[i + 3];

        let px = _mm256_set_pd(p3[0], p2[0], p1[0], p0[0]);
        let py = _mm256_set_pd(p3[1], p2[1], p1[1], p0[1]);
        let pz = _mm256_set_pd(p3[2], p2[2], p1[2], p0[2]);

        let dx = _mm256_sub_pd(px, ox);
        let dy = _mm256_sub_pd(py, oy);
        let dz = _mm256_sub_pd(pz, oz);

        let t0 = _mm256_mul_pd(dx, nx);
        let t1 = _mm256_mul_pd(dy, ny);
        let t2 = _mm256_mul_pd(dz, nz);

        let s = _mm256_add_pd(_mm256_add_pd(t0, t1), t2);
        let a0 = _mm256_andnot_pd(sign_mask, t0);
        let a1 = _mm256_andnot_pd(sign_mask, t1);
        let a2 = _mm256_andnot_pd(sign_mask, t2);
        let abs_sum = _mm256_add_pd(_mm256_add_pd(a0, a1), a2);
        let err = _mm256_fmadd_pd(eps8, abs_sum, min_pos8);

        let lo = _mm256_sub_pd(s, err);
        let hi = _mm256_add_pd(s, err);

        // SAFETY: `i + 4 <= n` and `lo_out.len() == hi_out.len() == n`.
        unsafe {
            _mm256_storeu_pd(lo_out.as_mut_ptr().add(i), lo);
            _mm256_storeu_pd(hi_out.as_mut_ptr().add(i), hi);
        }

        let fin = _mm256_add_pd(_mm256_sub_pd(lo, lo), _mm256_sub_pd(hi, hi));
        let mask = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(fin, zero));
        if mask != 0b1111 {
            for lane in 0..4 {
                if (mask & (1 << lane)) == 0 {
                    lo_out[i + lane] = f64::NEG_INFINITY;
                    hi_out[i + lane] = f64::INFINITY;
                }
            }
        }
        i += 4;
    }
    while i < n {
        let (lo, hi) = project_point(verts[i], origin, normal);
        lo_out[i] = lo;
        hi_out[i] = hi;
        i += 1;
    }
}

/// Computes conservative `[lo[v], hi[v]]` bounds containing exact
/// `(verts[v] - origin) . normal` for every vertex in parallel.
fn project_vertices(
    verts: &[[f64; 3]],
    origin: [f64; 3],
    normal: [f64; 3],
) -> (Vec<f64>, Vec<f64>) {
    let n = verts.len();
    let mut lo = vec![0.0f64; n];
    let mut hi = vec![0.0f64; n];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    const CHUNK: usize = 4096;
    verts
        .par_chunks(CHUNK)
        .zip(lo.par_chunks_mut(CHUNK))
        .zip(hi.par_chunks_mut(CHUNK))
        .for_each(|((vc, lc), hc)| {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2+FMA checked above; slices have equal lengths.
                unsafe { project_chunk_avx2(vc, origin, normal, lc, hc) };
                return;
            }
            for ((&p, l), h) in vc.iter().zip(lc.iter_mut()).zip(hc.iter_mut()) {
                let (lv, hv) = project_point(p, origin, normal);
                *l = lv;
                *h = hv;
            }
        });
    (lo, hi)
}

fn crossing_key(negative: &[bool], on: &[bool], u: u32, v: u32) -> Key {
    let p = if negative[u as usize] { v } else { u };
    if on[p as usize] {
        Key::V(p)
    } else {
        let (a, b) = ekey(u, v);
        Key::E(a, b)
    }
}

fn section(mesh: &Mesh, origin: [f64; 3], normal: [f64; 3]) -> Section {
    let verts = mesh.vertices();
    let (v_lo, v_hi) = project_vertices(verts, origin, normal);
    let mut negative = vec![false; verts.len()];
    let mut on = vec![false; verts.len()];
    const CHUNK: usize = 4096;
    verts
        .par_chunks(CHUNK)
        .zip(v_lo.par_chunks(CHUNK))
        .zip(v_hi.par_chunks(CHUNK))
        .zip(negative.par_chunks_mut(CHUNK))
        .zip(on.par_chunks_mut(CHUNK))
        .for_each(|((((vc, lc), hc), nc), oc)| {
            for i in 0..vc.len() {
                if hc[i] < 0.0 {
                    nc[i] = true;
                } else if lc[i] > 0.0 {
                    // positive: negative=false, on=false
                } else {
                    match hp::plane_side(vc[i], origin, normal) {
                        Sign::Negative => nc[i] = true,
                        Sign::Zero => oc[i] = true,
                        Sign::Positive => {}
                    }
                }
            }
        });
    let mut sec = Section {
        negative,
        on,
        keys: vec![],
        index: FxHashMap::default(),
        segs: vec![],
    };
    for (f, t) in mesh.triangles().iter().enumerate() {
        let neg = t.map(|v| sec.negative[v as usize]);
        if neg.iter().all(|&x| x) || neg.iter().all(|&x| !x) {
            continue;
        }
        let mut into = None;
        let mut out = None;
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            match (neg[k], neg[(k + 1) % 3]) {
                (false, true) => into = Some(crossing_key(&sec.negative, &sec.on, a, b)),
                (true, false) => out = Some(crossing_key(&sec.negative, &sec.on, a, b)),
                _ => {}
            }
        }
        let (i, o) = (into.expect("mixed face"), out.expect("mixed face"));
        if i == o {
            continue;
        }
        let (a, b) = (sec.intern(i), sec.intern(o));
        sec.segs.push((a, b, f as u32));
    }
    sec
}

fn key_point(mesh: &Mesh, k: Key, origin: [f64; 3], normal: [f64; 3]) -> Pt {
    match k {
        Key::V(v) => Pt::E(mesh.vertices()[v as usize]),
        Key::E(u, v) => Pt::plane_cross(
            mesh.vertices()[u as usize],
            mesh.vertices()[v as usize],
            origin,
            normal,
        ),
    }
}

fn dominant(normal: [f64; 3]) -> usize {
    (0..3)
        .max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()).then(b.cmp(&a)))
        .expect("three axes")
}

/// For each section point, the representative of the points at the same exact
/// position, compared in the projection along `drop` (all lie on the plane, and
/// `drop` is the dominant axis of its normal): one that is an input vertex
/// (`snap`) when there is one, else the smallest index. They are one cap point
/// because the cap is triangulated in that projection.
fn coincident(pts: &[Pt], snap: &[Option<u32>], drop: usize) -> Vec<u32> {
    let edge = |a: u32| snap[a as usize].is_none();
    let mut order: Vec<u32> = (0..pts.len() as u32).collect();
    order.sort_by(|&a, &b| {
        hp::cmp_proj(&pts[a as usize], &pts[b as usize], drop)
            .then(edge(a).cmp(&edge(b)))
            .then(a.cmp(&b))
    });
    let mut same: Vec<u32> = (0..pts.len() as u32).collect();
    for w in order.windows(2) {
        if hp::cmp_proj(&pts[w[0] as usize], &pts[w[1] as usize], drop) == Ordering::Equal {
            same[w[1] as usize] = same[w[0] as usize];
        }
    }
    same
}

/// Shell label of each face of `list`, the faces joined as [`Shells`] joins
/// them, and per corner the umbrella of faces about its point that it belongs
/// to, as `3 f + corner` of the umbrella's first corner.
fn shells_of(
    list: &[([u32; 3], Option<u32>)],
    coords: &dyn Fn(u32) -> [f64; 3],
) -> Result<(Vec<u32>, Vec<u32>)> {
    let mut ids: Vec<u32> = list.iter().flat_map(|(t, _)| *t).collect();
    sort_dedup(&mut ids);
    let at = |g: u32| ids.binary_search(&g).expect("listed") as u32;
    let m = Mesh::new(
        ids.iter().map(|&g| coords(g)).collect(),
        list.iter().map(|(t, _)| t.map(at)).collect(),
    )?;
    let edges = EdgeMap::new(&m, None);
    let shells = Shells::new(&m, &edges);
    let tris = m.triangles();
    let mut parent = UnionFind::new(3 * tris.len());
    let corner = |f: u32, i: u32| {
        3 * f
            + tris[f as usize]
                .iter()
                .position(|&x| x == i)
                .expect("corner of the face") as u32
    };
    for id in 0..edges.edges.len() as u32 {
        for [f, g] in shells.links(&edges, id) {
            for i in edges.edges[id as usize] {
                parent.union(corner(f, i), corner(g, i));
            }
        }
    }
    let umbrella = (0..3 * tris.len() as u32).map(|c| parent.find(c)).collect();
    Ok((shells.of, umbrella))
}

/// Part `side` (0 negative, 1 positive) of the solid `mesh` as a boolean with
/// a box whose face lies exactly on the plane, which needs a coordinate
/// plane: `normal` with one nonzero component `k`, so the face is
/// `x_k = origin[k]`, an `f64`. `None` for any other plane, a plane outside
/// the box about the mesh, or a boolean the rounding does not certify.
fn boxed(
    mesh: &Mesh,
    origin: [f64; 3],
    normal: [f64; 3],
    side: usize,
) -> Result<Option<(Mesh, RoundingReport)>> {
    let axes: Vec<usize> = (0..3).filter(|&k| normal[k] != 0.0).collect();
    let &[k] = &axes[..] else {
        return Ok(None);
    };
    let Some(b) = mesh.bounds() else {
        return Ok(None);
    };
    let margin = (0..3).map(|j| b.max[j] - b.min[j]).fold(1.0, f64::max);
    let (mut lo, mut hi) = (b.min.map(|x| x - margin), b.max.map(|x| x + margin));
    if !(lo[k] < origin[k] && origin[k] < hi[k]) || !mesh.validate(0.0)?.summary.is_solid() {
        return Ok(None);
    }
    if normal[k] > 0.0 {
        hi[k] = origin[k];
    } else {
        lo[k] = origin[k];
    }
    let half = wireframes_core::fixtures::box_mesh(lo, hi).with_meta_from(mesh);
    let op = if side == 0 {
        Op::Intersection
    } else {
        Op::Difference
    };
    match boolean(mesh, &half, op, &BooleanOptions::default()) {
        Ok(r) => Ok(Some((r.mesh, r.rounding))),
        Err(Error::Kernel { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `(negative, positive)`; points on the plane go to positive.
/// Closed meshes are capped with a triangulation of the section; cap faces
/// have null attributes. Faces lying in the plane go to the positive side,
/// except faces of a closed mesh whose normal points along `normal`: those
/// bound material on the negative side only, so they go to the negative
/// side and are cut out of the cap.
pub fn split_by_plane(mesh: &Mesh, origin: [f64; 3], normal: [f64; 3]) -> Result<(Mesh, Mesh)> {
    split_by_plane_report(mesh, origin, normal).map(|(lo, hi, _)| (lo, hi))
}

/// [`split_by_plane`] with what rounding each part to `f64` did.
pub fn split_by_plane_report(
    mesh: &Mesh,
    origin: [f64; 3],
    normal: [f64; 3],
) -> Result<(Mesh, Mesh, [RoundingReport; 2])> {
    check_plane(origin, normal)?;
    let normal = hp::unit_scale(normal);
    let mut sec = section(mesh, origin, normal);
    let drop = dominant(normal);
    let closed = mesh.is_closed();
    let roof: Vec<bool> = mesh
        .triangles()
        .iter()
        .enumerate()
        .map(|(f, t)| {
            let c = mesh.corners(f as u32);
            closed
                && t.iter().all(|&v| sec.on[v as usize])
                && Sign::of(orient2d_axis(c[0], c[1], c[2], drop)) == Sign::of(normal[drop])
        })
        .collect();
    let mut cap_segs: Vec<[u32; 2]> = sec.segs.iter().map(|s| [s.0, s.1]).collect();
    for (t, _) in mesh.triangles().iter().zip(&roof).filter(|(_, r)| **r) {
        for k in 0..3 {
            cap_segs.push([sec.intern(Key::V(t[k])), sec.intern(Key::V(t[(k + 1) % 3]))]);
        }
    }
    let mut touch_segs: Vec<[u32; 2]> = vec![];
    if closed {
        let nv = mesh.n_vertices();
        let (mut below, mut above, mut flat) = (vec![false; nv], vec![false; nv], vec![false; nv]);
        for t in mesh.triangles() {
            let all_on = t.iter().all(|&v| sec.on[v as usize]);
            for &v in t {
                flat[v as usize] |= all_on;
                for &w in t {
                    below[v as usize] |= sec.negative[w as usize];
                    above[v as usize] |= !sec.negative[w as usize] && !sec.on[w as usize];
                }
            }
        }
        let touch: Vec<bool> = (0..nv)
            .map(|v| sec.on[v] && !flat[v] && !(below[v] && above[v]))
            .collect();
        for v in 0..mesh.n_vertices() as u32 {
            if touch[v as usize] {
                sec.intern(Key::V(v));
            }
        }
        for t in mesh.triangles() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if a < b && touch[a as usize] && touch[b as usize] {
                    touch_segs.push([sec.intern(Key::V(a)), sec.intern(Key::V(b))]);
                }
            }
        }
    }
    let pts: Vec<Pt> = sec
        .keys
        .par_iter()
        .map(|&k| key_point(mesh, k, origin, normal))
        .collect();
    let snap: Vec<Option<u32>> = sec
        .keys
        .iter()
        .map(|&k| match k {
            Key::V(v) => Some(v),
            Key::E(..) => None,
        })
        .collect();
    let same = if closed {
        coincident(&pts, &snap, drop)
    } else {
        (0..pts.len() as u32).collect()
    };
    for s in cap_segs.iter_mut() {
        *s = s.map(|i| same[i as usize]);
    }
    cap_segs.retain(|s| s[0] != s[1]);
    let mut count: FxHashMap<(u32, u32), usize> = FxHashMap::default();
    for s in &cap_segs {
        *count.entry(ekey(s[0], s[1])).or_default() += 1;
    }
    cap_segs.retain(|s| count[&ekey(s[0], s[1])] % 2 == 1);
    cap_segs.sort_unstable_by_key(|s| ekey(s[0], s[1]));
    cap_segs.dedup_by_key(|s| ekey(s[0], s[1]));
    let nv = mesh.n_vertices() as u32;
    let own = |i: u32| snap[i as usize].unwrap_or(nv + i);
    let gid = |k: Key| own(same[sec.index[&k] as usize]);
    let mut vmap: Vec<u32> = (0..nv).collect();
    for (i, k) in sec.keys.iter().enumerate() {
        if let Key::V(v) = *k {
            vmap[v as usize] = own(same[i]);
        }
    }
    let merged: FxHashSet<u32> = (0..pts.len() as u32)
        .filter(|&i| same[i as usize] != i)
        .flat_map(|i| [own(i), own(same[i as usize])])
        .map(|g| if g < nv { vmap[g as usize] } else { g })
        .collect();
    let mut faces: [Vec<([u32; 3], Option<u32>)>; 2] = [vec![], vec![]];
    for (f, input) in mesh.triangles().iter().enumerate() {
        let neg = input.map(|v| sec.negative[v as usize]);
        let t = &input.map(|v| vmap[v as usize]);
        if roof[f] {
            faces[0].push((*t, Some(f as u32)));
            continue;
        }
        if neg.iter().all(|&x| x) || neg.iter().all(|&x| !x) {
            faces[usize::from(!neg[0])].push((*t, Some(f as u32)));
            continue;
        }
        let mut poly: [Vec<u32>; 2] = [vec![], vec![]];
        for k in 0..3 {
            poly[usize::from(!neg[k])].push(t[k]);
            if neg[k] != neg[(k + 1) % 3] {
                let x = match crossing_key(&sec.negative, &sec.on, input[k], input[(k + 1) % 3]) {
                    Key::V(v) => vmap[v as usize],
                    e => gid(e),
                };
                poly[0].push(x);
                poly[1].push(x);
            }
        }
        for (side, mut p) in poly.into_iter().enumerate() {
            p.dedup();
            while p.len() > 1 && p[0] == p[p.len() - 1] {
                p.pop();
            }
            for i in 1..p.len().saturating_sub(1) {
                faces[side].push(([p[0], p[i], p[i + 1]], Some(f as u32)));
            }
        }
    }
    if closed && !cap_segs.is_empty() {
        let reps: Vec<u32> = (0..pts.len() as u32)
            .filter(|&i| same[i as usize] == i)
            .collect();
        let local: FxHashMap<u32, u32> = reps
            .iter()
            .enumerate()
            .map(|(k, &i)| (i, k as u32))
            .collect();
        let upts: Vec<Pt> = reps.iter().map(|&i| pts[i as usize].clone()).collect();
        let edge = |s: &[u32; 2]| {
            let s = s.map(|i| local[&same[i as usize]]);
            ekey(s[0], s[1])
        };
        let parity: FxHashSet<(u32, u32)> = cap_segs.iter().map(edge).collect();
        let mut touching: Vec<(u32, u32)> = touch_segs
            .iter()
            .map(edge)
            .filter(|e| e.0 != e.1 && !parity.contains(e))
            .collect();
        sort_dedup(&mut touching);
        let usegs: Vec<[u32; 2]> = cap_segs
            .iter()
            .map(|s| s.map(|i| local[&i]))
            .chain(touching.iter().map(|e| [e.0, e.1]))
            .collect();
        let mut c = cdt(
            &PtGeom {
                pts: &upts,
                ids: None,
                drop,
            },
            upts.len() as u32,
            &usegs,
        )
        .map_err(|e| match e {
            Error::Kernel { .. } => e,
            e => Error::invalid(format!("cannot cap the section: {e}")),
        })?;
        for e in &touching {
            c.constrained.remove(e);
        }
        let up = Sign::of(normal[drop]) == Sign::Positive;
        for t in even_odd(&c) {
            let g = t.map(|i| own(reps[i as usize]));
            let g = g.map(|x| if x < nv { vmap[x as usize] } else { x });
            let (n, p) = if up {
                (g, [g[0], g[2], g[1]])
            } else {
                ([g[0], g[2], g[1]], g)
            };
            faces[0].push((n, None));
            faces[1].push((p, None));
        }
    }
    let rounded: Vec<[f64; 3]> = pts.par_iter().map(Pt::to_f64).collect();
    let coords = |id: u32| {
        if id < nv {
            mesh.vertices()[id as usize]
        } else {
            rounded[(id - nv) as usize]
        }
    };
    let face_normal: Vec<[f64; 3]> = mesh
        .triangles()
        .par_iter()
        .map(|t| hp::face_normal_f64(t.map(|i| mesh.vertices()[i as usize])))
        .collect();
    let build = |list: &[([u32; 3], Option<u32>)],
                 side: usize,
                 apart: bool|
     -> Result<(Mesh, RoundingReport, bool)> {
        let (shell, umbrella) = if merged.is_empty() && !apart {
            (vec![0; list.len()], vec![])
        } else {
            shells_of(list, &coords)?
        };
        let groups: Vec<Vec<u32>> = if apart {
            let n = shell.iter().copied().max().map_or(0, |m| m as usize + 1);
            let mut groups = vec![vec![]; n];
            for (f, &s) in shell.iter().enumerate() {
                groups[s as usize].push(f as u32);
            }
            groups
        } else {
            vec![(0..list.len() as u32).collect()]
        };
        let cap = if side == 0 {
            normal
        } else {
            normal.map(|x| -x)
        };
        let mut d = Draft::with_capacity(closed, list.len());
        d.shells = groups;
        let mut map: FxHashMap<(u32, u32), u32> =
            FxHashMap::with_capacity_and_hasher(list.len() / 2 + 4, Default::default());
        for (f, &(t, src)) in list.iter().enumerate() {
            let tri = [0, 1, 2].map(|k| {
                let id = t[k];
                let part = if apart {
                    umbrella[3 * f + k]
                } else if merged.contains(&id) {
                    shell[f]
                } else {
                    0
                };
                d.intern_vertex(&mut map, (id, part), id, || {
                    (coords(id), id < nv, (id < nv).then_some(id))
                })
            });
            d.triangles.push(tri);
            d.face_source.push(src.map_or((1, 0), |f| (0, f)));
            d.normal.push(src.map_or(cap, |f| face_normal[f as usize]));
        }
        let r = round::materialize(d, true)?;
        let frows: Vec<Option<u32>> = r
            .mesh
            .face_source
            .iter()
            .map(|&(m, f)| (m == 0).then_some(f))
            .collect();
        let m = Mesh::new(r.mesh.vertices, r.mesh.triangles)?.with_attributes(
            mesh.vertex_attributes().take_or_null(&r.mesh.vertex_rows),
            mesh.face_attributes().take_or_null(&frows),
        )?;
        Ok((m.with_meta_from(mesh), r.report, r.certified))
    };
    let solid =
        |m: &Mesh| -> Result<bool> { Ok(m.is_empty() || m.validate(0.0)?.summary.is_solid()) };
    let part = |side: usize| -> Result<(Mesh, RoundingReport, bool)> {
        let first = build(&faces[side], side, false)?;
        if !closed || first.2 {
            return Ok(first);
        }
        let again = build(&faces[side], side, true)?;
        if again.2 {
            return Ok(again);
        }
        if let Some((m, r)) = boxed(mesh, origin, normal, side)? {
            return Ok((m, r, true));
        }
        Ok(first)
    };
    let (p0, p1) = rayon::join(|| part(0), || part(1));
    let ((lo, rlo, clo), (hi, rhi, chi)) = (p0?, p1?);
    if closed && !(clo && chi) {
        if solid(mesh)? {
            return Ok((
                solid_result_validated(lo, clo, "the exact split")?,
                solid_result_validated(hi, chi, "the exact split")?,
                [rlo, rhi],
            ));
        }
        if !(is_closed_result(&lo)? && is_closed_result(&hi)?) {
            return Err(Error::kernel(
                "rounding the split to f64 left it open or non-manifold",
            ));
        }
    }
    Ok((lo, hi, [rlo, rhi]))
}

#[inline]
fn same_attr(ft: &Table, f: u32, g: u32) -> bool {
    if f == g || ft.num_columns() == 0 {
        return true;
    }
    let (fi, gi) = (f as usize, g as usize);
    ft.columns().iter().all(|col| {
        let vf = col.is_valid(fi);
        let vg = col.is_valid(gi);
        if vf != vg {
            return false;
        }
        if !vf {
            return true;
        }
        match &col.data {
            ColumnData::Float64(v) => {
                let (a, b) = (v[fi], v[gi]);
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
            }
            ColumnData::Int64(v) => v[fi] == v[gi],
            ColumnData::Bool(v) => v[fi] == v[gi],
            ColumnData::Utf8(v) => v[fi] == v[gi],
        }
    })
}

/// Section lines at each offset along `normal`; empty `offsets` means `[0.0]`.
/// The plane for offset `t` passes through `origin + t * normal / |normal|`
/// (rounded to f64 once); every side decision on that plane is exact.
pub fn slice_by_plane(
    mesh: &Mesh,
    origin: [f64; 3],
    normal: [f64; 3],
    offsets: &[f64],
) -> Result<Polylines> {
    check_plane(origin, normal)?;
    if mesh.face_attributes().column("offset").is_some() {
        return Err(Error::invalid(
            "mesh has a face column named offset, which slice_by_plane writes",
        ));
    }
    if offsets.iter().any(|x| !x.is_finite()) {
        return Err(Error::invalid("offsets must be finite"));
    }
    let offsets = if offsets.is_empty() {
        &[0.0][..]
    } else {
        offsets
    };
    let unit = hp::unit_scale(normal);
    let len = vec3::norm(unit);
    let ft = mesh.face_attributes();
    let verts = mesh.vertices();
    let tris = mesh.triangles();
    let k_planes = offsets.len();

    let (v_lo, v_hi) = project_vertices(verts, origin, unit);

    struct PlaneSlot {
        orig_idx: usize,
        o: [f64; 3],
        o_lo: f64,
        o_hi: f64,
    }
    let plane_info: Vec<PlaneSlot> = offsets
        .iter()
        .enumerate()
        .map(|(orig_idx, &t)| {
            let o = [0, 1, 2].map(|k| origin[k] + t * unit[k] / len);
            let (o_lo, o_hi) = project_point(o, origin, unit);
            PlaneSlot {
                orig_idx,
                o,
                o_lo,
                o_hi,
            }
        })
        .collect();

    let mut sorted_planes: Vec<(f64, f64, usize)> = Vec::with_capacity(k_planes);
    let mut always_planes: Vec<usize> = vec![];
    for p in &plane_info {
        if p.o_lo.is_finite() && p.o_hi.is_finite() {
            sorted_planes.push((p.o_lo, p.o_hi, p.orig_idx));
        } else {
            always_planes.push(p.orig_idx);
        }
    }
    sorted_planes.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
    let mut prefix_max_hi = Vec::with_capacity(sorted_planes.len());
    let mut run_max = f64::NEG_INFINITY;
    for &(_, o_hi, _) in &sorted_planes {
        if o_hi > run_max {
            run_max = o_hi;
        }
        prefix_max_hi.push(run_max);
    }

    const FACE_CHUNK: usize = 4096;
    let chunk_buckets: Vec<Vec<Vec<u32>>> = tris
        .par_chunks(FACE_CHUNK)
        .enumerate()
        .map(|(ci, chunk)| {
            let base = ci * FACE_CHUNK;
            let mut buckets: Vec<Vec<u32>> = vec![vec![]; k_planes];
            for (li, t) in chunk.iter().enumerate() {
                let f = (base + li) as u32;
                let (v0, v1, v2) = (t[0] as usize, t[1] as usize, t[2] as usize);
                let tri_lo = v_lo[v0].min(v_lo[v1]).min(v_lo[v2]);
                let tri_hi = v_hi[v0].max(v_hi[v1]).max(v_hi[v2]);
                if !tri_lo.is_finite() || !tri_hi.is_finite() {
                    for b in &mut buckets {
                        b.push(f);
                    }
                    continue;
                }
                let hi_idx = sorted_planes.partition_point(|p| p.0 <= tri_hi);
                let lo_idx = prefix_max_hi[..hi_idx].partition_point(|&mx| mx < tri_lo);
                for &(_, o_hi, orig_idx) in &sorted_planes[lo_idx..hi_idx] {
                    if o_hi >= tri_lo {
                        buckets[orig_idx].push(f);
                    }
                }
                for &orig_idx in &always_planes {
                    buckets[orig_idx].push(f);
                }
            }
            buckets
        })
        .collect();

    let plane_faces: Vec<Vec<u32>> = (0..k_planes)
        .into_par_iter()
        .map(|p| {
            let total: usize = chunk_buckets.iter().map(|cb| cb[p].len()).sum();
            let mut out = Vec::with_capacity(total);
            for cb in &chunk_buckets {
                out.extend_from_slice(&cb[p]);
            }
            out
        })
        .collect();

    let per_plane: Vec<(Vec<Vec<[f64; 3]>>, Vec<bool>, Vec<f64>, Vec<u32>)> = (0..k_planes)
        .into_par_iter()
        .map(|p| {
            let cand = &plane_faces[p];
            if cand.is_empty() {
                return (vec![], vec![], vec![], vec![]);
            }
            let t_off = offsets[p];
            let o = plane_info[p].o;
            let o_lo = plane_info[p].o_lo;
            let o_hi = plane_info[p].o_hi;
            let finite_plane = o_lo.is_finite() && o_hi.is_finite();

            // 0 = positive, 1 = negative, 2 = on
            let mut exact_cache: FxHashMap<u32, u8> = FxHashMap::default();
            let mut side_of = |v: u32| -> u8 {
                let vi = v as usize;
                if finite_plane {
                    if v_hi[vi] < o_lo {
                        return 1;
                    }
                    if v_lo[vi] > o_hi {
                        return 0;
                    }
                }
                *exact_cache
                    .entry(v)
                    .or_insert_with(|| match hp::plane_side(verts[vi], o, unit) {
                        Sign::Negative => 1,
                        Sign::Zero => 2,
                        Sign::Positive => 0,
                    })
            };

            let mut keys: Vec<Key> = Vec::with_capacity(cand.len());
            let mut index: FxHashMap<Key, u32> =
                FxHashMap::with_capacity_and_hasher(cand.len(), Default::default());
            let mut segs: Vec<(u32, u32, u32)> = Vec::with_capacity(cand.len());
            let mut intern = |k: Key| -> u32 {
                let n = keys.len() as u32;
                *index.entry(k).or_insert_with(|| {
                    keys.push(k);
                    n
                })
            };

            for &f in cand {
                let tri = tris[f as usize];
                let st = [side_of(tri[0]), side_of(tri[1]), side_of(tri[2])];
                let neg = [st[0] == 1, st[1] == 1, st[2] == 1];
                if (neg[0] && neg[1] && neg[2]) || (!neg[0] && !neg[1] && !neg[2]) {
                    continue;
                }
                let mut into = None;
                let mut out = None;
                for k in 0..3 {
                    let nk = (k + 1) % 3;
                    let (a, b) = (tri[k], tri[nk]);
                    match (neg[k], neg[nk]) {
                        (false, true) => {
                            let key = if st[k] == 2 {
                                Key::V(a)
                            } else {
                                let (u, v) = ekey(a, b);
                                Key::E(u, v)
                            };
                            into = Some(key);
                        }
                        (true, false) => {
                            let key = if st[nk] == 2 {
                                Key::V(b)
                            } else {
                                let (u, v) = ekey(a, b);
                                Key::E(u, v)
                            };
                            out = Some(key);
                        }
                        _ => {}
                    }
                }
                let (i, o_key) = (into.expect("mixed face"), out.expect("mixed face"));
                if i == o_key {
                    continue;
                }
                let (a, b) = (intern(i), intern(o_key));
                segs.push((a, b, f));
            }
            if segs.is_empty() {
                return (vec![], vec![], vec![], vec![]);
            }

            let pts: Vec<[f64; 3]> = keys
                .iter()
                .map(|&k| match k {
                    Key::V(v) => verts[v as usize],
                    Key::E(u, v) => {
                        hp::plane_cross_to_f64(verts[u as usize], verts[v as usize], o, unit)
                    }
                })
                .collect();

            let n_keys = keys.len();
            let n_segs = segs.len();
            let mut head = vec![u32::MAX; n_keys];
            let mut link = vec![u32::MAX; n_segs];
            let mut has_in = vec![false; n_keys];
            for i in (0..n_segs).rev() {
                let s = segs[i];
                link[i] = head[s.0 as usize];
                head[s.0 as usize] = i as u32;
                has_in[s.1 as usize] = true;
            }

            let mut used = vec![false; n_segs];
            let mut chains: Vec<(Vec<usize>, bool)> = vec![];
            for pass in 0..2 {
                for s in 0..n_segs {
                    if used[s] || (pass == 0 && has_in[segs[s].0 as usize]) {
                        continue;
                    }
                    let mut chain = vec![s];
                    used[s] = true;
                    let first = segs[s].0;
                    let mut cur = segs[s].1;
                    while cur != first {
                        let mut e = head[cur as usize];
                        let mut found = u32::MAX;
                        while e != u32::MAX {
                            if !used[e as usize] {
                                found = e;
                                break;
                            }
                            e = link[e as usize];
                        }
                        if found == u32::MAX {
                            break;
                        }
                        used[found as usize] = true;
                        chain.push(found as usize);
                        cur = segs[found as usize].1;
                    }
                    chains.push((chain, cur == first));
                }
            }

            let mut parts = vec![];
            let mut closed = vec![];
            let mut feat_offset = vec![];
            let mut feat_face = vec![];
            let mut emit = |line: Vec<[f64; 3]>, is_closed: bool, face: u32| {
                parts.push(line);
                closed.push(is_closed);
                feat_offset.push(t_off);
                feat_face.push(face);
            };
            for (mut chain, ring) in chains {
                let face = |i: usize| segs[chain[i]].2;
                let breaks: Vec<usize> = (1..chain.len())
                    .filter(|&i| !same_attr(ft, face(i - 1), face(i)))
                    .collect();
                let wrap_break = ring && !same_attr(ft, face(chain.len() - 1), face(0));
                if ring && breaks.is_empty() && !wrap_break {
                    let ring_pts: Vec<[f64; 3]> =
                        chain.iter().map(|&i| pts[segs[i].0 as usize]).collect();
                    if ring_pts.len() >= 3 {
                        emit(ring_pts, true, segs[chain[0]].2);
                    }
                    continue;
                }
                if ring && !wrap_break {
                    chain.rotate_left(breaks[0]);
                }
                let mut start = 0;
                for i in 1..=chain.len() {
                    if i == chain.len() || !same_attr(ft, segs[chain[i - 1]].2, segs[chain[i]].2) {
                        let run = &chain[start..i];
                        let mut line: Vec<[f64; 3]> =
                            run.iter().map(|&s| pts[segs[s].0 as usize]).collect();
                        line.push(pts[segs[run[run.len() - 1]].1 as usize]);
                        emit(line, false, segs[run[0]].2);
                        start = i;
                    }
                }
            }
            (parts, closed, feat_offset, feat_face)
        })
        .collect();

    let total: usize = per_plane.iter().map(|(p, ..)| p.len()).sum();
    let mut parts = Vec::with_capacity(total);
    let mut closed = Vec::with_capacity(total);
    let mut feat_offset = Vec::with_capacity(total);
    let mut feat_face = Vec::with_capacity(total);
    for (p, c, fo, ff) in per_plane {
        parts.extend(p);
        closed.extend(c);
        feat_offset.extend(fo);
        feat_face.extend(ff);
    }
    let n = parts.len();
    let pl = Polylines::from_parts(parts, closed, None)?;
    let taken = ft.take(&feat_face);
    let attrs = taken.names().iter().zip(taken.columns()).try_fold(
        Table::new(n).with_column("offset", Column::f64(feat_offset))?,
        |acc, (name, c)| acc.with_column(name, c.clone()),
    )?;
    Ok(pl
        .with_attributes(attrs)?
        .with_meta(&mesh.crs, &mesh.length_unit))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(m: &Mesh) -> f64 {
        m.triangles()
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| m.vertices()[i as usize]);
                a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])
            })
            .sum::<f64>()
            / 6.0
    }

    #[test]
    fn a_box_on_a_coordinate_plane_takes_each_side() {
        let m = wireframes_core::fixtures::box_mesh([0.0; 3], [2.0, 3.0, 4.0]);
        for (normal, below) in [([0.0, 0.0, 1.0], 6.0), ([0.0, 0.0, -1.0], 18.0)] {
            let (lo, rl) = boxed(&m, [5.0, 5.0, 1.0], normal, 0).unwrap().unwrap();
            let (hi, rh) = boxed(&m, [5.0, 5.0, 1.0], normal, 1).unwrap().unwrap();
            assert!((volume(&lo) - below).abs() <= rl.volume_bound + 1e-12);
            assert!((volume(&hi) - (24.0 - below)).abs() <= rh.volume_bound + 1e-12);
            assert!(lo.validate(0.0).unwrap().summary.is_solid());
            assert!(hi.validate(0.0).unwrap().summary.is_solid());
        }
        assert!(
            boxed(&m, [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], 0)
                .unwrap()
                .is_none()
        );
        assert!(
            boxed(&m, [0.0, 0.0, 9.0], [0.0, 0.0, 1.0], 0)
                .unwrap()
                .is_none()
        );
    }
}
