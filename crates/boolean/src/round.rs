//! Materialization of exact results as `f64` meshes: method C of
//! `docs/design/rounding.md`. Every output coordinate is the rounding `r(p)`
//! of some exact vertex `p` of the result; the operations below decide with
//! exact tests on those roundings which features rounding cannot place and
//! collapse them, and the result is certified by exact `validate`.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use wireframes_core::exact::{self, Expansion, V3, shell_volume_sign};
use wireframes_core::predicates::{
    Sign, collinear3, coords_in_robust_range, orient2d_axis, orient3d, point_in_robust_range,
    projection_axis,
};
use wireframes_core::topology::Shells;
use wireframes_core::{
    Aabb, EdgeMap, Error, Mesh, MeshProblem, MeshProblemKind, MeshReport, Result, vec3,
};

use crate::util::{
    FxHashMap, compact_verts, coord_key, edge_components, ekey, has_dup, rot_min, sort_dedup,
};

/// What rounding the exact result to `f64` did, and the bounds it proves.
///
/// Lengths are in the mesh's length unit and rounded up. A vertex counts as
/// moved when it ends at a coordinate other than its own rounding, so it may
/// lie farther than half an ulp from its exact position; `max_move` is the
/// largest distance per axis of any output vertex from the exact position of
/// any exact vertex that ended there, and every vertex lies within
/// `move_bound` of its exact position. `volume_bound` bounds
/// `|vol(output) - vol(exact)|`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoundingReport {
    /// Output vertices that are rounded intersection points, not input vertices.
    pub rounded_vertices: usize,
    /// Exact vertices that end at a coordinate other than their own rounding.
    pub moved_vertices: usize,
    /// The input vertices among `moved_vertices`.
    pub moved_input_vertices: usize,
    pub max_move: [f64; 3],
    pub move_bound: [f64; 3],
    /// Vertices merged into another of equal coordinates (C1).
    pub merged_vertices: usize,
    /// Edges collapsed (C2).
    pub collapsed_edges: usize,
    /// Rounded vertices inserted into faces they lie within rounding of (C5),
    /// including input vertices inserted into the other input's faces.
    pub inserted_points: usize,
    /// Edges of an input flipped to match the other input's faces where the
    /// two agree to rounding.
    pub flipped_edges: usize,
    /// Shells of zero or wrong-sign rounded volume removed (C3).
    pub removed_shells: usize,
    /// Faces removed in opposite pairs on the same three vertices (C4).
    pub cancelled_faces: usize,
    pub volume_bound: f64,
    /// Operations applied, and the bound on them proven before the first.
    pub steps: usize,
    pub step_bound: usize,
}

/// The exact result before rounding: per vertex copy its exact point's
/// identity (copies of one exact point, where shells touch, share it), its
/// rounding, and a bound per axis on the distance from the rounding to the
/// exact point (zero for input vertices); per face its corners, source and
/// the outward normal of its exact plane, rounded; and the faces of each
/// shell.
#[derive(Clone)]
pub(crate) struct Draft {
    pub point: Vec<u32>,
    pub home: Vec<[f64; 3]>,
    pub err: Vec<[f64; 3]>,
    pub rows: Vec<Option<u32>>,
    pub triangles: Vec<[u32; 3]>,
    pub face_source: Vec<(u8, u32)>,
    pub normal: Vec<[f64; 3]>,
    pub shells: Vec<Vec<u32>>,
    /// The exact result is closed, so the operations over all shells apply.
    pub closed: bool,
}

impl Draft {
    pub(crate) fn with_capacity(closed: bool, faces: usize) -> Self {
        let verts = faces / 2;
        Self {
            point: Vec::with_capacity(verts),
            home: Vec::with_capacity(verts),
            err: Vec::with_capacity(verts),
            rows: Vec::with_capacity(verts),
            triangles: Vec::with_capacity(faces),
            face_source: Vec::with_capacity(faces),
            normal: Vec::with_capacity(faces),
            shells: vec![],
            closed,
        }
    }

    pub(crate) fn intern_vertex(
        &mut self,
        map: &mut FxHashMap<(u32, u32), u32>,
        key: (u32, u32),
        point: u32,
        init: impl FnOnce() -> ([f64; 3], bool, Option<u32>),
    ) -> u32 {
        *map.entry(key).or_insert_with(|| {
            let (home, exact, row) = init();
            self.point.push(point);
            self.home.push(home);
            self.err
                .push(if exact { [0.0; 3] } else { home.map(half_ulp) });
            self.rows.push(row);
            self.home.len() as u32 - 1
        })
    }
}

#[derive(Default)]
pub(crate) struct Assembled {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Row of the concatenated input vertex tables, per output vertex.
    pub vertex_rows: Vec<Option<u32>>,
    /// (mesh, face) per output triangle.
    pub face_source: Vec<(u8, u32)>,
    /// Outward normal of the exact plane each triangle lies in, rounded to
    /// `f64`; empty when unknown.
    pub normal: Vec<[f64; 3]>,
}

/// Half the spacing of `f64` at `x`: the largest distance from a real number
/// to `x` when `x` is its nearest `f64`.
pub(crate) fn half_ulp(x: f64) -> f64 {
    let a = x.abs();
    ((a.next_up() - a) / 2.0).max(f64::from_bits(1))
}

pub(crate) fn up(x: f64) -> f64 {
    (x * (1.0 + 64.0 * f64::EPSILON)).next_up()
}

/// Upper bound on the volume of `t + B(r)` for a triangle `t`, by Steiner's
/// formula `2 A r + (pi / 2) P r^2 + (4 / 3) pi r^3`.
pub(crate) fn tube(t: [[f64; 3]; 3], r: f64) -> f64 {
    if r == 0.0 {
        return 0.0;
    }
    let (u, v) = (vec3::sub(t[1], t[0]), vec3::sub(t[2], t[0]));
    let area = up(vec3::norm(vec3::cross(u, v)) / 2.0);
    let perim = up(vec3::norm(u) + vec3::norm(v) + vec3::dist(t[2], t[1]));
    let pi = std::f64::consts::PI;
    up(2.0 * area * r + pi / 2.0 * perim * r * r + 4.0 / 3.0 * pi * r * r * r)
}

/// `a . (b x c)` exactly: six times the signed volume of the tetrahedron on
/// the origin and the face `a b c`.
fn det(t: [[f64; 3]; 3]) -> Expansion {
    exact::dot(
        &exact::ex(t[0]),
        &exact::cross(&exact::ex(t[1]), &exact::ex(t[2])),
    )
}

/// `|vol(after) - vol(before)|`, rounded up, from the faces that differ.
pub(crate) fn volume_change(before: &[[[f64; 3]; 3]], after: &[[[f64; 3]; 3]]) -> f64 {
    if before == after {
        return 0.0;
    }
    let mut count: FxHashMap<[[u64; 3]; 3], (i64, [[f64; 3]; 3])> =
        FxHashMap::with_capacity_and_hasher(before.len().max(after.len()), Default::default());
    for (t, s) in before
        .iter()
        .map(|t| (t, -1))
        .chain(after.iter().map(|t| (t, 1)))
    {
        count.entry(rot_min(t.map(coord_key))).or_insert((0, *t)).0 += s;
    }
    let mut diff: Vec<_> = count.into_values().filter(|(n, _)| *n != 0).collect();
    if diff.is_empty() {
        return 0.0;
    }
    diff.sort_by(|a, b| {
        let bits = |t: &[[f64; 3]; 3]| t.map(|p| p.map(f64::to_bits));
        bits(&a.1).cmp(&bits(&b.1)).then(a.0.cmp(&b.0))
    });
    let total = diff.iter().fold(Expansion::zero(), |acc, (n, t)| {
        acc.sum(&det(*t).scale(*n as f64))
    });
    up(total.estimate().abs() / 6.0)
}

/// Rigorous error bound factor for `n . ((b - a) x (c - a))` in `robust` range
/// (`<= 7.05u * perm`, guarded by `16u = 8 * f64::EPSILON`).
const FACING_ERR_BOUND: f64 = 8.0 * f64::EPSILON;

/// Sign of `n . ((b - a) x (c - a))`, exact on the given `f64` values.
#[inline]
pub(crate) fn facing(c: [[f64; 3]; 3], n: [f64; 3]) -> Sign {
    let [a, b, e] = c;
    if point_in_robust_range(a)
        & point_in_robust_range(b)
        & point_in_robust_range(e)
        & point_in_robust_range(n)
    {
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [e[0] - a[0], e[1] - a[1], e[2] - a[2]];
        let p01 = u[1] * v[2];
        let p02 = u[2] * v[1];
        let p11 = u[2] * v[0];
        let p12 = u[0] * v[2];
        let p21 = u[0] * v[1];
        let p22 = u[1] * v[0];
        let s = (n[0] * (p01 - p02) + n[1] * (p11 - p12)) + n[2] * (p21 - p22);
        let perm = (n[0].abs() * (p01.abs() + p02.abs()) + n[1].abs() * (p11.abs() + p12.abs()))
            + n[2].abs() * (p21.abs() + p22.abs());
        if perm == 0.0 {
            return Sign::Zero;
        }
        if s.abs() > FACING_ERR_BOUND * perm {
            return Sign::of(s);
        }
    }
    exact::dot_f(&exact::normal(a, b, e), n).sign()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn chunk_has_flat_or_turned_avx2(
    v: &[[f64; 3]],
    tris: &[[u32; 3]],
    nrm: &[[f64; 3]],
) -> bool {
    use std::arch::x86_64::*;

    let sign_mask = _mm256_set1_pd(-0.0);
    let err_mul = _mm256_set1_pd(FACING_ERR_BOUND);
    let mut f = 0usize;
    let n = tris.len();
    while f + 4 <= n {
        let t0 = tris[f];
        let t1 = tris[f + 1];
        let t2 = tris[f + 2];
        let t3 = tris[f + 3];
        let a0 = v[t0[0] as usize];
        let a1 = v[t1[0] as usize];
        let a2 = v[t2[0] as usize];
        let a3 = v[t3[0] as usize];
        let b0 = v[t0[1] as usize];
        let b1 = v[t1[1] as usize];
        let b2 = v[t2[1] as usize];
        let b3 = v[t3[1] as usize];
        let c0 = v[t0[2] as usize];
        let c1 = v[t1[2] as usize];
        let c2 = v[t2[2] as usize];
        let c3 = v[t3[2] as usize];
        let n0 = nrm[f];
        let n1 = nrm[f + 1];
        let n2 = nrm[f + 2];
        let n3 = nrm[f + 3];

        let ax = _mm256_set_pd(a3[0], a2[0], a1[0], a0[0]);
        let ay = _mm256_set_pd(a3[1], a2[1], a1[1], a0[1]);
        let az = _mm256_set_pd(a3[2], a2[2], a1[2], a0[2]);
        let bx = _mm256_set_pd(b3[0], b2[0], b1[0], b0[0]);
        let by = _mm256_set_pd(b3[1], b2[1], b1[1], b0[1]);
        let bz = _mm256_set_pd(b3[2], b2[2], b1[2], b0[2]);
        let cx = _mm256_set_pd(c3[0], c2[0], c1[0], c0[0]);
        let cy = _mm256_set_pd(c3[1], c2[1], c1[1], c0[1]);
        let cz = _mm256_set_pd(c3[2], c2[2], c1[2], c0[2]);
        let nx = _mm256_set_pd(n3[0], n2[0], n1[0], n0[0]);
        let ny = _mm256_set_pd(n3[1], n2[1], n1[1], n0[1]);
        let nz = _mm256_set_pd(n3[2], n2[2], n1[2], n0[2]);

        let ux = _mm256_sub_pd(bx, ax);
        let uy = _mm256_sub_pd(by, ay);
        let uz = _mm256_sub_pd(bz, az);
        let vx = _mm256_sub_pd(cx, ax);
        let vy = _mm256_sub_pd(cy, ay);
        let vz = _mm256_sub_pd(cz, az);

        let p01 = _mm256_mul_pd(uy, vz);
        let p02 = _mm256_mul_pd(uz, vy);
        let p11 = _mm256_mul_pd(uz, vx);
        let p12 = _mm256_mul_pd(ux, vz);
        let p21 = _mm256_mul_pd(ux, vy);
        let p22 = _mm256_mul_pd(uy, vx);

        let d0 = _mm256_sub_pd(p01, p02);
        let d1 = _mm256_sub_pd(p11, p12);
        let d2 = _mm256_sub_pd(p21, p22);

        let s = _mm256_fmadd_pd(nz, d2, _mm256_fmadd_pd(ny, d1, _mm256_mul_pd(nx, d0)));

        let a01 = _mm256_andnot_pd(sign_mask, p01);
        let a02 = _mm256_andnot_pd(sign_mask, p02);
        let a11 = _mm256_andnot_pd(sign_mask, p11);
        let a12 = _mm256_andnot_pd(sign_mask, p12);
        let a21 = _mm256_andnot_pd(sign_mask, p21);
        let a22 = _mm256_andnot_pd(sign_mask, p22);

        let anx = _mm256_andnot_pd(sign_mask, nx);
        let any = _mm256_andnot_pd(sign_mask, ny);
        let anz = _mm256_andnot_pd(sign_mask, nz);

        let m0 = _mm256_add_pd(a01, a02);
        let m1 = _mm256_add_pd(a11, a12);
        let m2 = _mm256_add_pd(a21, a22);
        let perm = _mm256_fmadd_pd(anz, m2, _mm256_fmadd_pd(any, m1, _mm256_mul_pd(anx, m0)));
        let bound = _mm256_mul_pd(perm, err_mul);

        // Strictly positive `s > bound` implies both `facing == Positive` and non-collinear.
        let ok = _mm256_cmp_pd::<_CMP_GT_OQ>(s, bound);
        let mask = _mm256_movemask_pd(ok);
        if mask != 0b1111 {
            for lane in 0..4 {
                if (mask & (1 << lane)) == 0 {
                    let t = tris[f + lane];
                    let c = t.map(|i| v[i as usize]);
                    if collinear3(c[0], c[1], c[2]) || facing(c, nrm[f + lane]) != Sign::Positive {
                        return true;
                    }
                }
            }
        }
        f += 4;
    }
    while f < n {
        let t = tris[f];
        let c = t.map(|i| v[i as usize]);
        if collinear3(c[0], c[1], c[2]) || facing(c, nrm[f]) != Sign::Positive {
            return true;
        }
        f += 1;
    }
    false
}

/// Returns `true` if any face is collinear or turned away from its exact plane
/// normal (`facing(c, n) != Sign::Positive`).
fn has_flat_or_turned(v: &[[f64; 3]], tris: &[[u32; 3]], nrm: &[[f64; 3]]) -> bool {
    if tris.is_empty() {
        return false;
    }
    if nrm.is_empty() {
        return tris.par_iter().any(|&t| {
            let c = t.map(|i| v[i as usize]);
            collinear3(c[0], c[1], c[2])
        });
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && coords_in_robust_range(v)
        && coords_in_robust_range(nrm);
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    const CHUNK: usize = 2048;
    tris.par_chunks(CHUNK)
        .zip(nrm.par_chunks(CHUNK))
        .any(|(tc, nc)| {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: AVX2+FMA checked above, and all coords are in robust range.
                return unsafe { chunk_has_flat_or_turned_avx2(v, tc, nc) };
            }
            for (t, &n) in tc.iter().zip(nc) {
                let c = t.map(|i| v[i as usize]);
                if facing(c, n) != Sign::Positive || collinear3(c[0], c[1], c[2]) {
                    return true;
                }
            }
            false
        })
}

fn resolve_rep(to: &[u32], mut i: u32) -> u32 {
    while to[i as usize] != i {
        i = to[i as usize];
    }
    i
}

fn grow_span(sk: [f64; 3], sg: [f64; 3], vk: [f64; 3], vg: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|a| up(sk[a].max(sg[a] + (vg[a] - vk[a]).abs())))
}

fn third_corner(t: [u32; 3], a: u32, b: u32) -> u32 {
    t.into_iter()
        .find(|&x| x != a && x != b)
        .expect("third corner")
}

fn opp_vertex(t: [u32; 3], a: u32) -> u32 {
    let k = (0..3).find(|&k| t[k] == a).expect("runs the edge");
    t[(k + 2) % 3]
}

fn max_move_dist(dst: &mut [f64; 3], at: [f64; 3], home: [f64; 3], err: [f64; 3]) {
    for k in 0..3 {
        dst[k] = dst[k].max(up((at[k] - home[k]).abs() + err[k]));
    }
}

fn problem_faces<'a>(p: &'a MeshProblem, ids: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
    [p.face, p.other]
        .into_iter()
        .flatten()
        .map(|f| ids[f as usize])
}

fn compact_assembled(
    v: &[[f64; 3]],
    rows: &[Option<u32>],
    tris: &[[u32; 3]],
    src: &[(u8, u32)],
    nrm: &[[f64; 3]],
    faces: &[usize],
) -> (Assembled, Vec<u32>, Vec<Option<u32>>) {
    let (kept, triangles, new_id) = compact_verts(v.len(), faces.iter().map(|&f| tris[f]));
    let out = Assembled {
        vertices: kept.iter().map(|&i| v[i as usize]).collect(),
        triangles,
        vertex_rows: kept.iter().map(|&i| rows[i as usize]).collect(),
        face_source: faces.iter().map(|&f| src[f]).collect(),
        normal: if nrm.is_empty() {
            vec![]
        } else {
            faces.iter().map(|&f| nrm[f]).collect()
        },
    };
    (out, kept, new_id)
}

/// Axis with largest coordinate spread across `pts`, breaking ties toward the
/// larger axis.
fn spread_axis(pts: impl Iterator<Item = [f64; 3]> + Clone) -> usize {
    (0..3)
        .max_by(|&a, &b| {
            let spread = |k: usize| {
                pts.clone().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max)
                    - pts.clone().map(|p| p[k]).fold(f64::INFINITY, f64::min)
            };
            spread(a).total_cmp(&spread(b))
        })
        .expect("three axes")
}

/// Corner indices `[0, 1, 2]` of `c` ordered along its widest-spread axis.
fn order_along_spread(c: [[f64; 3]; 3]) -> [usize; 3] {
    let axis = spread_axis(c.into_iter());
    let mut by = [0, 1, 2];
    by.sort_by(|&a, &b| c[a][axis].total_cmp(&c[b][axis]));
    by
}

/// Volume of `faces` when it does not exceed the sum of `tube(c, 2 * r)` over
/// its faces, `r` the largest vertex radius on each face.
pub(crate) fn shell_within_tube(
    v: &[[f64; 3]],
    faces: &[[u32; 3]],
    radius: impl Fn(u32) -> f64,
) -> Option<f64> {
    let corners: Vec<[[f64; 3]; 3]> = faces.iter().map(|t| t.map(|i| v[i as usize])).collect();
    let vol = volume_change(&corners, &[]);
    let allowed: f64 = faces
        .iter()
        .zip(&corners)
        .map(|(t, c)| {
            let r = t.iter().map(|&i| radius(i)).fold(0.0, f64::max);
            tube(*c, 2.0 * r)
        })
        .sum();
    (vol <= allowed).then_some(vol)
}

/// C1 merges `(gone, keep)` among `ids`: vertices with equal coordinates merge
/// into the first of their group (input vertices before rounded ones, then
/// smallest id), unless the group holds two copies of one exact point.
fn equal_coord_merges(
    mut ids: Vec<u32>,
    v: &[[f64; 3]],
    rows: &[Option<u32>],
    point: &[u32],
) -> Vec<(u32, u32)> {
    let key = |&i: &u32| (coord_key(v[i as usize]), rows[i as usize].is_none(), i);
    if ids.len() >= 4096 {
        ids.par_sort_unstable_by_key(key);
    } else {
        ids.sort_unstable_by_key(key);
    }
    let mut out = vec![];
    let mut start = 0;
    for w in 1..=ids.len() {
        if w < ids.len() && coord_key(v[ids[w] as usize]) == coord_key(v[ids[start] as usize]) {
            continue;
        }
        if w - start > 1 {
            let mut ps: Vec<u32> = ids[start..w].iter().map(|&i| point[i as usize]).collect();
            ps.sort_unstable();
            if ps.windows(2).all(|p| p[0] != p[1]) {
                for &i in &ids[start + 1..w] {
                    out.push((i, ids[start]));
                }
            }
        }
        start = w;
    }
    out
}

/// Fast check matching `!equal_coord_merges(...).is_empty()` for a shell.
fn has_equal_coord_merges(v: &[[f64; 3]], point: &[u32]) -> bool {
    let mut keys: Vec<([u64; 3], u32)> =
        (0..v.len()).map(|i| (coord_key(v[i]), point[i])).collect();
    if keys.len() >= 4096 {
        keys.par_sort_unstable();
    } else {
        keys.sort_unstable();
    }
    let mut start = 0;
    for w in 1..=keys.len() {
        if w < keys.len() && keys[w].0 == keys[start].0 {
            continue;
        }
        if w - start > 1 && keys[start..w].windows(2).all(|p| p[0].1 != p[1].1) {
            return true;
        }
        start = w;
    }
    false
}

fn unlink_face(edge: &mut HashMap<(u32, u32), usize>, f: usize, t: [u32; 3]) {
    for k in 0..3 {
        let e = (t[k], t[(k + 1) % 3]);
        if edge.get(&e) == Some(&f) {
            edge.remove(&e);
        }
    }
}

fn link_face(edge: &mut HashMap<(u32, u32), usize>, inc: &mut [Vec<usize>], f: usize, t: [u32; 3]) {
    for k in 0..3 {
        edge.insert((t[k], t[(k + 1) % 3]), f);
        inc[t[k] as usize].push(f);
    }
}

#[derive(Clone)]
struct ShellBuf {
    tris: Vec<[u32; 3]>,
    alive: Vec<bool>,
    src: Vec<(u8, u32)>,
    nrm: Vec<[f64; 3]>,
    to: Vec<u32>,
}

impl ShellBuf {
    /// Collapse of vertex `gone` onto `keep` along their edge, as the faces it
    /// changes: `None` for the two faces on the edge, the moved face otherwise.
    /// Refused when both are copies of one exact point, when it breaks the link
    /// condition (the shell would stop being manifold), or when a moved face would
    /// turn away from its exact plane's normal or become flat (exact on the
    /// rounded points).
    fn edge_collapse(
        &self,
        edge: &HashMap<(u32, u32), usize>,
        inc: &[Vec<usize>],
        gone: u32,
        keep: u32,
        point: &[u32],
        turned: &dyn Fn([u32; 3], [f64; 3]) -> bool,
    ) -> Option<Vec<(usize, Option<[u32; 3]>)>> {
        if point[gone as usize] == point[keep as usize] {
            return None;
        }
        let (&f1, &f2) = (edge.get(&(keep, gone))?, edge.get(&(gone, keep))?);
        let (o1, o2) = (
            third_corner(self.tris[f1], keep, gone),
            third_corner(self.tris[f2], keep, gone),
        );
        if f1 == f2 || o1 == o2 {
            return None;
        }
        let around = |x: u32| {
            let mut fs: Vec<usize> = inc[x as usize]
                .iter()
                .copied()
                .filter(|&h| self.alive[h] && self.tris[h].contains(&x))
                .collect();
            sort_dedup(&mut fs);
            fs
        };
        let ring = |x: u32| -> HashSet<u32> {
            around(x)
                .iter()
                .flat_map(|&h| self.tris[h])
                .filter(|&y| y != x)
                .collect()
        };
        if ring(keep)
            .intersection(&ring(gone))
            .any(|&y| y != o1 && y != o2)
        {
            return None;
        }
        let mut out = vec![(f1, None), (f2, None)];
        for h in around(gone) {
            if h == f1 || h == f2 {
                continue;
            }
            let w = self.tris[h].map(|x| if x == gone { keep } else { x });
            if turned(w, self.nrm[h]) {
                return None;
            }
            out.push((h, Some(w)));
        }
        Some(out)
    }
}

/// Counts of what a cleanup did.
#[derive(Default)]
pub(crate) struct Counts {
    pub merged: usize,
    pub collapsed: usize,
    pub cancelled: usize,
    pub flips: usize,
    pub rounds: usize,
}

/// One shell after rounding its exact vertices to `f64`. Distinct exact points
/// can round to the same coordinates, which makes faces with a repeated or
/// collinear corner. Vertices of the shell with equal coordinates become one
/// (an edge between them has zero length), faces that repeat a vertex are
/// dropped, opposite faces on the same three vertices cancel, and a face whose
/// corners are collinear is removed by splitting its neighbour across its
/// longest edge at its middle corner. A sliver whose middle corner rounds to
/// strictly inside that coplanar neighbour (a fold) is removed the same way,
/// and so, when `normal` is known, is a face that rounding turned away from
/// its exact plane (`n . ((b - a) x (c - a)) <= 0`); all three tests are exact
/// on the rounded points. Where that split would duplicate an edge, a flat or
/// turned face loses its shortest edge instead: one end merges into the other
/// when the link condition holds and no moved face turns. When `normal` is
/// known, faces that `validate` still finds degenerate, self-intersecting or
/// overlapping, with their edge neighbours, get the split too where the
/// neighbour across the longest edge comes from the same input face and both
/// new faces face its plane; such rounds repeat while the problem count
/// drops, and a round that does not lower it is undone. Each step keeps every
/// edge paired. `point` is the exact point of each vertex; copies of one exact
/// point, where the shell touches itself, stay apart and never merge. With
/// `cap`, a merge that would leave a vertex past [`move_cap`] from the exact
/// position of a vertex that ends at it (`err` bounds the rounding of each) is
/// refused. Also returns the exact point of each kept vertex, the output vertex each input
/// vertex ended at (`None` when its faces are gone), and the counts.
pub(crate) fn collapse_rounded(
    shell: Assembled,
    point: &[u32],
    err: &[[f64; 3]],
    cap: bool,
) -> (Assembled, Vec<u32>, Vec<Option<u32>>, Counts) {
    let mut counts = Counts::default();
    let n = shell.vertices.len();
    let mut span: Vec<[f64; 3]> = err.to_vec();
    let mut rep: Vec<u32> = (0..n as u32).collect();
    for (gone, keep) in equal_coord_merges(
        (0..n as u32).collect(),
        &shell.vertices,
        &shell.vertex_rows,
        point,
    ) {
        rep[gone as usize] = keep;
        counts.merged += 1;
        span[keep as usize] = [0, 1, 2].map(|k| span[keep as usize][k].max(span[gone as usize][k]));
    }
    let has_normals = !shell.normal.is_empty();
    let mut buf = ShellBuf {
        tris: vec![],
        alive: vec![],
        src: vec![],
        nrm: vec![],
        to: rep.clone(),
    };
    for (f, (t, &s)) in shell.triangles.iter().zip(&shell.face_source).enumerate() {
        let t = t.map(|i| rep[i as usize]);
        if !has_dup(t) {
            buf.tris.push(t);
            buf.src.push(s);
            if has_normals {
                buf.nrm.push(shell.normal[f]);
            }
        }
    }
    buf.alive = vec![true; buf.tris.len()];
    counts.cancelled += cancel_pairs(&buf.tris, &mut buf.alive);
    let v = &shell.vertices;
    let corners = |t: [u32; 3]| t.map(|i| v[i as usize]);
    let flat = |t: [u32; 3]| {
        let c = corners(t);
        collinear3(c[0], c[1], c[2])
    };
    let turned = |t: [u32; 3], n: [f64; 3]| facing(corners(t), n) != Sign::Positive;
    let mut edge: HashMap<(u32, u32), usize> = HashMap::new();
    let mut inc: Vec<Vec<usize>> = vec![vec![]; n];
    for (f, t) in buf.tris.iter().enumerate().filter(|(f, _)| buf.alive[*f]) {
        link_face(&mut edge, &mut inc, f, *t);
    }
    let inside = |g: [u32; 3], m: u32| {
        let (c, at) = (corners(g), v[m as usize]);
        projection_axis(c).is_some_and(|k| {
            let s = Sign::of(orient2d_axis(c[0], c[1], c[2], k));
            orient3d(c[0], c[1], c[2], at) == 0.0
                && (0..3).all(|e| Sign::of(orient2d_axis(c[e], c[(e + 1) % 3], at, k)) == s)
        })
    };
    let mut work: Vec<usize> = (0..buf.tris.len())
        .filter(|&f| buf.alive[f])
        .rev()
        .collect();
    // A split flips edge `pq` to `md`. An edge a flip made is never flipped
    // again, so every flip removes an edge of the shell as it came in or one
    // an edge collapse made, and the loop ends; without this, flips on
    // rounded points can cycle forever.
    let mut made: HashSet<(u32, u32)> = HashSet::new();
    let mut forced: HashSet<usize> = HashSet::new();
    let mut last = usize::MAX;
    let mut saved: Option<ShellBuf> = None;
    loop {
        while let Some(f) = work.pop() {
            if !buf.alive[f] {
                continue;
            }
            let t = buf.tris[f];
            let i = order_along_spread(corners(t))[1];
            let (m, p, q) = (t[i], t[(i + 1) % 3], t[(i + 2) % 3]);
            let Some(&g) = edge.get(&(q, p)) else {
                continue;
            };
            if g == f || !buf.alive[g] {
                continue;
            }
            let u = buf.tris[g];
            let d = third_corner(u, p, q);
            let broken = flat(t) || (has_normals && turned(t, buf.nrm[f]));
            let refit = !broken
                && forced.contains(&f)
                && buf.src[f] == buf.src[g]
                && d != m
                && !turned([q, m, d], buf.nrm[g])
                && !turned([m, p, d], buf.nrm[g]);
            if !broken && !refit && !inside(u, m) {
                continue;
            }
            if made.contains(&ekey(p, q))
                || edge.contains_key(&(m, d))
                || edge.contains_key(&(d, m))
            {
                if broken && has_normals {
                    let len2 =
                        |(a, b): (u32, u32)| vec3::norm2(vec3::sub(v[a as usize], v[b as usize]));
                    let short = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
                        .into_iter()
                        .min_by(|x, y| len2(*x).total_cmp(&len2(*y)))
                        .expect("three edges");
                    let mut tries = [(short.0, short.1), (short.1, short.0)];
                    if shell.vertex_rows[short.0 as usize].is_some() {
                        tries.reverse();
                    }
                    for (gone, keep) in tries {
                        let k = v[keep as usize];
                        let grown = grow_span(
                            span[keep as usize],
                            span[gone as usize],
                            k,
                            v[gone as usize],
                        );
                        if cap && grown.iter().any(|&x| x > move_cap(k)) {
                            continue;
                        }
                        let Some(nt) = buf.edge_collapse(&edge, &inc, gone, keep, point, &turned)
                        else {
                            continue;
                        };
                        for &(h, _) in &nt {
                            unlink_face(&mut edge, h, buf.tris[h]);
                        }
                        for (h, w) in nt {
                            match w {
                                None => buf.alive[h] = false,
                                Some(w) => {
                                    buf.tris[h] = w;
                                    link_face(&mut edge, &mut inc, h, w);
                                    work.push(h);
                                }
                            }
                        }
                        buf.to[gone as usize] = keep;
                        span[keep as usize] = grown;
                        counts.collapsed += 1;
                        break;
                    }
                }
                continue;
            }
            made.insert(ekey(m, d));
            counts.flips += 1;
            for (h, w) in [(f, t), (g, u)] {
                buf.alive[h] = false;
                unlink_face(&mut edge, h, w);
            }
            if d != m {
                for nt in [[q, m, d], [m, p, d]] {
                    let h = buf.tris.len();
                    buf.tris.push(nt);
                    buf.src.push(buf.src[g]);
                    if has_normals {
                        buf.nrm.push(buf.nrm[g]);
                    }
                    buf.alive.push(true);
                    link_face(&mut edge, &mut inc, h, nt);
                    work.push(h);
                }
            }
        }
        if !has_normals {
            break;
        }
        counts.rounds += 1;
        let (count, bad) = rounding_problems(v, &buf.tris, &buf.alive);
        if count >= last {
            if let Some(s) = saved.take() {
                buf = s;
            }
            break;
        }
        if count == 0 {
            break;
        }
        last = count;
        saved = Some(buf.clone());
        forced = bad
            .iter()
            .flat_map(|&f| {
                let t = buf.tris[f];
                let edge = &edge;
                std::iter::once(f)
                    .chain((0..3).filter_map(move |k| edge.get(&(t[(k + 1) % 3], t[k])).copied()))
            })
            .collect();
        work.extend(forced.iter().copied());
        work.sort_unstable_by(|a, b| b.cmp(a));
    }
    let live: Vec<usize> = (0..buf.tris.len()).filter(|&f| buf.alive[f]).collect();
    let (out, kept, new_id) =
        compact_assembled(v, &shell.vertex_rows, &buf.tris, &buf.src, &buf.nrm, &live);
    let kept_point = kept.iter().map(|&i| point[i as usize]).collect();
    let fwd = (0..n as u32)
        .map(|i| new_id[resolve_rep(&buf.to, i) as usize])
        .collect();
    (out, kept_point, fwd, counts)
}

/// Kills opposite faces on the same three vertices in pairs; returns how many
/// faces it killed.
fn cancel_pairs(tris: &[[u32; 3]], alive: &mut [bool]) -> usize {
    let mut entries: Vec<([u32; 3], u32)> = tris
        .iter()
        .enumerate()
        .filter(|&(f, _)| alive[f])
        .map(|(f, t)| {
            let mut s = *t;
            s.sort_unstable();
            (s, f as u32)
        })
        .collect();
    if entries.len() >= 4096 {
        entries.par_sort_unstable();
    } else {
        entries.sort_unstable();
    }
    let parity = |t: [u32; 3]| {
        let r = rot_min(t);
        r[1] < r[2]
    };
    let mut killed = 0;
    let mut up = vec![];
    let mut down = vec![];
    let mut i = 0;
    while i < entries.len() {
        let key = entries[i].0;
        let start = i;
        i += 1;
        while i < entries.len() && entries[i].0 == key {
            i += 1;
        }
        if i - start < 2 {
            continue;
        }
        up.clear();
        down.clear();
        for &(_, f) in &entries[start..i] {
            if parity(tris[f as usize]) {
                up.push(f as usize);
            } else {
                down.push(f as usize);
            }
        }
        while let (Some(a), Some(b)) = (up.pop(), down.pop()) {
            alive[a] = false;
            alive[b] = false;
            killed += 2;
        }
    }
    killed
}

/// Fast check matching `cancel_pairs(...) > 0` when all faces are live.
fn has_cancel_pairs(tris: &[[u32; 3]]) -> bool {
    let parity = |t: [u32; 3]| {
        let r = rot_min(t);
        r[1] < r[2]
    };
    let mut entries: Vec<([u32; 3], bool)> = if tris.len() >= 4096 {
        tris.par_iter()
            .map(|&t| {
                let mut s = t;
                s.sort_unstable();
                (s, parity(t))
            })
            .collect()
    } else {
        tris.iter()
            .map(|&t| {
                let mut s = t;
                s.sort_unstable();
                (s, parity(t))
            })
            .collect()
    };
    if entries.len() >= 4096 {
        entries.par_sort_unstable();
    } else {
        entries.sort_unstable();
    }
    let mut i = 0;
    while i < entries.len() {
        let key = entries[i].0;
        let first_p = entries[i].1;
        i += 1;
        while i < entries.len() && entries[i].0 == key {
            if entries[i].1 != first_p {
                return true;
            }
            i += 1;
        }
    }
    false
}

/// Problems `validate` finds in the live faces of a shell, counting every kind
/// but unused and duplicate vertices, and the faces of degenerate,
/// self-intersecting and coplanar-overlap problems, in increasing order.
fn rounding_problems(v: &[[f64; 3]], tris: &[[u32; 3]], alive: &[bool]) -> (usize, Vec<usize>) {
    use MeshProblemKind as K;
    let ids: Vec<usize> = (0..tris.len()).filter(|&f| alive[f]).collect();
    let Ok(report) =
        Mesh::new(v.to_vec(), ids.iter().map(|&f| tris[f]).collect()).and_then(|m| m.validate(0.0))
    else {
        return (usize::MAX, vec![]);
    };
    let mut bad = vec![];
    let mut count = 0;
    for p in &report.problems {
        if matches!(p.kind, K::UnusedVertex | K::DuplicateVertex) {
            continue;
        }
        count += 1;
        if matches!(
            p.kind,
            K::DegenerateFace | K::SelfIntersection | K::CoplanarOverlap
        ) {
            bad.extend(problem_faces(p, &ids));
        }
    }
    sort_dedup(&mut bad);
    (count, bad)
}

/// The whole output after the per-shell cleanup, for the operations that see
/// every shell at once.
#[derive(Clone, Default)]
struct Global {
    v: Vec<[f64; 3]>,
    point: Vec<u32>,
    rows: Vec<Option<u32>>,
    tris: Vec<[u32; 3]>,
    src: Vec<(u8, u32)>,
    nrm: Vec<[f64; 3]>,
    alive: Vec<bool>,
    /// Vertex each vertex was merged or collapsed into; itself when kept.
    to: Vec<u32>,
    /// Per face, the face of the output after the per-shell cleanup it came from.
    orig: Vec<u32>,
    /// Per vertex, the largest distance per axis from its coordinates to the
    /// exact position of any exact vertex that ended at it, rounded up.
    span: Vec<[f64; 3]>,
    /// Per vertex, every face that held it at some write of that face. Entries
    /// are never removed, so a stale one is filtered by [`Global::faces_at`].
    at: Vec<Vec<u32>>,
}

/// A local change [`Global::descend`] tries.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Change {
    Flip(usize, usize),
    Join(usize, usize),
    Collapse(u32, u32),
    Insert(u32, usize, Option<usize>),
}

/// Conservative outward-rounded `f64` interval for SAT pre-filtering.
#[derive(Clone, Copy)]
struct SatIv {
    lo: f64,
    hi: f64,
}

impl SatIv {
    #[inline]
    fn exact(x: f64) -> Self {
        SatIv { lo: x, hi: x }
    }

    #[inline]
    fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        SatIv {
            lo: (self.lo + o.lo).next_down(),
            hi: (self.hi + o.hi).next_up(),
        }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        SatIv {
            lo: (self.lo - o.hi).next_down(),
            hi: (self.hi - o.lo).next_up(),
        }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        let p1 = self.lo * o.lo;
        let p2 = self.lo * o.hi;
        let p3 = self.hi * o.lo;
        let p4 = self.hi * o.hi;
        SatIv {
            lo: p1.min(p2).min(p3).min(p4).next_down(),
            hi: p1.max(p2).max(p3).max(p4).next_up(),
        }
    }
}

/// Rigorous interval SAT test on `axis`: `Some(false)` means provably separated,
/// `Some(true)` means provably overlapping, `None` means uncertain (run exact).
#[inline]
fn overlap_on_filter(
    axis: [SatIv; 3],
    pts: &[[f64; 3]],
    lo: [f64; 3],
    hi: [f64; 3],
) -> Option<bool> {
    if !(axis[0].finite() && axis[1].finite() && axis[2].finite()) {
        return None;
    }
    let mut bmin = SatIv::exact(0.0);
    let mut bmax = SatIv::exact(0.0);
    for k in 0..3 {
        let a = axis[k].mul(SatIv::exact(lo[k]));
        let b = axis[k].mul(SatIv::exact(hi[k]));
        let mn = SatIv {
            lo: a.lo.min(b.lo),
            hi: a.hi.min(b.hi),
        };
        let mx = SatIv {
            lo: a.lo.max(b.lo),
            hi: a.hi.max(b.hi),
        };
        bmin = bmin.add(mn);
        bmax = bmax.add(mx);
    }
    if !(bmin.finite() && bmax.finite()) {
        return None;
    }
    let dot_pt = |p: [f64; 3]| {
        axis[0]
            .mul(SatIv::exact(p[0]))
            .add(axis[1].mul(SatIv::exact(p[1])))
            .add(axis[2].mul(SatIv::exact(p[2])))
    };
    let p0 = dot_pt(pts[0]);
    let mut pmin = p0;
    let mut pmax = p0;
    for &p in &pts[1..] {
        let d = dot_pt(p);
        pmin = SatIv {
            lo: pmin.lo.min(d.lo),
            hi: pmin.hi.min(d.hi),
        };
        pmax = SatIv {
            lo: pmax.lo.max(d.lo),
            hi: pmax.hi.max(d.hi),
        };
    }
    if !(pmin.finite() && pmax.finite()) {
        return None;
    }
    if pmax.hi < bmin.lo || pmin.lo > bmax.hi {
        return Some(false);
    }
    if pmax.lo >= bmin.hi && pmin.hi <= bmax.lo {
        return Some(true);
    }
    None
}

/// Whether the projections of `pts` and of the box `[lo, hi]` on `axis`
/// overlap, exactly; a zero axis separates nothing.
fn overlap_on(axis: &V3, pts: &[[f64; 3]], lo: [f64; 3], hi: [f64; 3]) -> bool {
    if axis.iter().all(|x| x.sign() == Sign::Zero) {
        return true;
    }
    let (bmin, bmax) = (0..3).fold((Expansion::zero(), Expansion::zero()), |(mn, mx), k| {
        let (a, b) = (axis[k].scale(lo[k]), axis[k].scale(hi[k]));
        if axis[k].sign() == Sign::Positive {
            (mn.sum(&a), mx.sum(&b))
        } else {
            (mn.sum(&b), mx.sum(&a))
        }
    });
    let proj: Vec<Expansion> = pts.iter().map(|&p| exact::dot_f(axis, p)).collect();
    !proj.iter().all(|x| x.diff(&bmin).sign() == Sign::Negative)
        && !proj.iter().all(|x| x.diff(&bmax).sign() == Sign::Positive)
}

/// Whether the convex hull of `pts` (a segment or a triangle) meets the
/// closed box `[lo, hi]`, by the separating axis theorem with exact signs.
pub(crate) fn box_meets(pts: &[[f64; 3]], lo: [f64; 3], hi: [f64; 3]) -> bool {
    if !Aabb::from_points(pts).intersects(&Aabb { min: lo, max: hi }) {
        return false;
    }
    if pts.len() == 1 {
        return true;
    }
    let iv_sub = |a: [f64; 3], b: [f64; 3]| {
        [
            SatIv::exact(a[0]).sub(SatIv::exact(b[0])),
            SatIv::exact(a[1]).sub(SatIv::exact(b[1])),
            SatIv::exact(a[2]).sub(SatIv::exact(b[2])),
        ]
    };
    if pts.len() == 3 {
        let u = iv_sub(pts[1], pts[0]);
        let v = iv_sub(pts[2], pts[0]);
        let n = [
            u[1].mul(v[2]).sub(u[2].mul(v[1])),
            u[2].mul(v[0]).sub(u[0].mul(v[2])),
            u[0].mul(v[1]).sub(u[1].mul(v[0])),
        ];
        match overlap_on_filter(n, pts, lo, hi) {
            Some(false) => return false,
            Some(true) => {}
            None => {
                if !overlap_on(&exact::normal(pts[0], pts[1], pts[2]), pts, lo, hi) {
                    return false;
                }
            }
        }
    }
    let zero = SatIv::exact(0.0);
    let neg_iv = |x: SatIv| SatIv {
        lo: -x.hi,
        hi: -x.lo,
    };
    let unit = |k: usize| [0, 1, 2].map(|i| Expansion::from_f64(f64::from(i == k)));
    for i in 0..pts.len() {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % pts.len()];
        let e = iv_sub(p1, p0);
        let axes = [
            [zero, e[2], neg_iv(e[1])],
            [neg_iv(e[2]), zero, e[0]],
            [e[1], neg_iv(e[0]), zero],
        ];
        let mut exact_e: Option<V3> = None;
        for k in 0..3 {
            match overlap_on_filter(axes[k], pts, lo, hi) {
                Some(false) => return false,
                Some(true) => {}
                None => {
                    let ee = exact_e.get_or_insert_with(|| exact::sub_f(p1, p0));
                    if !overlap_on(&exact::cross(ee, &unit(k)), pts, lo, hi) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// The box about `h` within which a face with corners `c` can reach `h` once
/// both are rounded, rounded outward: an ulp of `h` on each axis, or, when
/// `wide`, on every axis the sum of the rounding radii of `h` and of the
/// face's farthest-rounding corner (the length of their half-ulp vectors),
/// which holds every point the separation lemma lets a rounded face reach.
pub(crate) fn hot_box(h: [f64; 3], c: &[[f64; 3]], wide: bool) -> ([f64; 3], [f64; 3]) {
    let radius = |p: [f64; 3]| up(vec3::norm(p.map(half_ulp)));
    let w: [f64; 3] = if wide {
        let reach = up(2.0 * (radius(h) + c.iter().map(|&p| radius(p)).fold(0.0, f64::max)));
        [reach; 3]
    } else {
        h.map(|x| 2.0 * half_ulp(x))
    };
    (
        [0, 1, 2].map(|k| (h[k] - w[k]).next_down()),
        [0, 1, 2].map(|k| (h[k] + w[k]).next_up()),
    )
}

/// How far, on every axis, a vertex at `p` may end from the exact position of
/// any exact vertex that ends at it: four ulps of its largest coordinate.
fn move_cap(p: [f64; 3]) -> f64 {
    8.0 * p.map(half_ulp).into_iter().fold(0.0, f64::max)
}

impl Global {
    fn live(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.tris.len()).filter(|&f| self.alive[f])
    }

    /// Lists face `f` under its corners; called after every write of `f`.
    fn note(&mut self, f: usize) {
        for i in self.tris[f] {
            let i = i as usize;
            if self.at.len() <= i {
                self.at.resize(i + 1, vec![]);
            }
            if self.at[i].last() != Some(&(f as u32)) {
                self.at[i].push(f as u32);
            }
        }
    }

    fn index(&mut self) {
        self.at = vec![vec![]; self.v.len()];
        for f in 0..self.tris.len() {
            self.note(f);
        }
    }

    fn corners(&self, f: usize) -> [[f64; 3]; 3] {
        self.tris[f].map(|i| self.v[i as usize])
    }

    fn is_solid(&self) -> Result<bool> {
        let (m, ids) = self.mesh()?;
        Ok(ids.is_empty() || m.validate(0.0)?.summary.is_solid())
    }

    fn redirect(&mut self, gone: u32, keep: u32, kill_dup: bool) {
        self.to[gone as usize] = keep;
        for f in self.faces_at(gone) {
            let t = self.tris[f].map(|i| if i == gone { keep } else { i });
            self.tris[f] = t;
            self.note(f);
            if kill_dup && has_dup(t) {
                self.alive[f] = false;
            }
        }
    }

    /// The live faces holding vertex `v`, ascending: what a scan of
    /// [`Global::live`] for `v` finds.
    fn faces_at(&self, v: u32) -> Vec<usize> {
        let Some(list) = self.at.get(v as usize) else {
            return vec![];
        };
        let mut fs: Vec<usize> = list
            .iter()
            .map(|&f| f as usize)
            .filter(|&f| self.alive[f] && self.tris[f].contains(&v))
            .collect();
        sort_dedup(&mut fs);
        fs
    }

    /// The live faces running the directed edge `a` to `b`, ascending.
    fn running(&self, a: u32, b: u32) -> Vec<usize> {
        self.faces_at(a)
            .into_iter()
            .filter(|&x| {
                let u = self.tris[x];
                (0..3).any(|k| u[k] == a && u[(k + 1) % 3] == b)
            })
            .collect()
    }

    fn mesh_subset(&self, ids: &[usize]) -> Result<Mesh> {
        let (kept, tris, _) = compact_verts(self.v.len(), ids.iter().map(|&f| self.tris[f]));
        Mesh::new(kept.iter().map(|&i| self.v[i as usize]).collect(), tris)
    }

    /// The live faces as a mesh of the vertices they use, with the face
    /// index of each.
    fn mesh(&self) -> Result<(Mesh, Vec<usize>)> {
        let ids: Vec<usize> = self.live().collect();
        Ok((self.mesh_subset(&ids)?, ids))
    }

    /// C1: vertices with equal coordinates become one, unless two of them are
    /// copies of one exact point; then faces that repeat a vertex go.
    fn merge_equal(&mut self) -> usize {
        let mut ids: Vec<u32> = self.live().flat_map(|f| self.tris[f]).collect();
        sort_dedup(&mut ids);
        let merges = equal_coord_merges(ids, &self.v, &self.rows, &self.point);
        let merged = merges.len();
        for (gone, keep) in merges {
            self.to[gone as usize] = keep;
        }
        if merged > 0 {
            for f in 0..self.tris.len() {
                if !self.alive[f] {
                    continue;
                }
                let t = self.tris[f].map(|i| self.to[i as usize]);
                if t != self.tris[f] {
                    self.tris[f] = t;
                    self.note(f);
                }
                if has_dup(t) {
                    self.alive[f] = false;
                }
            }
        }
        merged
    }

    /// C3: removes each edge-connected component whose rounded volume is zero,
    /// or negative while `validate` reports it as an inward shell, or, with
    /// `crossing`, that holds a face of a self-intersecting, overlapping, flat
    /// or non-manifold problem, when that volume is within the bound (V) gives
    /// for rounding it, so its exact volume is too. With `crossing`, when no
    /// component goes, the same test takes each shell (edges paired into
    /// wedges, as `validate` pairs them) that `validate` reports as inward, of
    /// either sign: a sliver part left inside another shell that touches it.
    fn remove_flat_shells(&mut self, err: &[f64], crossing: bool) -> Result<usize> {
        use MeshProblemKind as K;
        let (m, ids) = self.mesh()?;
        let report = m.validate(0.0)?;
        let groups = edge_components(&self.tris, &ids);
        let (mut inward, mut troubled) = (HashSet::new(), HashSet::new());
        for p in &report.problems {
            match p.kind {
                K::InwardShell => {
                    if let Some(f) = p.face {
                        inward.insert(f as usize);
                    }
                }
                K::SelfIntersection
                | K::CoplanarOverlap
                | K::DegenerateFace
                | K::NonManifoldEdge
                | K::NonManifoldVertex => {
                    troubled.extend([p.face, p.other].into_iter().flatten().map(|f| f as usize));
                }
                _ => {}
            }
        }
        let mut removed = 0;
        let drop_if_thin = |g: &mut Global, ks: &[usize], faces: &[[u32; 3]]| -> usize {
            if shell_within_tube(&g.v, faces, |i| err[i as usize]).is_some() {
                for &k in ks {
                    g.alive[ids[k]] = false;
                }
                1
            } else {
                0
            }
        };
        for ks in &groups {
            let faces: Vec<[u32; 3]> = ks.iter().map(|&k| self.tris[ids[k]]).collect();
            let sign = shell_volume_sign(&self.v, &faces);
            let flagged = ks.iter().any(|k| inward.contains(k));
            let crossed = crossing && ks.iter().any(|k| troubled.contains(k));
            if sign == Sign::Zero || (sign == Sign::Negative && flagged) || crossed {
                removed += drop_if_thin(self, ks, &faces);
            }
        }
        if crossing && removed == 0 && !inward.is_empty() {
            let shells = Shells::new(&m, &EdgeMap::new(&m, None));
            let mut flagged: Vec<u32> = inward.iter().map(|&k| shells.of[k]).collect();
            sort_dedup(&mut flagged);
            for s in flagged.into_iter().filter(|&s| s != u32::MAX) {
                let ks: Vec<usize> = (0..ids.len()).filter(|&k| shells.of[k] == s).collect();
                if ks.len() < ids.len() {
                    let faces: Vec<[u32; 3]> = ks.iter().map(|&k| self.tris[ids[k]]).collect();
                    removed += drop_if_thin(self, &ks, &faces);
                }
            }
        }
        Ok(removed)
    }

    /// C4 for the faces around each non-manifold edge `validate` reports: any
    /// two of them on the same coordinates with opposite orientation have the
    /// copies of one exact point that tell them apart joined, so they cancel.
    /// C5 for each self-intersecting or overlapping pair `validate` reports:
    /// a corner `h` of one face whose hot box meets the other face `g`, not at
    /// a corner, is inserted into `g`, on the edge of `g` the box meets when
    /// there is one (splitting both faces on that edge), else inside `g`.
    /// Each (exact point, original face) pair is inserted at most once.
    /// Returns how many points it inserted.
    fn insert_hot_points(
        &mut self,
        report: &MeshReport,
        ids: &[usize],
        done: &mut HashSet<(u32, u32)>,
        wide: bool,
    ) -> (usize, usize) {
        use MeshProblemKind as K;
        let (mut inserted, mut collapsed) = (0, 0);
        for p in &report.problems {
            match p.kind {
                K::DegenerateFace => {
                    if let Some(f) = p.face {
                        inserted += usize::from(self.unflatten(ids[f as usize], done));
                    }
                }
                K::NonManifoldEdge => {
                    if let (Some(f), Some(e)) = (p.face, p.edge) {
                        let around = self.around(ids[f as usize], e as usize);
                        for (i, &x) in around.iter().enumerate() {
                            for &y in &around[i + 1..] {
                                collapsed += usize::from(self.join_opposite(x, y));
                            }
                        }
                    }
                }
                K::SelfIntersection | K::CoplanarOverlap => {
                    let (Some(f), Some(o)) = (p.face, p.other) else {
                        continue;
                    };
                    let (f, o) = (ids[f as usize], ids[o as usize]);
                    if self.join_opposite(f, o) {
                        collapsed += 1;
                        continue;
                    }
                    'pair: for (a, b) in [(f, o), (o, f)] {
                        if !self.alive[a] || !self.alive[b] {
                            break;
                        }
                        let (tb, cb) = (self.tris[b], self.corners(b));
                        for h in self.tris[a] {
                            let at = self.v[h as usize];
                            let key = (self.point[h as usize], self.orig[b]);
                            if tb.contains(&h) || cb.contains(&at) || done.contains(&key) {
                                continue;
                            }
                            let (lo, hi) = hot_box(at, &cb, wide);
                            if !box_meets(&cb, lo, hi) {
                                continue;
                            }
                            if let Some(k) = (0..3).find(|&k| box_meets(&[cb[k]], lo, hi)) {
                                if self.collapse(h, tb[k]) {
                                    collapsed += 1;
                                    break 'pair;
                                }
                                continue;
                            }
                            let on_edge =
                                (0..3).find(|&e| box_meets(&[cb[e], cb[(e + 1) % 3]], lo, hi));
                            if self.insert(h, b, on_edge) {
                                done.insert(key);
                                inserted += 1;
                                break 'pair;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        (inserted, collapsed)
    }

    /// C4 for faces `f` and `o` on the same three coordinates with opposite
    /// orientation whose corners differ by copies of one exact point: the
    /// copies in `o` become those of `f`, so the faces cancel. Returns whether
    /// it joined any.
    fn join_opposite(&mut self, f: usize, o: usize) -> bool {
        if !self.alive[f] || !self.alive[o] {
            return false;
        }
        let (tf, to) = (self.tris[f], self.tris[o]);
        let at = |i: u32| coord_key(self.v[i as usize]);
        let Some(k) = (0..3).find(|&k| at(to[k]) == at(tf[0])) else {
            return false;
        };
        if at(to[(k + 2) % 3]) != at(tf[1]) || at(to[(k + 1) % 3]) != at(tf[2]) {
            return false;
        }
        let pairs = [
            (tf[0], to[k]),
            (tf[1], to[(k + 2) % 3]),
            (tf[2], to[(k + 1) % 3]),
        ];
        if pairs
            .iter()
            .any(|&(x, y)| x != y && self.point[x as usize] != self.point[y as usize])
        {
            return false;
        }
        let mut joined = false;
        for (keep, gone) in pairs {
            if keep != gone {
                joined = true;
                self.redirect(gone, keep, false);
            }
        }
        joined
    }

    /// Removes each edge-connected run of flat faces and splits the edges of
    /// the faces around it at the run's vertices, ordered along the axis the
    /// run spreads most on, so the faces on either side meet edge for edge. A
    /// face is flat when its rounded corners are collinear, or when the hot
    /// box of its middle corner meets the segment of the other two; a run is
    /// removed when one of its faces is collinear or in `seeds` and every
    /// vertex's wide hot box meets the segment between its two extreme
    /// vertices.
    /// A run is put back when the edges then do not pair. Returns how many faces it
    /// removed.
    fn zip_flat_runs(&mut self, seeds: &HashSet<usize>) -> usize {
        let exact = |g: &Global, f: usize| {
            let c = g.corners(f);
            collinear3(c[0], c[1], c[2])
        };
        let flat = |g: &Global, f: usize| {
            let c = g.corners(f);
            if collinear3(c[0], c[1], c[2]) {
                return true;
            }
            let by = order_along_spread(c);
            let (lo, hi) = hot_box(c[by[1]], &[], false);
            box_meets(&[c[by[0]], c[by[2]]], lo, hi)
        };
        let flats: Vec<usize> = self.live().filter(|&f| flat(self, f)).collect();
        if flats.is_empty() {
            return 0;
        }
        let mut removed = 0;
        for ks in edge_components(&self.tris, &flats) {
            let run: Vec<usize> = ks.into_iter().map(|k| flats[k]).collect();
            if run.iter().any(|&f| !self.alive[f])
                || !run.iter().any(|&f| seeds.contains(&f) || exact(self, f))
            {
                continue;
            }
            let mut on: Vec<u32> = run.iter().flat_map(|&f| self.tris[f]).collect();
            sort_dedup(&mut on);
            let axis = spread_axis(on.iter().map(|&i| self.v[i as usize]));
            let at = |g: &Global, i: u32| g.v[i as usize][axis];
            on.sort_by(|&p, &q| at(self, p).total_cmp(&at(self, q)));
            let ends = [on[0], *on.last().expect("corners")].map(|i| self.v[i as usize]);
            if !on.iter().all(|&i| {
                let (lo, hi) = hot_box(self.v[i as usize], &ends, true);
                box_meets(&ends, lo, hi)
            }) {
                continue;
            }
            for &f in &run {
                self.alive[f] = false;
            }
            let inside: HashSet<(u32, u32)> = run
                .iter()
                .flat_map(|&f| {
                    let t = self.tris[f];
                    (0..3).map(move |k| (t[k], t[(k + 1) % 3]))
                })
                .collect();
            let around: Vec<(usize, usize)> = self
                .live()
                .filter_map(|h| {
                    let t = self.tris[h];
                    (0..3)
                        .find(|&k| inside.contains(&(t[(k + 1) % 3], t[k])))
                        .map(|k| (h, k))
                })
                .collect();
            let (mut made, mut killed) = (vec![], vec![]);
            for (h, k) in around {
                let t = self.tris[h];
                let (x, y, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                let (lo, hi) = (at(self, x).min(at(self, y)), at(self, x).max(at(self, y)));
                let mut mid: Vec<u32> = on
                    .iter()
                    .copied()
                    .filter(|&w| w != x && w != y && lo < at(self, w) && at(self, w) < hi)
                    .collect();
                if mid.is_empty() {
                    continue;
                }
                if at(self, x) > at(self, y) {
                    mid.reverse();
                }
                self.alive[h] = false;
                killed.push(h);
                let mut prev = x;
                for w in mid.into_iter().chain(std::iter::once(y)) {
                    made.push(self.push([prev, w, c], h));
                    prev = w;
                }
            }
            let line: HashSet<u32> = on.iter().copied().collect();
            let mut count: HashMap<(u32, u32), i32> = HashMap::new();
            for f in self.live() {
                let t = self.tris[f];
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    if line.contains(&a) && line.contains(&b) {
                        *count.entry(ekey(a, b)).or_default() += if a < b { 1 } else { -1 };
                    }
                }
            }
            let still_flat = made
                .iter()
                .filter(|&&f| self.alive[f] && flat(self, f))
                .count();
            if count.values().any(|&n| n != 0) || still_flat >= run.len() {
                for f in made {
                    self.alive[f] = false;
                }
                for f in run.iter().copied().chain(killed) {
                    self.alive[f] = true;
                }
                continue;
            }
            removed += run.len();
        }
        removed
    }

    /// C5 for a face `f` whose corners are collinear: its middle corner, on
    /// the segment of the other two, is inserted on that edge of the face
    /// across it, which leaves `f` with a repeated corner, so it goes.
    fn unflatten(&mut self, f: usize, done: &mut HashSet<(u32, u32)>) -> bool {
        if !self.alive[f] {
            return false;
        }
        let (t, c) = (self.tris[f], self.corners(f));
        if !collinear3(c[0], c[1], c[2]) {
            return false;
        }
        let i = order_along_spread(c)[1];
        let (m, e) = (t[i], (i + 1) % 3);
        let Some(&g) = self.running(t[(e + 1) % 3], t[e]).first() else {
            return false;
        };
        let key = (self.point[m as usize], self.orig[g]);
        if done.contains(&key) || !self.insert(m, f, Some(e)) {
            return false;
        }
        done.insert(key);
        true
    }

    /// C2: vertex `h` and vertex `c`, within each other's hot box, become one:
    /// the input vertex is kept when one of them is, else `c`. Refused for
    /// copies of one exact point, when the kept coordinates would lie past
    /// [`move_cap`] from the exact position of a vertex that ends there, and
    /// when a face would hold two copies of one exact point.
    fn collapse(&mut self, h: u32, c: u32) -> bool {
        if self.point[h as usize] == self.point[c as usize] {
            return false;
        }
        let (gone, keep) = if self.rows[h as usize].is_some() && self.rows[c as usize].is_none() {
            (c, h)
        } else {
            (h, c)
        };
        let k = self.v[keep as usize];
        let span = grow_span(
            self.span[keep as usize],
            self.span[gone as usize],
            k,
            self.v[gone as usize],
        );
        if span.iter().any(|&x| x > move_cap(k)) {
            return false;
        }
        let pk = self.point[keep as usize];
        if self.faces_at(gone).iter().any(|&f| {
            self.tris[f]
                .iter()
                .any(|&x| x != keep && x != gone && self.point[x as usize] == pk)
        }) {
            return false;
        }
        self.span[keep as usize] = span;
        self.redirect(gone, keep, true);
        true
    }

    /// The problems `validate` finds among the live faces whose bounding
    /// boxes meet `[lo, hi]`, of the kinds a change of faces inside the box
    /// can make or remove.
    fn local_problems(&self, lo: [f64; 3], hi: [f64; 3]) -> usize {
        use MeshProblemKind as K;
        let bb = Aabb { min: lo, max: hi };
        let ids: Vec<usize> = self
            .live()
            .filter(|&f| Aabb::from_points(&self.corners(f)).intersects(&bb))
            .collect();
        let Ok(r) = self.mesh_subset(&ids).and_then(|m| m.validate(0.0)) else {
            return usize::MAX;
        };
        r.problems
            .iter()
            .filter(|p| {
                matches!(
                    p.kind,
                    K::DegenerateFace
                        | K::DuplicateFace
                        | K::BoundaryEdge
                        | K::NonManifoldEdge
                        | K::InconsistentWinding
                        | K::SelfIntersection
                        | K::CoplanarOverlap
                )
            })
            .count()
    }

    /// The box of the corners of every face that differs between `self` and
    /// `next`, a copy of `self` after a local change.
    fn changed_box(&self, next: &Global) -> Option<([f64; 3], [f64; 3])> {
        let mut b = Aabb::empty();
        for f in 0..next.tris.len() {
            let old = f < self.tris.len();
            if old && self.alive[f] == next.alive[f] && self.tris[f] == next.tris[f] {
                continue;
            }
            if old && self.alive[f] {
                b = b.union(&Aabb::from_points(&self.corners(f)));
            }
            if next.alive[f] {
                b = b.union(&Aabb::from_points(&next.corners(f)));
            }
        }
        (!b.is_empty()).then_some((b.min, b.max))
    }

    /// Flips edge `e` of face `f` (from corner `e` to the next) with the one
    /// face across it.
    fn flip(&mut self, f: usize, e: usize) -> bool {
        let t = self.tris[f];
        let (p, q, m) = (t[e], t[(e + 1) % 3], t[(e + 2) % 3]);
        let &[g] = self.running(q, p).as_slice() else {
            return false;
        };
        let d = opp_vertex(self.tris[g], q);
        if d == m {
            return false;
        }
        self.alive[f] = false;
        self.alive[g] = false;
        self.push([p, d, m], f);
        self.push([d, q, m], g);
        true
    }

    /// The local changes tried for the problem pairs, flat faces and
    /// non-manifold edges of `report` (every two faces around such an edge
    /// form a pair): joins, collapses and insertions of a corner of one face
    /// into the other within its wide hot box, and flips of their edges.
    fn candidates(&self, report: &MeshReport, ids: &[usize]) -> Vec<Change> {
        use MeshProblemKind as K;
        let mut out = vec![];
        for p in &report.problems {
            let faces: Vec<usize> = match p.kind {
                K::SelfIntersection | K::CoplanarOverlap | K::DegenerateFace => {
                    problem_faces(p, ids).collect()
                }
                K::NonManifoldEdge => {
                    let (Some(f), Some(e)) = (p.face, p.edge) else {
                        continue;
                    };
                    self.around(ids[f as usize], e as usize)
                }
                _ => continue,
            };
            for &f in &faces {
                out.extend((0..3).map(|e| Change::Flip(f, e)));
            }
            for (i, &f) in faces.iter().enumerate() {
                for &o in &faces[i + 1..] {
                    self.pair_candidates(f, o, &mut out);
                }
            }
        }
        let mut seen = HashSet::new();
        out.retain(|c| seen.insert(*c));
        out
    }

    /// The live faces on the edge `e` of face `f`, `f` among them.
    fn around(&self, f: usize, e: usize) -> Vec<usize> {
        let t = self.tris[f];
        let (a, b) = (t[e], t[(e + 1) % 3]);
        self.faces_at(a)
            .into_iter()
            .filter(|&g| self.tris[g].contains(&b))
            .collect()
    }

    /// The join of faces `f` and `o`, and the collapses and insertions of a
    /// corner of one into the other within its wide hot box.
    fn pair_candidates(&self, f: usize, o: usize, out: &mut Vec<Change>) {
        out.push(Change::Join(f, o));
        for (a, b) in [(f, o), (o, f)] {
            let (tb, cb) = (self.tris[b], self.corners(b));
            for h in self.tris[a] {
                if tb.contains(&h) {
                    continue;
                }
                let (lo, hi) = hot_box(self.v[h as usize], &cb, true);
                if !box_meets(&cb, lo, hi) {
                    continue;
                }
                for k in 0..3 {
                    if box_meets(&[cb[k]], lo, hi) {
                        out.push(Change::Collapse(h, tb[k]));
                    }
                    if box_meets(&[cb[k], cb[(k + 1) % 3]], lo, hi) {
                        out.push(Change::Insert(h, b, Some(k)));
                    }
                }
                out.push(Change::Insert(h, b, None));
            }
        }
    }

    fn apply(&mut self, c: Change) -> bool {
        match c {
            Change::Flip(f, e) => self.alive[f] && self.flip(f, e),
            Change::Join(f, o) => self.join_opposite(f, o),
            Change::Collapse(h, c) => self.collapse(h, c),
            Change::Insert(h, g, e) => self.alive[g] && self.insert(h, g, e),
        }
    }

    /// Applies the change among [`Global::candidates`] that, with the
    /// cancellations it allows, lowers the count of problems most; the first
    /// such in candidate order on ties, and returns it; `None`, changing
    /// nothing, when none lowers it. Each applied change lowers the count of
    /// problems of the whole mesh by at least one, since faces outside the
    /// changed box and their pairs are the same before and after.
    fn descend(&mut self, report: &MeshReport, ids: &[usize]) -> Option<Change> {
        let mut best: Option<(usize, Change, Global)> = None;
        for c in self.candidates(report, ids) {
            let mut next = self.clone();
            if !next.apply(c) {
                continue;
            }
            cancel_pairs(&next.tris, &mut next.alive);
            let Some((lo, hi)) = self.changed_box(&next) else {
                continue;
            };
            let (before, after) = (self.local_problems(lo, hi), next.local_problems(lo, hi));
            if after < before && best.as_ref().is_none_or(|(d, ..)| before - after > *d) {
                best = Some((before - after, c, next));
            }
        }
        let (_, c, next) = best?;
        *self = next;
        Some(c)
    }

    fn push(&mut self, t: [u32; 3], like: usize) -> usize {
        let f = self.tris.len();
        self.tris.push(t);
        self.alive.push(!has_dup(t));
        self.src.push(self.src[like]);
        if !self.nrm.is_empty() {
            self.nrm.push(self.nrm[like]);
        }
        self.orig.push(self.orig[like]);
        self.note(f);
        f
    }

    /// Inserts vertex `h` into face `g`: on its edge `e` (from corner `e` to
    /// the next), splitting the one other face that runs that edge the other
    /// way too, or inside `g` when `e` is `None`. Faces that then repeat a
    /// vertex go. False when the edge has no single opposite face.
    fn insert(&mut self, h: u32, g: usize, e: Option<usize>) -> bool {
        let t = self.tris[g];
        let ph = self.point[h as usize];
        let copy = |x: u32| x != h && self.point[x as usize] == ph;
        if t.iter().any(|&x| copy(x)) {
            return false;
        }
        let (kill, new): (Vec<usize>, Vec<([u32; 3], usize)>) = match e {
            None => (
                vec![g],
                (0..3).map(|k| ([t[k], t[(k + 1) % 3], h], g)).collect(),
            ),
            Some(e) => {
                let (a, b, c) = (t[e], t[(e + 1) % 3], t[(e + 2) % 3]);
                let &[g2] = self.running(b, a).as_slice() else {
                    return false;
                };
                let d = opp_vertex(self.tris[g2], b);
                if copy(d) {
                    return false;
                }
                (
                    vec![g, g2],
                    vec![
                        ([a, h, c], g),
                        ([h, b, c], g),
                        ([b, h, d], g2),
                        ([h, a, d], g2),
                    ],
                )
            }
        };
        let has_twin = |n: [u32; 3]| {
            self.faces_at(n[0]).into_iter().any(|x| {
                let u = self.tris[x];
                (0..3).any(|k| u == [n[k], n[(k + 1) % 3], n[(k + 2) % 3]])
            })
        };
        if new
            .iter()
            .any(|&(n, _)| (e.is_none() || (n[0] != n[2] && n[1] != n[2])) && has_twin(n))
        {
            return false;
        }
        for f in kill {
            self.alive[f] = false;
        }
        for (n, like) in new {
            self.push(n, like);
        }
        true
    }
}

/// The step bound of `docs/design/rounding.md` for `v0` vertices and `f0`
/// faces: the per-shell cleanup flips each edge it did not make at most once
/// and makes at most `3 f0 / 2 + v0 f0` such edges per round, with at most
/// `f0^2 + 1` rounds; merges, collapses and cancellations each remove a
/// vertex or a face.
fn step_bound(v0: usize, f0: usize) -> usize {
    let flips = (3 * f0 / 2 + 1).saturating_add(v0.saturating_mul(f0));
    let rounds = f0.saturating_mul(f0).saturating_add(1);
    flips
        .saturating_mul(rounds)
        .saturating_add(v0)
        .saturating_add(f0)
        .saturating_add(rounds)
}

/// A rounded result, its report, and the output vertex each draft vertex
/// ended at (`None` when its faces are gone).
pub(crate) struct Rounded {
    pub mesh: Assembled,
    pub report: RoundingReport,
    /// The mesh is a solid reached within the move cap (or the draft is not
    /// closed); otherwise it is the closed mesh of the cleanup without the cap,
    /// for the error to carry.
    pub certified: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    pub ends: Vec<Option<u32>>,
}

/// The removals of flat runs over all shells for `v` vertices and `f` faces
/// that the loop allows: it counts them and takes none past this.
fn zip_bound(v: usize, f: usize) -> usize {
    f.saturating_add(v.saturating_mul(f).saturating_mul(4))
}

/// The descents over all shells for `v` vertices and `f` faces that the loop
/// allows: it counts them and takes none past this.
fn descent_bound(v: usize, f: usize) -> usize {
    v.saturating_add(f).saturating_mul(4)
}

/// The bound on the operations over all shells for `v` vertices and `f`
/// faces: at most `i = v f` insertions (one per exact point and original
/// face), each adding at most two faces; merges, collapses, cancellations and
/// removals each remove a vertex or a face of the at most `v + f + 2 i` there
/// ever are; at most [`zip_bound`] removals of flat runs, a count the loop
/// enforces; one round per insertion, collapse or removal plus the last; and
/// per descent (at most [`descent_bound`], a count the loop enforces) its
/// change, its round, and the removal of the at most two faces it adds.
fn global_step_bound(v: usize, f: usize) -> usize {
    let i = v.saturating_mul(f);
    i.saturating_mul(9)
        .saturating_add(v.saturating_mul(3))
        .saturating_add(f.saturating_mul(2))
        .saturating_add(descent_bound(v, f).saturating_mul(4))
        .saturating_add(1)
}

/// Rounds a draft to an `f64` mesh with the report of what it did. When the
/// operations cannot certify a closed draft, the result is the per-shell
/// cleanup without the move cap, a closed mesh for the error to carry, with
/// `certified` false and its report's `move_bound` raised to its `max_move`.
pub(crate) fn materialize(d: Draft, descend: bool) -> Result<Rounded> {
    if d.home.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Error::kernel(
            "non-finite: an exact coordinate of the result rounds outside the f64 range",
        ));
    }
    let (r, solid) = run(&d, true, descend)?;
    if solid || !d.closed {
        return Ok(Rounded {
            certified: true,
            ..r
        });
    }
    let (mut r, _) = run(&d, false, false)?;
    for k in 0..3 {
        r.report.move_bound[k] = r.report.move_bound[k].max(r.report.max_move[k]);
    }
    Ok(Rounded {
        certified: false,
        ..r
    })
}

/// One rounding of `d`: the per-shell cleanup, with the move cap when `cap`,
/// then, with `cap` and a closed draft that is not yet a solid, the operations
/// over all shells. Also returns whether the mesh is a solid.
fn run(d: &Draft, cap: bool, descend: bool) -> Result<(Rounded, bool)> {
    let nv = d.home.len();
    let rho: Vec<f64> = d.err.iter().map(|e| up(vec3::norm(*e))).collect();
    let rounding_bound: f64 = d
        .triangles
        .iter()
        .map(|t| {
            let r = t.iter().map(|&i| rho[i as usize]).fold(0.0f64, f64::max);
            if r == 0.0 {
                0.0
            } else {
                tube(t.map(|i| d.home[i as usize]), 2.0 * r)
            }
        })
        .sum();
    let mut report = RoundingReport {
        step_bound: step_bound(nv, d.triangles.len()),
        ..RoundingReport::default()
    };

    // Fast path for clean closed drafts: check each shell in parallel for
    // equal-coordinate merges, cancelling pairs, and flat/turned faces (using
    // the AVX2+FMA batch filter). When all shells are clean and the combined
    // output passes a single `validate(0.0)` as a solid, no coplanar fold can
    // exist either, so the per-shell and global fixups are provably no-ops.
    if cap && d.closed && !d.normal.is_empty() && !d.shells.is_empty() {
        let compact_shell = |faces: &Vec<u32>| {
            let fidx: Vec<usize> = faces.iter().map(|&f| f as usize).collect();
            let (shell, verts, _) = compact_assembled(
                &d.home,
                &d.rows,
                &d.triangles,
                &d.face_source,
                &d.normal,
                &fidx,
            );
            let point: Vec<u32> = verts.iter().map(|&i| d.point[i as usize]).collect();
            let clean = !has_equal_coord_merges(&shell.vertices, &point)
                && !has_cancel_pairs(&shell.triangles)
                && !has_flat_or_turned(&shell.vertices, &shell.triangles, &shell.normal);
            (shell, verts, clean)
        };
        let shells_data: Vec<(Assembled, Vec<u32>, bool)> = if d.shells.len() > 1 {
            d.shells.par_iter().map(compact_shell).collect()
        } else {
            d.shells.iter().map(compact_shell).collect()
        };
        if shells_data.iter().all(|(_, _, clean)| *clean) {
            let total_v: usize = shells_data.iter().map(|(s, _, _)| s.vertices.len()).sum();
            let total_f: usize = shells_data.iter().map(|(s, _, _)| s.triangles.len()).sum();
            if total_f == d.triangles.len() {
                let mut out = Assembled {
                    vertices: Vec::with_capacity(total_v),
                    triangles: Vec::with_capacity(total_f),
                    vertex_rows: Vec::with_capacity(total_v),
                    face_source: Vec::with_capacity(total_f),
                    normal: Vec::with_capacity(total_f),
                };
                let mut ends: Vec<Option<u32>> = vec![None; nv];
                for (shell, verts, _) in shells_data {
                    let base = out.vertices.len() as u32;
                    for (k, &i) in verts.iter().enumerate() {
                        ends[i as usize] = Some(base + k as u32);
                    }
                    out.vertices.extend(shell.vertices);
                    out.vertex_rows.extend(shell.vertex_rows);
                    if base == 0 {
                        out.triangles.extend(shell.triangles);
                    } else {
                        out.triangles
                            .extend(shell.triangles.iter().map(|t| t.map(|i| i + base)));
                    }
                    out.face_source.extend(shell.face_source);
                    out.normal.extend(shell.normal);
                }
                let is_solid = out.triangles.is_empty()
                    || Mesh::new(out.vertices.clone(), out.triangles.clone())?
                        .validate(0.0)?
                        .summary
                        .is_solid();
                if is_solid {
                    report.steps = d.shells.len();
                    report.step_bound = report
                        .step_bound
                        .saturating_add(global_step_bound(out.vertices.len(), out.triangles.len()));
                    assert!(
                        report.steps <= report.step_bound,
                        "rounding took {} steps, past its bound {}",
                        report.steps,
                        report.step_bound
                    );
                    report.rounded_vertices =
                        out.vertex_rows.iter().filter(|r| r.is_none()).count();
                    for (i, e) in ends.iter().enumerate() {
                        if let Some(o) = *e {
                            max_move_dist(
                                &mut report.max_move,
                                out.vertices[o as usize],
                                d.home[i],
                                d.err[i],
                            );
                        }
                    }
                    report.move_bound = [out
                        .vertices
                        .iter()
                        .map(|&p| move_cap(p))
                        .fold(0.0, f64::max); 3];
                    report.volume_bound = up(rounding_bound);
                    return Ok((
                        Rounded {
                            mesh: out,
                            report,
                            certified: true,
                            ends,
                        },
                        true,
                    ));
                }
            }
        }
    }

    let mut g = Global::default();
    let mut origin: Vec<Option<u32>> = vec![None; nv];
    let mut err_g: Vec<f64> = vec![];
    let run_shell = |faces: &Vec<u32>| {
        let fidx: Vec<usize> = faces.iter().map(|&f| f as usize).collect();
        let (shell, verts, _) = compact_assembled(
            &d.home,
            &d.rows,
            &d.triangles,
            &d.face_source,
            &d.normal,
            &fidx,
        );
        let point: Vec<u32> = verts.iter().map(|&i| d.point[i as usize]).collect();
        let err: Vec<[f64; 3]> = verts.iter().map(|&i| d.err[i as usize]).collect();
        let res = collapse_rounded(shell, &point, &err, cap);
        (verts, res)
    };
    let shell_results: Vec<_> = if d.shells.len() > 1 {
        d.shells.par_iter().map(run_shell).collect()
    } else {
        d.shells.iter().map(run_shell).collect()
    };
    let mut shell_modified = false;
    for (verts, (out, kept, fwd, c)) in shell_results {
        if c.merged > 0 || c.collapsed > 0 || c.cancelled > 0 || c.flips > 0 {
            shell_modified = true;
        }
        report.merged_vertices += c.merged;
        report.collapsed_edges += c.collapsed;
        report.cancelled_faces += c.cancelled;
        report.steps += c.merged + c.collapsed + c.cancelled / 2 + c.flips + c.rounds;
        let base = g.v.len() as u32;
        let mut best = vec![0.0f64; out.vertices.len()];
        for (k, &i) in verts.iter().enumerate() {
            if let Some(o) = fwd[k] {
                origin[i as usize] = Some(o + base);
                best[o as usize] = best[o as usize].max(rho[i as usize]);
            }
        }
        err_g.extend(best);
        g.v.extend(out.vertices);
        g.point.extend(kept);
        g.rows.extend(out.vertex_rows);
        g.tris
            .extend(out.triangles.iter().map(|t| t.map(|i| i + base)));
        g.alive.resize(g.tris.len(), true);
        g.src.extend(out.face_source);
        g.nrm.extend(out.normal);
    }
    g.to = (0..g.v.len() as u32).collect();
    g.orig = (0..g.tris.len() as u32).collect();
    g.span = vec![[0.0; 3]; g.v.len()];
    for (i, o) in origin.iter().enumerate() {
        if let Some(o) = *o {
            max_move_dist(
                &mut g.span[o as usize],
                g.v[o as usize],
                d.home[i],
                d.err[i],
            );
        }
    }
    report.step_bound = report
        .step_bound
        .saturating_add(global_step_bound(g.v.len(), g.tris.len()));
    let mut solid = if d.closed { g.is_solid()? } else { false };
    let mut global_modified = false;
    if cap && d.closed && !solid {
        g.index();
        let before = (g.clone(), report.clone());
        let mut done: HashSet<(u32, u32)> = HashSet::new();
        let (mut zips, zip_limit) = (0usize, zip_bound(g.v.len(), g.tris.len()));
        let (mut descents, descent_limit) = (0usize, descent_bound(g.v.len(), g.tris.len()));
        loop {
            let merged = g.merge_equal();
            report.merged_vertices += merged;
            let cancelled = cancel_pairs(&g.tris, &mut g.alive);
            report.cancelled_faces += cancelled;
            let removed = g.remove_flat_shells(&err_g, descend)?;
            report.removed_shells += removed;
            report.steps += merged + cancelled / 2 + removed + 1;
            let (m, ids) = g.mesh()?;
            if ids.is_empty() {
                break;
            }
            let found = m.validate(0.0)?;
            if found.summary.is_solid() {
                break;
            }
            if descents == 0 && zips < zip_limit {
                let seeds: HashSet<usize> = found
                    .problems
                    .iter()
                    .flat_map(|p| problem_faces(p, &ids))
                    .collect();
                let zipped = g.zip_flat_runs(&seeds);
                if zipped > 0 {
                    zips += 1;
                    report.cancelled_faces += zipped;
                    report.steps += 1;
                    continue;
                }
            }
            let (inserted, collapsed) = if descents == 0 {
                match g.insert_hot_points(&found, &ids, &mut done, false) {
                    (0, 0) => g.insert_hot_points(&found, &ids, &mut done, true),
                    pair => pair,
                }
            } else {
                (0, 0)
            };
            report.inserted_points += inserted;
            report.collapsed_edges += collapsed;
            report.steps += inserted + collapsed;
            if inserted + collapsed == 0 {
                if descend
                    && descents < descent_limit
                    && let Some(c) = g.descend(&found, &ids)
                {
                    descents += 1;
                    report.steps += 1;
                    match c {
                        Change::Flip(..) => report.flipped_edges += 1,
                        Change::Join(..) | Change::Collapse(..) => report.collapsed_edges += 1,
                        Change::Insert(..) => report.inserted_points += 1,
                    }
                    continue;
                }
                break;
            }
        }
        solid = g.is_solid()?;
        if !solid {
            (g, report) = before;
        } else {
            global_modified = true;
        }
    }
    assert!(
        report.steps <= report.step_bound,
        "rounding took {} steps, past its bound {}",
        report.steps,
        report.step_bound
    );
    let live: Vec<usize> = g.live().collect();
    let (out, _, new_id) = compact_assembled(&g.v, &g.rows, &g.tris, &g.src, &g.nrm, &live);
    report.rounded_vertices = out.vertex_rows.iter().filter(|r| r.is_none()).count();
    let (mut moved, mut moved_input) = (HashSet::new(), HashSet::new());
    let ends: Vec<Option<u32>> = (0..nv)
        .map(|i| {
            origin[i]
                .map(|o| resolve_rep(&g.to, o))
                .and_then(|o| new_id[o as usize])
        })
        .collect();
    for (i, e) in ends.iter().enumerate() {
        let Some(o) = *e else {
            continue;
        };
        let at = out.vertices[o as usize];
        max_move_dist(&mut report.max_move, at, d.home[i], d.err[i]);
        if at != d.home[i] {
            moved.insert(d.point[i]);
            if d.rows[i].is_some() {
                moved_input.insert(d.point[i]);
            }
        }
    }
    report.moved_vertices = moved.len();
    report.moved_input_vertices = moved_input.len();
    report.move_bound = [out
        .vertices
        .iter()
        .map(|&p| move_cap(p))
        .fold(0.0, f64::max); 3];
    let vol_delta =
        if !shell_modified && !global_modified && out.triangles.len() == d.triangles.len() {
            0.0
        } else {
            let raw: Vec<[[f64; 3]; 3]> = d
                .triangles
                .iter()
                .map(|t| t.map(|i| d.home[i as usize]))
                .collect();
            let after: Vec<[[f64; 3]; 3]> = out
                .triangles
                .iter()
                .map(|t| t.map(|i| out.vertices[i as usize]))
                .collect();
            volume_change(&raw, &after)
        };
    report.volume_bound = up(rounding_bound + vol_delta);
    Ok((
        Rounded {
            mesh: out,
            report,
            certified: solid,
            ends,
        },
        solid,
    ))
}

/// `mesh` when the rounding certified it and `validate` passes it as a solid,
/// else the `uncertified` kernel error carrying the report and the mesh.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn certify(mesh: Mesh, certified: bool, what: &str) -> Result<Mesh> {
    if certified && (mesh.is_empty() || mesh.validate(0.0)?.summary.is_solid()) {
        return Ok(mesh);
    }
    Err(Error::kernel_result(
        format!(
            "uncertified: rounding {what} to f64 left a mesh that is not a solid, and the \
             rounding operations could not certify it"
        ),
        mesh,
    )?)
}

/// Like [`certify`] when `certified` was already established by [`materialize`]
/// calling `validate(0.0)` on the exact same vertices and triangles.
pub(crate) fn certify_validated(mesh: Mesh, certified: bool, what: &str) -> Result<Mesh> {
    if certified {
        return Ok(mesh);
    }
    Err(Error::kernel_result(
        format!(
            "uncertified: rounding {what} to f64 left a mesh that is not a solid, and the \
             rounding operations could not certify it"
        ),
        mesh,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{is_closed_manifold, solid_result};

    const A: [f64; 3] = [0.0, 0.0, 0.0];
    const B: [f64; 3] = [2.0, 0.0, 0.0];
    const C: [f64; 3] = [0.0, 2.0, 0.0];
    const D: [f64; 3] = [0.0, 0.0, 2.0];

    fn shell(vertices: Vec<[f64; 3]>, triangles: Vec<[u32; 3]>) -> Assembled {
        let n = vertices.len();
        Assembled {
            face_source: (0..triangles.len() as u32).map(|f| (0, f)).collect(),
            vertices,
            triangles,
            vertex_rows: (0..n as u32).map(|i| (i < 4).then_some(i)).collect(),
            normal: vec![],
        }
    }

    fn check(out: &Assembled) {
        let m = Mesh::new(out.vertices.clone(), out.triangles.clone()).unwrap();
        assert!(is_closed_manifold(&out.triangles));
        assert!(m.validate(0.0).unwrap().summary.is_solid());
        assert_eq!(out.face_source.len(), out.triangles.len());
        assert_eq!(out.vertex_rows.len(), out.vertices.len());
    }

    #[test]
    fn vertices_that_round_together_become_one() {
        let s = shell(
            vec![A, B, C, D, D],
            vec![
                [0, 2, 1],
                [0, 1, 3],
                [0, 3, 2],
                [1, 2, 4],
                [1, 4, 3],
                [2, 3, 4],
            ],
        );
        let (out, _, _, _) = collapse_rounded(s, &[0, 1, 2, 3, 4], &[[0.0; 3]; 5], true);
        check(&out);
        assert_eq!(out.triangles.len(), 4);
        assert_eq!(out.vertex_rows, [Some(0), Some(2), Some(1), Some(3)]);
    }

    #[test]
    fn a_sliver_folded_onto_its_coplanar_neighbour_is_split_away() {
        let m = [1.0, 0.01, 0.0];
        let s = shell(
            vec![A, B, C, D, m],
            vec![
                [0, 2, 1],
                [0, 1, 4],
                [0, 4, 3],
                [4, 1, 3],
                [0, 3, 2],
                [1, 2, 3],
            ],
        );
        let before = Mesh::new(s.vertices.clone(), s.triangles.clone()).unwrap();
        assert!(!before.validate(0.0).unwrap().summary.is_solid());
        let (out, _, _, _) = collapse_rounded(s, &[0, 1, 2, 3, 4], &[[0.0; 3]; 5], true);
        check(&out);
        assert_eq!(out.triangles.len(), 6);
    }

    #[test]
    fn a_face_with_collinear_rounded_corners_leaves_a_result_open() {
        let v = vec![
            [60.0, 16.0, 0.0],
            [60.72727272741031, 15.41818181797862, 0.0],
            [60.0, 15.200000000186265, 0.0],
            [62.66666666662786, 16.0, 0.0],
            [62.66666666732635, 16.0, 0.0],
            [62.66666666709352, 16.0, 3.7255176721373573e-10],
            [60.0, 16.0, 4.705882354479968],
            [60.0, 15.362549800425768, 0.9561752990377386],
        ];
        let t = vec![
            [0, 1, 2],
            [0, 3, 1],
            [0, 4, 3],
            [4, 0, 5],
            [5, 0, 6],
            [7, 0, 2],
            [7, 6, 0],
            [4, 5, 3],
            [3, 5, 1],
            [5, 6, 7],
            [2, 1, 7],
            [7, 1, 5],
        ];
        let m = Mesh::new(v, t).unwrap();
        assert!(is_closed_manifold(m.triangles()));
        assert!(!m.validate(0.0).unwrap().summary.is_closed);
        let Err(Error::Kernel { report, mesh, .. }) = solid_result(m.clone(), true, "it") else {
            panic!("an open result must be a kernel error");
        };
        assert!(!report.unwrap().summary.is_closed);
        assert_eq!(*mesh.unwrap(), m);
    }

    #[test]
    fn copies_of_one_exact_point_stay_apart() {
        let s = shell(vec![A, B, C, D, D], vec![[0, 2, 1], [0, 1, 3], [1, 2, 4]]);
        let (out, _, _, _) = collapse_rounded(s, &[0, 1, 2, 3, 3], &[[0.0; 3]; 5], true);
        assert_eq!((out.vertices.len(), out.triangles.len()), (5, 3));
    }

    #[test]
    fn faces_with_collinear_corners_are_split_away() {
        let m = [1.0, 0.0, 0.0];
        let s = shell(
            vec![A, B, C, D, m],
            vec![
                [0, 2, 1],
                [0, 1, 4],
                [0, 4, 3],
                [4, 1, 3],
                [0, 3, 2],
                [1, 2, 3],
            ],
        );
        let (out, _, _, _) = collapse_rounded(s, &[0, 1, 2, 3, 4], &[[0.0; 3]; 5], true);
        check(&out);
        assert_eq!(out.triangles.len(), 6);
        let area = |t: &[u32; 3]| {
            let p = t.map(|i| out.vertices[i as usize]);
            !collinear3(p[0], p[1], p[2])
        };
        assert!(out.triangles.iter().all(area));
        assert!(out.face_source.contains(&(0, 0)));
    }

    #[test]
    fn flips_on_rounded_points_end_and_keep_the_shell_closed() {
        let v: Vec<[f64; 3]> = vec![
            [700078.4443665423, 7499882.444366542, 327.3486700859249],
            [700078.2071804033, 7499882.207180403, 327.261322566267],
            [700078.7188038859, 7499882.718803885, 327.44973594655903],
            [700078.7188038859, 7499882.718803885, 327.44973594659086],
            [700079.3243227224, 7499883.324322722, 327.5160718666926],
            [700080.9600533535, 7499884.960053354, 327.6952697543524],
            [700080.9600533535, 7499884.960053354, 327.6952697543533],
            [700077.787231901, 7499881.787231901, 327.1547302266305],
            [700080.9600533535, 7499884.960053354, 327.69526975435275],
            [700075.0, 7499879.0, 326.31824503651836],
            [700075.0, 7499879.0, 326.1635151547103],
            [700076.9973626635, 7499880.997362663, 326.7991542135016],
            [700077.6132896044, 7499881.613289604, 326.99516629889933],
            [700077.8357285517, 7499881.835728551, 327.05523173366186],
            [700077.8815485869, 7499881.881548587, 327.0733674685544],
            [700078.3691364272, 7499882.3691364275, 327.10634971351146],
            [700078.3796673589, 7499882.379667359, 327.1022548467648],
            [700078.4260729539, 7499882.426072954, 327.12142251730654],
            [700079.972448509, 7499883.972448509, 327.4942443004887],
            [700075.3512054217, 7499879.351205422, 327.06499324347294],
            [700075.0, 7499879.0, 326.31824503656975],
            [700075.3512054217, 7499879.351205422, 327.0649932434694],
            [700077.7872319008, 7499881.787231901, 327.15473022662326],
            [700077.7872319008, 7499881.787231901, 327.1547302266264],
            [700077.7872319008, 7499881.787231901, 327.154730226627],
            [700075.3512054224, 7499879.351205423, 327.0649932435096],
            [700075.3512054217, 7499879.351205422, 327.06499324347385],
            [700077.787231901, 7499881.787231901, 327.1547302266468],
            [700077.787231901, 7499881.787231901, 327.1547302266412],
            [700077.6395250404, 7499881.639525041, 327.3048681992224],
            [700077.618429519, 7499881.618429519, 327.32631093261244],
            [700075.3512054217, 7499879.351205422, 327.06499324347294],
            [700080.9600533532, 7499884.960053354, 327.6952697543287],
            [700079.3243227208, 7499883.324322721, 327.51607186652836],
            [700078.2071804032, 7499882.207180403, 327.2613225663012],
            [700078.2071804032, 7499882.207180403, 327.26132256629705],
            [700078.4443665423, 7499882.444366542, 327.3486700860085],
            [700077.6395250404, 7499881.639525041, 327.30486819922487],
            [700077.787231901, 7499881.787231901, 327.15473022669346],
            [700077.787231901, 7499881.787231901, 327.15473022667715],
            [700078.2071804032, 7499882.207180403, 327.2613225662874],
            [700078.2071804032, 7499882.207180403, 327.2613225662879],
            [700078.2071804032, 7499882.207180403, 327.26132256628745],
            [700078.7188038857, 7499882.718803885, 327.44973594659166],
            [700077.7872319008, 7499881.787231901, 327.1547302266699],
        ];
        let t: Vec<[u32; 3]> = vec![
            [0, 1, 2],
            [2, 1, 3],
            [3, 1, 4],
            [4, 1, 5],
            [4, 5, 6],
            [7, 5, 1],
            [7, 8, 5],
            [9, 10, 7],
            [10, 11, 7],
            [11, 12, 7],
            [7, 12, 13],
            [7, 13, 14],
            [7, 14, 15],
            [15, 16, 17],
            [7, 15, 17],
            [7, 17, 18],
            [7, 18, 8],
            [9, 19, 20],
            [20, 19, 21],
            [9, 22, 19],
            [22, 23, 19],
            [9, 7, 22],
            [22, 7, 24],
            [19, 25, 26],
            [19, 23, 25],
            [7, 27, 28],
            [25, 29, 30],
            [28, 24, 7],
            [29, 25, 23],
            [31, 19, 26],
            [32, 4, 6],
            [32, 33, 4],
            [34, 35, 1],
            [34, 1, 0],
            [36, 34, 0],
            [31, 21, 19],
            [30, 29, 37],
            [38, 7, 39],
            [38, 27, 7],
            [39, 7, 40],
            [40, 7, 41],
            [42, 40, 41],
            [41, 7, 35],
            [35, 7, 1],
            [33, 32, 34],
            [43, 33, 36],
            [36, 33, 34],
            [21, 31, 20],
            [31, 26, 20],
            [26, 25, 20],
            [25, 44, 20],
            [44, 25, 37],
            [25, 30, 37],
            [12, 11, 44],
            [10, 9, 11],
            [9, 20, 11],
            [11, 20, 44],
            [13, 12, 44],
            [14, 13, 44],
            [38, 39, 44],
            [39, 14, 44],
            [40, 15, 14],
            [40, 14, 39],
            [42, 15, 40],
            [42, 16, 15],
            [35, 17, 41],
            [34, 17, 35],
            [34, 32, 18],
            [17, 34, 18],
            [18, 5, 8],
            [5, 18, 32],
            [5, 32, 6],
            [17, 16, 42],
            [17, 42, 41],
            [43, 3, 33],
            [33, 3, 4],
            [43, 2, 3],
            [36, 0, 43],
            [43, 0, 2],
            [37, 23, 22],
            [37, 22, 44],
            [29, 23, 37],
            [44, 22, 24],
            [44, 24, 28],
            [44, 28, 38],
            [38, 28, 27],
        ];
        let point: Vec<u32> = vec![
            291, 1, 420, 422, 441, 446, 449, 17, 447, 18, 5, 286, 287, 290, 304, 312, 314, 316,
            362, 19, 89, 259, 272, 273, 275, 267, 265, 281, 279, 277, 269, 263, 443, 442, 355, 358,
            292, 270, 285, 301, 306, 310, 308, 86, 92,
        ];
        let n = v.len();
        let s = Assembled {
            face_source: (0..t.len() as u32).map(|f| (0, f)).collect(),
            vertices: v,
            triangles: t,
            vertex_rows: vec![None; n],
            normal: vec![],
        };
        assert!(is_closed_manifold(&s.triangles));
        let (out, kept, _, _) = collapse_rounded(s, &point, &vec![[0.0; 3]; point.len()], true);
        assert!(is_closed_manifold(&out.triangles));
        assert_eq!(kept.len(), out.vertices.len());
    }
}

/// Exact checks of a rounding's report against the exact result, with
/// rationals.
#[cfg(test)]
pub(crate) mod checks {
    use num_rational::BigRational as Q;

    use super::*;
    use crate::arrangement::Arrangement;
    use crate::hp;
    use crate::ops::{self, Shell};

    pub(crate) fn pair(name: &str) -> (Mesh, Mesh) {
        let path = format!(
            "{}/tests/data/rounding/{name}.txt",
            env!("CARGO_MANIFEST_DIR")
        );
        let text = std::fs::read_to_string(&path).expect("reduced case");
        let mut lines = text.lines();
        let mut read = || {
            let head: Vec<usize> = lines
                .next()
                .expect("header")
                .split(' ')
                .skip(1)
                .map(|x| x.parse().expect("count"))
                .collect();
            let row = |l: &str| -> Vec<f64> {
                l.split(' ').map(|x| x.parse().expect("number")).collect()
            };
            let v: Vec<[f64; 3]> = (0..head[0])
                .map(|_| {
                    let p = row(lines.next().expect("vertex"));
                    [p[0], p[1], p[2]]
                })
                .collect();
            let t: Vec<[u32; 3]> = (0..head[1])
                .map(|_| {
                    let p = row(lines.next().expect("face"));
                    [p[0] as u32, p[1] as u32, p[2] as u32]
                })
                .collect();
            Mesh::new(v, t).expect("mesh")
        };
        let a = read();
        (a, read())
    }

    fn q(x: f64) -> Q {
        Q::from_float(x).expect("finite")
    }

    fn det(a: &[Q; 3], b: &[Q; 3], c: &[Q; 3]) -> Q {
        &a[0] * (&b[1] * &c[2] - &b[2] * &c[1])
            + &a[1] * (&b[2] * &c[0] - &b[0] * &c[2])
            + &a[2] * (&b[0] * &c[1] - &b[1] * &c[0])
    }

    fn abs(x: Q) -> Q {
        if x < q(0.0) { -x } else { x }
    }

    /// Rounds the exact result of `pieces` and checks, in exact arithmetic,
    /// that every exact vertex ends within `max_move <= move_bound` of its
    /// exact position, within half an ulp unless counted as moved, and that
    /// `|vol(out) - vol(exact)| <= volume_bound`.
    pub(crate) fn rounded_exactly(arr: &Arrangement, pieces: &[Shell]) -> Rounded {
        let d = ops::draft(arr, pieces);
        let exact: Vec<[Q; 3]> = d
            .point
            .iter()
            .map(|&p| hp::rational(&arr.pts[p as usize]))
            .collect();
        let six = q(6.0);
        let vol_exact = d.triangles.iter().fold(q(0.0), |acc, t| {
            acc + det(
                &exact[t[0] as usize],
                &exact[t[1] as usize],
                &exact[t[2] as usize],
            )
        }) / &six;
        let (home, rows, point) = (d.home.clone(), d.rows.clone(), d.point.clone());
        let r = materialize(d, false).expect("finite");
        let out = &r.mesh.vertices;
        let vol_out = r.mesh.triangles.iter().fold(q(0.0), |acc, t| {
            let c = t.map(|i| out[i as usize].map(q));
            acc + det(&c[0], &c[1], &c[2])
        }) / &six;
        assert!(
            abs(vol_out - vol_exact) <= q(r.report.volume_bound),
            "volume bound {}",
            r.report.volume_bound
        );
        let mut moved = HashSet::new();
        let mut moved_input = HashSet::new();
        for (i, e) in r.ends.iter().enumerate() {
            let Some(o) = e else { continue };
            let at = out[*o as usize];
            for k in 0..3 {
                let dist = abs(q(at[k]) - &exact[i][k]);
                assert!(dist <= q(r.report.max_move[k]), "max_move axis {k}");
                assert!(r.report.max_move[k] <= r.report.move_bound[k]);
                if at == home[i] {
                    assert!(
                        dist <= q(half_ulp(at[k])),
                        "unmoved vertex past half an ulp"
                    );
                }
            }
            if at != home[i] {
                moved.insert(point[i]);
                if rows[i].is_some() {
                    moved_input.insert(point[i]);
                }
            }
        }
        assert_eq!(r.report.moved_vertices, moved.len());
        assert_eq!(r.report.moved_input_vertices, moved_input.len());
        assert!(r.report.steps <= r.report.step_bound);
        r
    }

    pub(crate) const REDUCED: [&str; 9] = [
        "clipped_boxes",
        "pit_pushback",
        "touching_slivers",
        "runaway_union",
        "runaway_intersection",
        "runaway_difference",
        "runaway_difference_reversed",
        "rotated_stopes",
        "crosscut_chain",
    ];

    fn ulp_prisms() -> (Mesh, Mesh) {
        let faces = vec![
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ];
        let prism = |half: f64, bottom: f64| {
            let mut v = vec![];
            for top in [false, true] {
                for y in [-half, half] {
                    for x in [-half, half] {
                        v.push([x, y, if top { 5.0 + x / 4.0 + y / 2.0 } else { bottom }]);
                    }
                }
            }
            v
        };
        let a = Mesh::new(prism(10.0, -10.0), faces.clone()).expect("prism");
        let mut v = prism(6.0, -5.0);
        v[4][2] = v[4][2].next_up();
        (a, Mesh::new(v, faces).expect("prism"))
    }

    fn booleans_round_within_their_bounds(a: &Mesh, b: &Mesh) {
        let arr = crate::arrangement::build(a, b).expect("arrangement");
        for op in [ops::Op::Union, ops::Op::Intersection, ops::Op::Difference] {
            let kept = ops::kept(&arr, op).expect("classified");
            rounded_exactly(&arr, &ops::shells(&arr, &kept).expect("shells"));
        }
    }

    #[test]
    fn prisms_whose_caps_differ_by_one_ulp_round_within_their_bounds() {
        let (a, b) = ulp_prisms();
        booleans_round_within_their_bounds(&a, &b);
        booleans_round_within_their_bounds(&b, &a);
    }

    #[test]
    fn reduced_cases_round_within_their_bounds() {
        for name in REDUCED {
            let (a, b) = pair(name);
            booleans_round_within_their_bounds(&a, &b);
        }
    }

    /// Six times the exact volume of the exact result of `pieces`.
    fn exact_volume6(arr: &Arrangement, pieces: &[Shell]) -> Q {
        let d = ops::draft(arr, pieces);
        let exact: Vec<[Q; 3]> = d
            .point
            .iter()
            .map(|&p| hp::rational(&arr.pts[p as usize]))
            .collect();
        d.triangles.iter().fold(q(0.0), |acc, t| {
            acc + det(
                &exact[t[0] as usize],
                &exact[t[1] as usize],
                &exact[t[2] as usize],
            )
        })
    }

    fn volume6(m: &Mesh) -> Q {
        m.triangles().iter().fold(q(0.0), |acc, t| {
            let c = t.map(|i| m.vertices()[i as usize].map(q));
            acc + det(&c[0], &c[1], &c[2])
        })
    }

    /// The public booleans of every reduced case, conforming included, are
    /// solids within `volume_bound` of the exact result of the inputs as
    /// given, and leave the inputs as they were.
    #[test]
    fn public_booleans_of_reduced_cases_stay_within_their_bounds() {
        let mut cases: Vec<(Mesh, Mesh)> = REDUCED.iter().map(|n| pair(n)).collect();
        cases.push(ulp_prisms());
        for (a, b) in cases {
            let (a0, b0) = (a.clone(), b.clone());
            let arr = crate::arrangement::build(&a, &b).expect("arrangement");
            for op in [ops::Op::Union, ops::Op::Intersection, ops::Op::Difference] {
                let kept = ops::kept(&arr, op).expect("classified");
                let exact = exact_volume6(&arr, &ops::shells(&arr, &kept).expect("shells"));
                let r = ops::boolean(&a, &b, op, &ops::BooleanOptions::default()).expect("solid");
                assert!(
                    r.mesh.is_empty() || r.mesh.validate(0.0).expect("report").summary.is_solid()
                );
                let gap = abs(volume6(&r.mesh) - exact);
                assert!(gap <= q(6.0 * r.rounding.volume_bound), "{op:?}");
                assert!(r.rounding.steps <= r.rounding.step_bound);
                for k in 0..3 {
                    assert!(r.rounding.max_move[k] <= r.rounding.move_bound[k]);
                }
            }
            assert_eq!((a, b), (a0, b0));
        }
    }

    #[test]
    fn reduced_clip_rounds_within_its_bounds() {
        let (pit, ground) = pair("square_pit_tilted_ground");
        let arr = crate::arrangement::build(&pit, &ground).expect("arrangement");
        for piece in crate::clip::pieces(&arr).expect("pieces") {
            let r = rounded_exactly(&arr, &ops::shells(&arr, &piece).expect("shells"));
            let m = Mesh::new(r.mesh.vertices, r.mesh.triangles).expect("mesh");
            assert!(m.validate(0.0).expect("report").summary.is_solid());
        }
    }
}

#[cfg(test)]
mod operations {
    use super::*;
    use crate::ops::is_closed_manifold;

    const A: [f64; 3] = [0.0, 0.0, 0.0];
    const B: [f64; 3] = [2.0, 0.0, 0.0];
    const C: [f64; 3] = [0.0, 2.0, 0.0];
    const D: [f64; 3] = [0.0, 0.0, 2.0];
    const TETRA: [[u32; 3]; 4] = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];

    fn global(v: Vec<[f64; 3]>, tris: Vec<[u32; 3]>, point: Vec<u32>) -> Global {
        let n = v.len();
        let f = tris.len();
        let mut g = Global {
            span: vec![[0.0; 3]; n],
            rows: (0..n as u32).map(|i| (i < 4).then_some(i)).collect(),
            to: (0..n as u32).collect(),
            point,
            v,
            src: vec![(0, 0); f],
            nrm: vec![],
            alive: vec![true; f],
            orig: (0..f as u32).collect(),
            tris,
            at: vec![],
        };
        g.index();
        g
    }

    fn live(g: &Global) -> Vec<[u32; 3]> {
        g.live().map(|f| g.tris[f]).collect()
    }

    /// A tetrahedron whose bottom face has a rounded point `E` an ulp across
    /// edge `AB`, joined to the three bottom corners: the sliver `B A E`
    /// folds over the other two faces. Each descent lowers the problem count
    /// and the last leaves a solid.
    #[test]
    fn descents_lower_the_problem_count_until_none_does() {
        let e = [1.0, -1e-16, 0.0];
        let mut g = global(
            vec![A, B, C, D, e],
            vec![
                [0, 1, 3],
                [0, 3, 2],
                [1, 2, 3],
                [0, 2, 4],
                [2, 1, 4],
                [1, 0, 4],
            ],
            vec![0, 1, 2, 3, 4],
        );
        let problems = |g: &Global| {
            let (m, ids) = g.mesh().unwrap();
            (m.validate(0.0).unwrap(), ids)
        };
        let (mut found, mut ids) = problems(&g);
        assert!(!found.summary.is_solid());
        let mut steps = 0;
        let mut count = found.problems.len();
        while g.descend(&found, &ids).is_some() {
            cancel_pairs(&g.tris, &mut g.alive);
            (found, ids) = problems(&g);
            assert!(found.problems.len() < count);
            count = found.problems.len();
            steps += 1;
            assert!(steps <= descent_bound(5, 6));
        }
        assert!(found.summary.is_solid(), "{:?}", found.summary);
        assert!(is_closed_manifold(&live(&g)));
        assert!(g.descend(&found, &ids).is_none());
    }

    #[test]
    fn boxes_meet_triangles_and_segments_exactly() {
        let t = [A, B, C];
        assert!(box_meets(&t, [0.5, 0.5, -1.0], [0.6, 0.6, 1.0]));
        assert!(!box_meets(&t, [0.5, 0.5, 0.1], [0.6, 0.6, 1.0]));
        assert!(box_meets(&t, [1.0, 1.0, 0.0], [2.0, 2.0, 0.0]));
        assert!(!box_meets(
            &t,
            [1.0, 1.0, 0.0].map(f64::next_up),
            [2.0, 2.0, 0.0]
        ));
        assert!(box_meets(&[A, D], [-1.0, -1.0, 1.0], [0.0, 0.0, 1.0]));
        assert!(!box_meets(
            &[A, D],
            [0.0f64.next_up(), -1.0, 0.0],
            [1.0, 1.0, 1.0]
        ));
    }

    #[test]
    fn a_point_inserted_inside_a_face_keeps_the_shell_closed() {
        let e = [0.5, 0.5, 0.0];
        let mut g = global(vec![A, B, C, D, e], TETRA.to_vec(), vec![0, 1, 2, 3, 4]);
        assert!(g.insert(4, 0, None));
        assert!(is_closed_manifold(&live(&g)));
        assert_eq!(live(&g).len(), 6);
        assert!(g.orig[4..].iter().all(|&o| o == 0));
    }

    #[test]
    fn a_point_inserted_on_an_edge_splits_both_faces() {
        let e = [1.0, 0.0, 0.0];
        let mut g = global(vec![A, B, C, D, e], TETRA.to_vec(), vec![0, 1, 2, 3, 4]);
        assert!(g.insert(4, 1, Some(0)));
        assert!(is_closed_manifold(&live(&g)));
        assert_eq!(live(&g).len(), 6);
        assert!(live(&g).iter().all(|t| !(t.contains(&0) && t.contains(&1))));
    }

    #[test]
    fn the_vertex_index_finds_what_a_scan_finds() {
        let e = [1.0, 0.0, 0.0];
        let f = [1.0000000000000002, 0.0, 0.0];
        let mut g = global(
            vec![A, B, C, D, e, f],
            TETRA.to_vec(),
            vec![0, 1, 2, 3, 4, 5],
        );
        let agrees = |g: &Global| {
            (0..g.v.len() as u32).all(|v| {
                let scan: Vec<usize> = g.live().filter(|&x| g.tris[x].contains(&v)).collect();
                g.faces_at(v) == scan
            })
        };
        assert!(agrees(&g));
        assert!(g.insert(4, 1, Some(0)));
        assert!(agrees(&g));
        assert!(g.insert(5, 0, None));
        assert!(agrees(&g));
        let flipped = (0..g.tris.len()).any(|x| g.alive[x] && (0..3).any(|k| g.flip(x, k)));
        assert!(flipped);
        assert!(agrees(&g));
        assert!(g.collapse(5, 4));
        assert!(agrees(&g));
        g.merge_equal();
        assert!(agrees(&g));
    }

    #[test]
    fn inserting_the_far_corner_on_an_edge_flips_it() {
        let m = [1.0, 1.0, 0.0];
        let tris = vec![
            [0, 2, 1],
            [1, 2, 4],
            [0, 1, 3],
            [0, 3, 2],
            [1, 4, 3],
            [4, 2, 3],
        ];
        let mut g = global(vec![A, B, C, D, m], tris, vec![0, 1, 2, 3, 4]);
        assert!(g.insert(4, 0, Some(1)));
        assert!(is_closed_manifold(&live(&g)));
        assert_eq!(live(&g).len(), 6);
    }

    #[test]
    fn collapses_keep_input_vertices_and_refuse_copies_and_long_moves() {
        let near = [B[0].next_up(), B[1], B[2]];
        let tris = vec![[0, 2, 4], [0, 4, 3], [0, 3, 2], [4, 2, 3]];
        let mut g = global(vec![A, B, C, D, near], tris.clone(), vec![0, 1, 2, 3, 4]);
        assert!(g.collapse(4, 1));
        assert_eq!(g.to[4], 1);
        assert!(is_closed_manifold(&live(&g)));
        assert!(live(&g).iter().all(|t| !t.contains(&4)));
        let mut g = global(vec![A, B, C, D, near], tris.clone(), vec![0, 1, 2, 3, 1]);
        assert!(!g.collapse(4, 1));
        let far = [2.001, 0.0, 0.0];
        let mut g = global(vec![A, B, C, D, far], tris, vec![0, 1, 2, 3, 4]);
        assert!(!g.collapse(4, 1));
    }

    #[test]
    fn the_step_bounds_grow_polynomially_and_saturate() {
        assert!(global_step_bound(10, 20) >= 5 * 10 * 20);
        assert_eq!(global_step_bound(usize::MAX, 2), usize::MAX);
        assert!(step_bound(10, 20) > 20 * 20);
    }
}
