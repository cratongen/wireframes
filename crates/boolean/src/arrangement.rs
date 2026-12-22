//! Arrangement of two triangle meshes: exact pairwise intersections with
//! implicit points, global exact point identity, and a conforming constrained
//! triangulation of every intersected face.

use std::cmp::Ordering;
use std::sync::OnceLock;

use rayon::prelude::*;
use wireframes_core::exact;
use wireframes_core::predicates::{Sign, kept_axes, projection_axis, side_of_plane};
use wireframes_core::tolerance::{canonical, key3};
use wireframes_core::{Bvh, Error, Mesh, Result};

use crate::hp::{self, Plane, Pt};
use crate::triangulate::{PtGeom, cdt};
use crate::util::{FxHashMap, ekey, pack_edge, sort_dedup};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Loc {
    V(u8),
    E(u8),
    I,
}

pub(crate) struct Face {
    pub c: [[f64; 3]; 3],
    pub v: [u32; 3],
    pub drop: usize,
    pub mesh: u8,
    pub index: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Sub {
    pub v: [u32; 3],
    pub face: u32,
}

pub(crate) struct Arrangement {
    pub pts: Vec<Pt>,
    /// Vertex count of each input; point ids `0..n0` are mesh 0's vertices,
    /// `n0..n0 + n1` mesh 1's, later ids are intersection points.
    pub n_vert: [usize; 2],
    /// Face count of each input; face ids `0..f0` are mesh 0's faces,
    /// `f0..f0 + f1` mesh 1's.
    pub n_face: [usize; 2],
    /// The point lies on both inputs.
    pub touched: Vec<bool>,
    pub faces: Vec<Face>,
    planes: Vec<OnceLock<Box<Plane>>>,
    pub bvhs: [Bvh; 2],
    /// Per face, the faces of the other mesh that are coplanar with it and meet it.
    pub coplanar: Vec<Vec<u32>>,
    pub subs: Vec<Sub>,
}

struct PairOut {
    pts: Vec<(Pt, Loc, Loc)>,
    segs: Vec<[usize; 2]>,
    coplanar: bool,
}

fn loc_in(p: &Pt, c: &[[f64; 3]; 3], drop: usize) -> Loc {
    let z = [0, 1, 2]
        .map(|e| hp::orient2d(&Pt::E(c[e]), &Pt::E(c[(e + 1) % 3]), p, drop) == Sign::Zero);
    match (z[0], z[1], z[2]) {
        (true, true, _) => Loc::V(1),
        (_, true, true) => Loc::V(2),
        (true, _, true) => Loc::V(0),
        (true, _, _) => Loc::E(0),
        (_, true, _) => Loc::E(1),
        (_, _, true) => Loc::E(2),
        _ => Loc::I,
    }
}

fn inside_closed(p: &Pt, c: &[[f64; 3]; 3], drop: usize, s: Sign) -> bool {
    (0..3).all(|e| {
        let o = hp::orient2d(&Pt::E(c[e]), &Pt::E(c[(e + 1) % 3]), p, drop);
        o == Sign::Zero || o == s
    })
}

fn orient_of(c: &[[f64; 3]; 3], drop: usize) -> Sign {
    Sign::of(wireframes_core::predicates::orient2d_axis(
        c[0], c[1], c[2], drop,
    ))
}

/// Points of triangle `c` on the plane of the other triangle, given the signs
/// of its corners against that plane.
fn plane_section(c: &[[f64; 3]; 3], s: [Sign; 3], other: &Plane) -> Vec<(Pt, Loc)> {
    let mut out = Vec::with_capacity(2);
    for i in 0..3 {
        if s[i] == Sign::Zero {
            out.push((Pt::E(c[i]), Loc::V(i as u8)));
        }
        let j = (i + 1) % 3;
        if s[i].times(s[j]) == Sign::Negative {
            out.push((Pt::lpi(c[i], c[j], other), Loc::E(i as u8)));
        }
    }
    out
}

/// An axis along which the intersection line `(pt.n x pg.n)` is provably
/// nonzero, preferring the largest component. Uses an `f64` interval bound on
/// `pt.n_f64 x pg.n_f64` and falls back to `exact::cross` only if all three
/// components are uncertain.
#[inline]
fn intersection_axis(pt: &Plane, pg: &Plane) -> usize {
    let mut vals = [0.0f64; 3];
    let mut bounds = [f64::INFINITY; 3];
    let mut ok = [false; 3];
    for k in 0..3 {
        let (i, j) = kept_axes(k);
        let p1 = pt.n_f64[i] * pg.n_f64[j];
        let p2 = pt.n_f64[j] * pg.n_f64[i];
        let d = p1 - p2;
        let e1 = pt.n_f64[i].abs() * pg.n_err[j]
            + pg.n_f64[j].abs() * pt.n_err[i]
            + pt.n_err[i] * pg.n_err[j];
        let e2 = pt.n_f64[j].abs() * pg.n_err[i]
            + pg.n_f64[i].abs() * pt.n_err[j]
            + pt.n_err[j] * pg.n_err[i];
        let bound = ((e1 + e2) + f64::EPSILON * (p1.abs() + p2.abs() + d.abs()))
            * (1.0 + 32.0 * f64::EPSILON)
            + 12.0 * f64::MIN_POSITIVE;
        vals[k] = d.abs();
        bounds[k] = bound;
        ok[k] = bound.is_finite() && vals[k] > bound;
    }
    if let Some(bk) = (0..3)
        .filter(|&k| ok[k])
        .max_by(|&a, &b| vals[a].total_cmp(&vals[b]))
    {
        let win_lo = vals[bk] - bounds[bk];
        if (0..3).all(|k| k == bk || (bounds[k].is_finite() && vals[k] + bounds[k] < win_lo)) {
            return bk;
        }
    }
    let dir = exact::cross(pt.normal_exp(), pg.normal_exp());
    (0..3)
        .filter(|&k| dir[k].sign() != Sign::Zero)
        .max_by(|&a, &b| dir[a].estimate().abs().total_cmp(&dir[b].estimate().abs()))
        .expect("planes are not parallel")
}

fn pair(
    t: &Face,
    g: &Face,
    plane_t: &OnceLock<Box<Plane>>,
    plane_g: &OnceLock<Box<Plane>>,
) -> Option<PairOut> {
    let st = t.c.map(|p| side_of_plane(p, g.c[0], g.c[1], g.c[2]));
    if st.iter().all(|s| *s == Sign::Zero) {
        return coplanar_pair(t, g);
    }
    if st[0] != Sign::Zero && st.iter().all(|s| *s == st[0]) {
        return None;
    }
    let sg = g.c.map(|p| side_of_plane(p, t.c[0], t.c[1], t.c[2]));
    if sg[0] != Sign::Zero && sg.iter().all(|s| *s == sg[0]) {
        return None;
    }
    let pt = plane_t.get_or_init(|| Box::new(Plane::new(t.c)));
    let pg = plane_g.get_or_init(|| Box::new(Plane::new(g.c)));
    let k = intersection_axis(pt, pg);
    let sort = |mut v: Vec<(Pt, Loc)>| {
        v.sort_by(|a, b| hp::cmp_axis(&a.0, &b.0, k));
        v
    };
    let a = sort(plane_section(&t.c, st, pg));
    let b = sort(plane_section(&g.c, sg, pt));
    let (a0, a1) = (&a[0], &a[a.len() - 1]);
    let (b0, b1) = (&b[0], &b[b.len() - 1]);
    let pick = |x: &(Pt, Loc), y: &(Pt, Loc), want_max: bool| -> (Pt, Loc, Loc) {
        match hp::cmp_axis(&x.0, &y.0, k) {
            Ordering::Equal => (x.0.clone(), x.1, y.1),
            o if (o == Ordering::Greater) == want_max => {
                (x.0.clone(), x.1, loc_in(&x.0, &g.c, g.drop))
            }
            _ => (y.0.clone(), loc_in(&y.0, &t.c, t.drop), y.1),
        }
    };
    let (lo, hi) = (pick(a0, b0, true), pick(a1, b1, false));
    match hp::cmp_axis(&lo.0, &hi.0, k) {
        Ordering::Greater => None,
        Ordering::Equal => Some(PairOut {
            pts: vec![lo],
            segs: vec![],
            coplanar: false,
        }),
        Ordering::Less => Some(PairOut {
            pts: vec![lo, hi],
            segs: vec![[0, 1]],
            coplanar: false,
        }),
    }
}

fn coplanar_pair(t: &Face, g: &Face) -> Option<PairOut> {
    let drop = t.drop;
    let (s_t, s_g) = (orient_of(&t.c, drop), orient_of(&g.c, drop));
    let mut pts: Vec<(Pt, Loc, Loc)> = vec![];
    for i in 0..3 {
        let p = Pt::E(t.c[i]);
        if inside_closed(&p, &g.c, drop, s_g) {
            let l = loc_in(&p, &g.c, drop);
            pts.push((p, Loc::V(i as u8), l));
        }
    }
    for j in 0..3 {
        let p = Pt::E(g.c[j]);
        if inside_closed(&p, &t.c, drop, s_t) {
            let l = loc_in(&p, &t.c, drop);
            if !matches!(l, Loc::V(_)) {
                pts.push((p, l, Loc::V(j as u8)));
            }
        }
    }
    let o = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| orient_of(&[a, b, c], drop);
    for i in 0..3 {
        let (p0, p1) = (t.c[i], t.c[(i + 1) % 3]);
        for j in 0..3 {
            let (q0, q1) = (g.c[j], g.c[(j + 1) % 3]);
            if o(q0, q1, p0).times(o(q0, q1, p1)) == Sign::Negative
                && o(p0, p1, q0).times(o(p0, p1, q1)) == Sign::Negative
            {
                pts.push((
                    Pt::cross2d(p0, p1, q0, q1, drop),
                    Loc::E(i as u8),
                    Loc::E(j as u8),
                ));
            }
        }
    }
    if pts.is_empty() {
        return None;
    }
    let mut idx: Vec<usize> = (0..pts.len()).collect();
    idx.sort_by(|&a, &b| hp::cmp_proj(&pts[a].0, &pts[b].0, drop));
    let or = |a: usize, b: usize, c: usize| hp::orient2d(&pts[a].0, &pts[b].0, &pts[c].0, drop);
    let mut hull: Vec<usize> = vec![];
    for seq in [idx.clone(), idx.iter().rev().copied().collect()] {
        let start = hull.len();
        for p in seq {
            while hull.len() >= start + 2
                && or(hull[hull.len() - 2], hull[hull.len() - 1], p) != Sign::Positive
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    let segs = match hull.len() {
        0 | 1 => vec![],
        2 => vec![[hull[0], hull[1]]],
        n => (0..n).map(|i| [hull[i], hull[(i + 1) % n]]).collect(),
    };
    Some(PairOut {
        pts,
        segs,
        coplanar: true,
    })
}

fn cmp_pts(a: &Pt, b: &Pt) -> Ordering {
    match (a, b) {
        (Pt::E(x), Pt::E(y)) => x
            .map(canonical)
            .partial_cmp(&y.map(canonical))
            .expect("finite"),
        _ => hp::cmp_lex(a, b),
    }
}

/// Subdivides every face of `a` and `b` along their mutual intersection.
/// Both meshes must have no degenerate faces.
pub(crate) fn build(a: &Mesh, b: &Mesh) -> Result<Arrangement> {
    let n_vert = [a.n_vertices(), b.n_vertices()];
    let n_face = [a.n_faces(), b.n_faces()];
    let n_input = n_vert[0] + n_vert[1];
    let mut pts: Vec<Pt> = Vec::with_capacity(n_input);
    pts.extend(a.vertices().iter().chain(b.vertices()).map(|p| Pt::E(*p)));
    let mut canon: Vec<u32> = vec![0; n_input];
    let mut first: FxHashMap<[u64; 3], u32> =
        FxHashMap::with_capacity_and_hasher(n_input, Default::default());
    for (i, p) in a.vertices().iter().chain(b.vertices()).enumerate() {
        canon[i] = *first.entry(key3(*p)).or_insert(i as u32);
    }
    let mut touched = vec![false; n_input];
    for i in n_vert[0]..n_input {
        if (canon[i] as usize) < n_vert[0] {
            touched[i] = true;
            touched[canon[i] as usize] = true;
        }
    }

    let build_faces = |m: usize, mesh: &Mesh, off: u32| -> Result<Vec<Face>> {
        let label = if m == 0 { "a" } else { "b" };
        mesh.triangles()
            .par_iter()
            .enumerate()
            .map(|(f, t)| {
                let c = mesh.corners(f as u32);
                let drop = projection_axis(c)
                    .ok_or_else(|| Error::invalid(format!("{label} face {f} is degenerate")))?;
                Ok(Face {
                    c,
                    v: t.map(|i| canon[(i + off) as usize]),
                    drop,
                    mesh: m as u8,
                    index: f as u32,
                })
            })
            .collect()
    };
    let ((faces_a, faces_b), (bvh_a, bvh_b)) = rayon::join(
        || {
            rayon::join(
                || build_faces(0, a, 0),
                || build_faces(1, b, n_vert[0] as u32),
            )
        },
        || {
            rayon::join(
                || Bvh::from_owned(a.face_aabbs()),
                || Bvh::from_owned(b.face_aabbs()),
            )
        },
    );
    let mut faces = faces_a?;
    faces.extend(faces_b?);

    let fa = n_face[0];
    let nf = faces.len();
    let planes: Vec<OnceLock<Box<Plane>>> = (0..nf).map(|_| OnceLock::new()).collect();
    let mut outs: Vec<(usize, usize, PairOut)> = bvh_a.par_pairs(&bvh_b, |i, j| {
        let i = i as usize;
        let j = fa + j as usize;
        pair(&faces[i], &faces[j], &planes[i], &planes[j]).map(|o| (i, j, o))
    });
    outs.par_sort_unstable_by_key(|&(i, j, _)| (i, j));

    let mut ids: Vec<Vec<u32>> = Vec::with_capacity(outs.len());
    for (t, g, o) in &outs {
        let v = o
            .pts
            .iter()
            .map(|(p, lt, lg)| match (lt, lg) {
                (Loc::V(k), _) => faces[*t].v[*k as usize],
                (_, Loc::V(k)) => faces[*g].v[*k as usize],
                _ => {
                    pts.push(p.clone());
                    canon.push(canon.len() as u32);
                    touched.push(false);
                    pts.len() as u32 - 1
                }
            })
            .collect();
        ids.push(v);
    }

    if pts.len() > n_input {
        let rounded: Vec<[f64; 3]> = pts[n_input..].par_iter().map(Pt::to_f64).collect();
        let mut order: Vec<u32> = Vec::with_capacity(pts.len() - n_input);
        for (k, r) in rounded.iter().enumerate() {
            let idx = n_input + k;
            if let Some(&j) = first.get(&key3(*r))
                && cmp_pts(&pts[idx], &pts[j as usize]) == Ordering::Equal
            {
                canon[idx] = j;
                continue;
            }
            order.push(idx as u32);
        }
        order.par_sort_by(|&x, &y| cmp_pts(&pts[x as usize], &pts[y as usize]).then(x.cmp(&y)));
        for w in order.windows(2) {
            if cmp_pts(&pts[w[0] as usize], &pts[w[1] as usize]) == Ordering::Equal {
                canon[w[1] as usize] = canon[w[0] as usize];
            }
        }
    }
    for v in ids.iter_mut() {
        for i in v.iter_mut() {
            *i = canon[*i as usize];
            touched[*i as usize] = true;
        }
    }

    let mut on_edge: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
    let mut extras: Vec<Vec<u32>> = vec![vec![]; nf];
    let mut segs: Vec<Vec<[u32; 2]>> = vec![vec![]; nf];
    let mut coplanar: Vec<Vec<u32>> = vec![vec![]; nf];
    for ((t, g, o), v) in outs.iter().zip(&ids) {
        for (k, (_, lt, lg)) in o.pts.iter().enumerate() {
            for (f, l) in [(*t, lt), (*g, lg)] {
                match l {
                    Loc::V(_) => {}
                    Loc::E(e) => {
                        let fv = faces[f].v;
                        let e = *e as usize;
                        on_edge
                            .entry(pack_edge(fv[e], fv[(e + 1) % 3]))
                            .or_default()
                            .push(v[k]);
                    }
                    Loc::I => extras[f].push(v[k]),
                }
            }
        }
        for s in &o.segs {
            let (p, q) = (v[s[0]], v[s[1]]);
            if p != q {
                segs[*t].push([p, q]);
                segs[*g].push([p, q]);
            }
        }
        if o.coplanar {
            coplanar[*t].push(*g as u32);
            coplanar[*g].push(*t as u32);
        }
    }

    let active_faces: Vec<usize> = if on_edge.is_empty() {
        (0..nf)
            .filter(|&f| !extras[f].is_empty() || !segs[f].is_empty())
            .collect()
    } else {
        (0..nf)
            .into_par_iter()
            .filter(|&f| {
                !extras[f].is_empty() || !segs[f].is_empty() || {
                    let fv = faces[f].v;
                    on_edge.contains_key(&pack_edge(fv[0], fv[1]))
                        || on_edge.contains_key(&pack_edge(fv[1], fv[2]))
                        || on_edge.contains_key(&pack_edge(fv[2], fv[0]))
                }
            })
            .collect()
    };

    let active_subs: Vec<Option<Vec<Sub>>> = active_faces
        .par_iter()
        .map(|&f| {
            let face = &faces[f];
            let mut f_extras = extras[f].clone();
            for e in 0..3 {
                if let Some(list) = on_edge.get(&pack_edge(face.v[e], face.v[(e + 1) % 3])) {
                    f_extras.extend_from_slice(list);
                }
            }
            sort_dedup(&mut f_extras);
            f_extras.retain(|p| !face.v.contains(p));
            let mut f_segs = segs[f].clone();
            for s in f_segs.iter_mut() {
                let (a, b) = ekey(s[0], s[1]);
                *s = [a, b];
            }
            sort_dedup(&mut f_segs);
            let interior_seg = f_segs
                .iter()
                .any(|s| !(0..3).any(|e| ekey(face.v[e], face.v[(e + 1) % 3]) == (s[0], s[1])));
            if f_extras.is_empty() && !interior_seg {
                return Ok(None);
            }
            let mut local: Vec<u32> = Vec::with_capacity(3 + f_extras.len());
            local.extend_from_slice(&face.v);
            local.extend_from_slice(&f_extras);
            let lsegs: Vec<[u32; 2]> = if local.len() <= 16 {
                f_segs
                    .iter()
                    .map(|s| {
                        [
                            local.iter().position(|&g| g == s[0]).expect("local") as u32,
                            local.iter().position(|&g| g == s[1]).expect("local") as u32,
                        ]
                    })
                    .collect()
            } else {
                let mut pos: FxHashMap<u32, u32> =
                    FxHashMap::with_capacity_and_hasher(local.len(), Default::default());
                for (i, &g) in local.iter().enumerate() {
                    pos.insert(g, i as u32);
                }
                f_segs.iter().map(|s| [pos[&s[0]], pos[&s[1]]]).collect()
            };
            let geom = PtGeom {
                pts: &pts,
                ids: Some(&local),
                drop: face.drop,
            };
            let c = cdt(&geom, local.len() as u32, &lsegs).map_err(|e| {
                Error::kernel(format!(
                    "arrangement failed on {} face {}: {e}",
                    if face.mesh == 0 { "a" } else { "b" },
                    face.index
                ))
            })?;
            let flip = orient_of(&face.c, face.drop) == Sign::Negative;
            Ok(Some(
                c.tris
                    .iter()
                    .map(|t| {
                        let g = t.map(|i| local[i as usize]);
                        Sub {
                            v: if flip { [g[0], g[2], g[1]] } else { g },
                            face: f as u32,
                        }
                    })
                    .collect(),
            ))
        })
        .collect::<Result<_>>()?;

    let extra_subs: usize = active_subs
        .iter()
        .filter_map(|o| o.as_ref().map(|v| v.len().saturating_sub(1)))
        .sum();
    let mut subs = Vec::with_capacity(nf + extra_subs);
    let mut ai = 0usize;
    for (f, face) in faces.iter().enumerate() {
        if ai < active_faces.len() && active_faces[ai] == f {
            if let Some(list) = &active_subs[ai] {
                subs.extend_from_slice(list);
            } else {
                subs.push(Sub {
                    v: face.v,
                    face: f as u32,
                });
            }
            ai += 1;
        } else {
            subs.push(Sub {
                v: face.v,
                face: f as u32,
            });
        }
    }
    Ok(Arrangement {
        pts,
        n_vert,
        n_face,
        touched,
        faces,
        planes,
        bvhs: [bvh_a, bvh_b],
        coplanar,
        subs,
    })
}

impl Arrangement {
    /// Exact plane of face `f`, built lazily on first demand.
    #[inline]
    pub(crate) fn plane(&self, f: usize) -> &Plane {
        self.planes[f].get_or_init(|| Box::new(Plane::new(self.faces[f].c)))
    }

    /// Outward `f64` normal of face `f` without forcing `Plane::new` on
    /// untouched faces.
    #[inline]
    pub(crate) fn face_normal_f64(&self, f: usize) -> [f64; 3] {
        if let Some(pl) = self.planes[f].get() {
            pl.normal_f64()
        } else {
            hp::face_normal_f64(self.faces[f].c)
        }
    }

    /// Whether sub-triangle `s` lies inside a coplanar face of the other mesh,
    /// and if so whether that face has the same orientation.
    pub(crate) fn on_other(&self, s: &Sub) -> Option<bool> {
        let coplanar = &self.coplanar[s.face as usize];
        if coplanar.is_empty() {
            return None;
        }
        let f = &self.faces[s.face as usize];
        for &g in coplanar {
            let g = &self.faces[g as usize];
            let sg = orient_of(&g.c, f.drop);
            if s.v
                .iter()
                .all(|&p| inside_closed(&self.pts[p as usize], &g.c, f.drop, sg))
            {
                return Some(orient_of(&f.c, f.drop) == sg);
            }
        }
        None
    }

    /// The original input row of a point, as an index into the vertex rows
    /// of `a` followed by those of `b`; `None` for intersection points.
    pub(crate) fn source_row(&self, p: u32) -> Option<u32> {
        ((p as usize) < self.n_vert[0] + self.n_vert[1]).then_some(p)
    }
}
