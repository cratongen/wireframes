use std::ops::ControlFlow;

use rayon::prelude::*;
use wireframes_core::intersect::point_in_triangle;
use wireframes_core::predicates::{
    Sign, orient2d, orient2d_robust, orient3d_robust, point_in_robust_range, side_of_plane,
};
use wireframes_core::topology::ray_crosses_h;
use wireframes_core::vec3::{add, cross, dot, face_normal, norm, normalize, scale, sub};
use wireframes_core::{Aabb, Error, Mesh, Result, validate_with_bvh};

use crate::distance::ClosestFeature;
use crate::ray::{Line, Param};
use crate::{Blocks, Interval, SurfaceIndex, Trace};

/// Sign agrees with signed distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i8)]
pub enum Location {
    Inside = -1,
    Boundary = 0,
    Outside = 1,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FaceLoc {
    Miss,
    Cross,
    Boundary,
}

#[inline]
fn orient2d_sign(a: [f64; 2], b: [f64; 2], p: [f64; 2], use_robust: bool) -> Sign {
    if use_robust {
        Sign::of(orient2d_robust(a, b, p))
    } else {
        Sign::of(orient2d(a, b, p))
    }
}

#[inline]
fn side_of_plane_sign(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    use_robust: bool,
) -> Sign {
    if use_robust {
        Sign::of(orient3d_robust(a, b, c, p)).flip()
    } else {
        side_of_plane(p, a, b, c)
    }
}

#[inline]
fn perturb_tie(a: [f64; 2], b: [f64; 2]) -> Sign {
    if a[1] > b[1] {
        Sign::Positive
    } else if a[1] < b[1] {
        Sign::Negative
    } else if b[0] > a[0] {
        Sign::Positive
    } else if b[0] < a[0] {
        Sign::Negative
    } else {
        Sign::Zero
    }
}

/// Fused exact `Boundary` and perturbed `+z` ray crossing check for one
/// non-degenerate face `c` with precomputed XY orientation `s_xy`.
/// Caller guarantees `min_x <= p[0] <= max_x`, `min_y <= p[1] <= max_y`,
/// and `p[2] <= max_z`.
#[inline]
pub(crate) fn locate_face(p: [f64; 3], c: [[f64; 3]; 3], s_xy: i8, use_robust: bool) -> FaceLoc {
    let min_z = c[0][2].min(c[1][2]).min(c[2][2]);
    if s_xy == 0 {
        if p[2] < min_z {
            return FaceLoc::Miss;
        }
        if side_of_plane_sign(p, c[0], c[1], c[2], use_robust) != Sign::Zero {
            return FaceLoc::Miss;
        }
        return if point_in_triangle(p, c) {
            FaceLoc::Boundary
        } else {
            FaceLoc::Miss
        };
    }
    let s = if s_xy > 0 {
        Sign::Positive
    } else {
        Sign::Negative
    };
    let opp = s.flip();
    let q = [p[0], p[1]];
    let a = [c[0][0], c[0][1]];
    let b = [c[1][0], c[1][1]];
    let d = [c[2][0], c[2][1]];

    let o0 = orient2d_sign(a, b, q, use_robust);
    if o0 == opp {
        return FaceLoc::Miss;
    }
    let o1 = orient2d_sign(b, d, q, use_robust);
    if o1 == opp {
        return FaceLoc::Miss;
    }
    let o2 = orient2d_sign(d, a, q, use_robust);
    if o2 == opp {
        return FaceLoc::Miss;
    }

    // `q` is in/on the closed 2D triangle. If `p[2] < min_z`, `p` is provably
    // strictly below the triangle plane, so `side_of_plane` is provably `opp`.
    if p[2] >= min_z {
        let sp = side_of_plane_sign(p, c[0], c[1], c[2], use_robust);
        if sp == Sign::Zero {
            return FaceLoc::Boundary;
        }
        if sp == s {
            return FaceLoc::Miss;
        }
    }
    if (o0 == Sign::Zero && perturb_tie(a, b) != s)
        || (o1 == Sign::Zero && perturb_tie(b, d) != s)
        || (o2 == Sign::Zero && perturb_tie(d, a) != s)
    {
        return FaceLoc::Miss;
    }
    FaceLoc::Cross
}

fn compute_s_xy(faces: &[[[f64; 3]; 3]], robust: bool) -> Vec<i8> {
    let eval = |c: &[[f64; 3]; 3]| {
        let a = [c[0][0], c[0][1]];
        let b = [c[1][0], c[1][1]];
        let d = [c[2][0], c[2][1]];
        orient2d_sign(a, b, d, robust).to_i8()
    };
    if faces.len() >= 4096 {
        faces.par_iter().map(eval).collect()
    } else {
        faces.iter().map(eval).collect()
    }
}

fn build_edge_tags(
    mesh: &Mesh,
    faces: &[[[f64; 3]; 3]],
) -> (Vec<[i8; 3]>, Vec<[u32; 3]>, Vec<[f64; 3]>) {
    let nf = faces.len();
    let nv = mesh.n_vertices();
    let tris = mesh.triangles();

    let unit_norm = |c: &[[f64; 3]; 3]| {
        let n = face_normal(*c);
        let l = norm(n);
        if l > 0.0 && l.is_finite() {
            scale(n, 1.0 / l)
        } else {
            [0.0; 3]
        }
    };
    let face_unit_normals: Vec<[f64; 3]> = if nf >= 4096 {
        faces.par_iter().map(unit_norm).collect()
    } else {
        faces.iter().map(unit_norm).collect()
    };

    let mut counts = vec![0u32; nv + 1];
    for t in tris {
        counts[t[0].min(t[1]) as usize + 1] += 1;
        counts[t[1].min(t[2]) as usize + 1] += 1;
        counts[t[2].min(t[0]) as usize + 1] += 1;
    }
    for i in 0..nv {
        counts[i + 1] += counts[i];
    }
    let mut cursor = counts[..nv].to_vec();
    let mut entries = vec![(0u32, 0u32); 3 * nf];
    for (f, t) in tris.iter().enumerate() {
        let base = 3 * f as u32;
        let pairs = [
            (t[0], t[1], base),
            (t[1], t[2], base + 1),
            (t[2], t[0], base + 2),
        ];
        for (u, v, he) in pairs {
            let lo = u.min(v) as usize;
            let hi = u.max(v);
            let pos = cursor[lo] as usize;
            entries[pos] = (hi, he);
            cursor[lo] += 1;
        }
    }

    let mut face_edge_sign = vec![[0i8; 3]; nf];
    let mut face_edge_adj = vec![[u32::MAX; 3]; nf];

    let mut pair_edge = |he1: u32, he2: u32| {
        let f1 = (he1 / 3) as usize;
        let e1 = (he1 % 3) as usize;
        let f2 = (he2 / 3) as usize;
        let e2 = (he2 % 3) as usize;
        if f1 == f2 {
            return;
        }
        face_edge_adj[f1][e1] = f2 as u32;
        face_edge_adj[f2][e2] = f1 as u32;

        let n1 = face_unit_normals[f1];
        let n2 = face_unit_normals[f2];
        if n1 == [0.0; 3] || n2 == [0.0; 3] {
            return;
        }
        if 1.0 + dot(n1, n2) < 1e-4 {
            return;
        }
        let c1 = faces[f1];
        let ea = c1[e1];
        let eb = c1[(e1 + 1) % 3];
        let e_vec = sub(eb, ea);
        let e_len = norm(e_vec);
        if !(e_len > 0.0 && e_len.is_finite()) {
            return;
        }
        let e_dir = scale(e_vec, 1.0 / e_len);
        let sin_d = dot(cross(n1, n2), e_dir);
        if sin_d.abs() < 1e-4 {
            return;
        }
        let c2_third = faces[f2][(e2 + 2) % 3];
        let d_plane = dot(n1, sub(c2_third, ea));
        let sp = Sign::of(orient3d_robust(c1[0], c1[1], c1[2], c2_third)).flip();
        let tag = if sin_d > 0.0 && d_plane < 0.0 && sp == Sign::Negative {
            1i8
        } else if sin_d < 0.0 && d_plane > 0.0 && sp == Sign::Positive {
            -1i8
        } else {
            0i8
        };
        face_edge_sign[f1][e1] = tag;
        face_edge_sign[f2][e2] = tag;
    };

    for v in 0..nv {
        let start = counts[v] as usize;
        let end = counts[v + 1] as usize;
        let bucket = &mut entries[start..end];
        let len = bucket.len();
        if len < 2 {
            continue;
        }
        if len <= 8 {
            let mut used = 0u8;
            for i in 0..len {
                if (used & (1 << i)) != 0 {
                    continue;
                }
                let hi = bucket[i].0;
                let mut match_idx = usize::MAX;
                let mut count = 1usize;
                for j in (i + 1)..len {
                    if bucket[j].0 == hi {
                        used |= 1 << j;
                        match_idx = j;
                        count += 1;
                    }
                }
                if count == 2 {
                    pair_edge(bucket[i].1, bucket[match_idx].1);
                }
            }
        } else {
            bucket.sort_unstable_by_key(|&(hi, _)| hi);
            let mut i = 0;
            while i < len {
                let hi = bucket[i].0;
                let mut j = i + 1;
                while j < len && bucket[j].0 == hi {
                    j += 1;
                }
                if j - i == 2 {
                    pair_edge(bucket[i].1, bucket[i + 1].1);
                }
                i = j;
            }
        }
    }

    (face_edge_sign, face_edge_adj, face_unit_normals)
}

pub struct SolidIndex {
    pub(crate) surface: SurfaceIndex,
    pub(crate) s_xy: Vec<i8>,
    has_edge_tags: bool,
    face_edge_sign: Vec<[i8; 3]>,
    face_edge_adj: Vec<[u32; 3]>,
    face_unit_normals: Vec<[f64; 3]>,
}

impl SolidIndex {
    /// `InvalidMesh { context: "solid" }` unless `validate(0.0)` says it is a solid
    /// or it has no faces (the empty solid, which contains nothing).
    pub fn new(solid: &Mesh) -> Result<SolidIndex> {
        let (report, bvh) = validate_with_bvh(solid, 0.0)?;
        if solid.n_faces() > 0 && !report.summary.is_solid() {
            return Err(Error::InvalidMesh {
                context: "solid".into(),
                report: Box::new(report),
            });
        }
        let surface = SurfaceIndex::from_validated_solid(solid, bvh, solid.n_faces() > 0);
        let s_xy = compute_s_xy(&surface.faces, surface.coords_in_robust_range);
        let has_edge_tags = solid.n_faces() > 0
            && report.summary.touching_shell_edges == 0
            && surface.coords_in_robust_range;
        let (face_edge_sign, face_edge_adj, face_unit_normals) = if has_edge_tags {
            build_edge_tags(&surface.mesh, &surface.faces)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        Ok(SolidIndex {
            surface,
            s_xy,
            has_edge_tags,
            face_edge_sign,
            face_edge_adj,
            face_unit_normals,
        })
    }

    pub fn mesh(&self) -> &Mesh {
        &self.surface.mesh
    }

    /// Exact: `Boundary` on any closed face, else parity of the `+z` ray with
    /// plan ties broken by symbolic perturbation. `p` must be finite.
    pub fn locate(&self, p: [f64; 3]) -> Location {
        let Some(bounds) = self.surface.bvh.bounds() else {
            return Location::Outside;
        };
        if !bounds.contains(p) {
            return Location::Outside;
        }
        let use_robust = self.surface.coords_in_robust_range && point_in_robust_range(p);
        let mut odd = false;
        let res = self.surface.bvh.ray_pos_z_until(p, |f| {
            match locate_face(
                p,
                self.surface.faces[f as usize],
                self.s_xy[f as usize],
                use_robust,
            ) {
                FaceLoc::Boundary => ControlFlow::Break(()),
                FaceLoc::Cross => {
                    odd = !odd;
                    ControlFlow::Continue(())
                }
                FaceLoc::Miss => ControlFlow::Continue(()),
            }
        });
        if res.is_break() {
            Location::Boundary
        } else if odd {
            Location::Inside
        } else {
            Location::Outside
        }
    }

    /// Exact `+z` location evaluated against a pre-queried superset of faces
    /// covering the `+z` ray from `p`.
    pub(crate) fn locate_in_faces(&self, p: [f64; 3], faces: &[u32]) -> Location {
        let use_robust = self.surface.coords_in_robust_range && point_in_robust_range(p);
        let mut odd = false;
        for &f in faces {
            let c = self.surface.faces[f as usize];
            let max_z = c[0][2].max(c[1][2]).max(c[2][2]);
            if p[2] > max_z {
                continue;
            }
            let min_x = c[0][0].min(c[1][0]).min(c[2][0]);
            let max_x = c[0][0].max(c[1][0]).max(c[2][0]);
            if p[0] < min_x || p[0] > max_x {
                continue;
            }
            let min_y = c[0][1].min(c[1][1]).min(c[2][1]);
            let max_y = c[0][1].max(c[1][1]).max(c[2][1]);
            if p[1] < min_y || p[1] > max_y {
                continue;
            }
            match locate_face(p, c, self.s_xy[f as usize], use_robust) {
                FaceLoc::Boundary => return Location::Boundary,
                FaceLoc::Cross => odd = !odd,
                FaceLoc::Miss => {}
            }
        }
        if odd {
            Location::Inside
        } else {
            Location::Outside
        }
    }

    /// Inside or outside for the exact point of `line` at `t`, which must not
    /// lie on the surface.
    pub(crate) fn locate_on_line(&self, line: &Line, t: &Param) -> Location {
        let (x, w) = line.point_h(t);
        let est = line.at(t.value());
        let o = line.origin();
        let m = (0..3).fold(0.0f64, |m, k| m.max(o[k].abs() + est[k].abs()));
        let pad = 64.0 * f64::EPSILON * m + f64::MIN_POSITIVE;
        let column = Aabb {
            min: [est[0] - pad, est[1] - pad, est[2] - pad],
            max: [est[0] + pad, est[1] + pad, f64::INFINITY],
        };
        let mut odd = false;
        self.surface.bvh.query(&column, |f| {
            if ray_crosses_h(self.surface.faces[f as usize], &x, &w) {
                odd = !odd;
            }
        });
        if odd {
            Location::Inside
        } else {
            Location::Outside
        }
    }

    pub fn locate_all(&self, points: &[[f64; 3]]) -> Vec<Location> {
        points.par_iter().map(|&p| self.locate(p)).collect()
    }

    /// `boundary_inside` treats the solid as a closed set, otherwise as open.
    pub fn contains_all(&self, points: &[[f64; 3]], boundary_inside: bool) -> Vec<bool> {
        points
            .par_iter()
            .map(|&p| match self.locate(p) {
                Location::Inside => true,
                Location::Boundary => boundary_inside,
                Location::Outside => false,
            })
            .collect()
    }

    #[inline]
    fn signed_distance_one(&self, p: [f64; 3]) -> f64 {
        let Some(bounds) = self.surface.bvh.bounds() else {
            return f64::INFINITY;
        };
        if !bounds.contains(p) {
            return self.surface.distance_one(p).max(f64::MIN_POSITIVE);
        }
        let Some(nd) = self.surface.nearest_for_signed_distance(p) else {
            return f64::INFINITY;
        };
        let d = nd.d2.sqrt();
        if nd.d2 > 0.0 && d.is_finite() {
            let c = self.surface.faces[nd.face as usize];
            let rel_scale = c
                .iter()
                .flat_map(|v| [0, 1, 2].map(|k| (v[k] - p[k]).abs()))
                .fold(0.0f64, f64::max);
            if d > 1e-9 * rel_scale {
                match nd.feature {
                    ClosestFeature::Interior(min_bary) if min_bary > 1e-6 => {
                        if nd.top[1].0 > (1.0 + 1e-9) * nd.d2 {
                            let use_robust =
                                self.surface.coords_in_robust_range && point_in_robust_range(p);
                            match side_of_plane_sign(p, c[0], c[1], c[2], use_robust) {
                                Sign::Positive => return d.max(f64::MIN_POSITIVE),
                                Sign::Negative => return -d.max(f64::MIN_POSITIVE),
                                Sign::Zero => {}
                            }
                        }
                    }
                    ClosestFeature::Edge(e, t)
                        if self.has_edge_tags && t > 1e-6 && t < 1.0 - 1e-6 =>
                    {
                        let es = self.face_edge_sign[nd.face as usize][e as usize];
                        if es != 0 {
                            let adj = self.face_edge_adj[nd.face as usize][e as usize];
                            let other_d2 = if nd.top[1].1 == adj {
                                nd.top[2].0
                            } else {
                                nd.top[1].0
                            };
                            if other_d2 > (1.0 + 1e-9) * nd.d2 {
                                let v = [-nd.q[0], -nd.q[1], -nd.q[2]];
                                let n1 = self.face_unit_normals[nd.face as usize];
                                let n2 = self.face_unit_normals[adj as usize];
                                let ea = c[e as usize];
                                let eb = c[(e as usize + 1) % 3];
                                let e_dir = normalize(sub(eb, ea));
                                let t1 = cross(n1, e_dir);
                                let t2 = cross(e_dir, n2);
                                let margin = 1e-6 * d;
                                if dot(v, t1) < -margin
                                    && dot(v, t2) < -margin
                                    && dot(v, add(n1, n2)) * (es as f64) > margin
                                {
                                    return if es > 0 {
                                        d.max(f64::MIN_POSITIVE)
                                    } else {
                                        -d.max(f64::MIN_POSITIVE)
                                    };
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // An off-surface point whose distance rounds to 0 keeps its sign.
        match self.locate(p) {
            Location::Boundary => 0.0,
            Location::Inside => -d.max(f64::MIN_POSITIVE),
            Location::Outside => d.max(f64::MIN_POSITIVE),
        }
    }

    /// Negative inside, 0 on the boundary.
    pub fn signed_distance(&self, points: &[[f64; 3]]) -> Vec<f64> {
        points
            .par_iter()
            .map(|&p| self.signed_distance_one(p))
            .collect()
    }

    pub fn block_fraction(&self, blocks: &Blocks) -> Result<Vec<f64>> {
        crate::fraction::fractions(self, blocks)
    }

    pub fn trace_intervals(&self, trace: &Trace) -> Result<Vec<Interval>> {
        crate::trace::intervals(self, trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use wireframes_core::fixtures;
    use wireframes_core::topology::locate_point;

    #[test]
    fn locate_on_faces_edges_and_vertices() {
        let s = SolidIndex::new(&fixtures::cube()).unwrap();
        use Location::*;
        for (p, want) in [
            ([0.5, 0.5, 0.5], Inside),
            ([0.5, 0.5, 1.0], Boundary),
            ([1.0, 0.5, 0.5], Boundary),
            ([1.0, 1.0, 0.5], Boundary),
            ([1.0, 1.0, 1.0], Boundary),
            ([0.0, 0.0, 0.0], Boundary),
            ([0.5, 0.5, 0.0], Boundary),
            ([0.5, 0.5, -0.5], Outside),
            ([1.0, 1.0, -0.5], Outside),
            ([0.0, 0.5, -0.5], Outside),
            ([0.5, 0.5, 1.5], Outside),
            ([1.5, 0.5, 0.5], Outside),
            ([0.5, 0.5, 0.5f64.next_up()], Inside),
            ([1f64.next_up(), 0.5, 0.5], Outside),
        ] {
            assert_eq!(s.locate(p), want, "{p:?}");
        }
        let c = s.contains_all(&[[1.0, 0.5, 0.5], [0.5; 3]], true);
        assert_eq!(c, [true, true]);
        let c = s.contains_all(&[[1.0, 0.5, 0.5], [0.5; 3]], false);
        assert_eq!(c, [false, true]);
    }

    #[test]
    fn signed_distance_of_a_cube() {
        let s = SolidIndex::new(&fixtures::cube()).unwrap();
        let d = s.signed_distance(&[[0.5, 0.5, 0.25], [0.5, 0.5, 1.0], [0.5, 0.5, 3.0]]);
        assert_eq!(d, [-0.25, 0.0, 2.0]);
    }

    #[test]
    fn the_empty_solid_contains_nothing() {
        let s = SolidIndex::new(&Mesh::empty()).unwrap();
        assert_eq!(s.locate_all(&[[0.0; 3]]), [Location::Outside]);
        let f = s
            .block_fraction(&Blocks {
                centroids: vec![[0.0; 3]],
                size: [1.0; 3],
                rotation: None,
            })
            .unwrap();
        assert_eq!(f, [0.0]);
    }

    #[test]
    fn invalid_solids_are_refused() {
        for m in [fixtures::open_cube(), fixtures::broken::inward_cube()] {
            match SolidIndex::new(&m) {
                Err(Error::InvalidMesh { context, .. }) => assert_eq!(context, "solid"),
                _ => panic!("expected InvalidMesh"),
            }
        }
    }

    #[test]
    fn signed_distance_matches_locate_near_edges_cavities_and_extreme_scales() {
        for mesh in [
            fixtures::tetrahedron(),
            fixtures::nested_shells(),
            fixtures::torus(16, 10),
        ] {
            let s = SolidIndex::new(&mesh).unwrap();
            let mut pts = Vec::new();
            let tris = mesh.triangles();
            let verts = mesh.vertices();
            for t in tris.iter().step_by(1.max(tris.len() / 64)) {
                let c = t.map(|i| verts[i as usize]);
                let n = normalize(face_normal(c));
                let mid_e = [0, 1, 2].map(|k| 0.5 * (c[0][k] + c[1][k]));
                let mid_f = [0, 1, 2].map(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0);
                for &eps in &[-0.1, -1e-4, -1e-8, 0.0, 1e-8, 1e-4, 0.1] {
                    pts.push(add(mid_e, scale(n, eps)));
                    pts.push(add(mid_f, scale(n, eps)));
                }
            }
            let locs = s.locate_all(&pts);
            let sds = s.signed_distance(&pts);
            for ((p, &loc), &d) in pts.iter().zip(&locs).zip(&sds) {
                assert_eq!(Sign::of(d).to_i8(), loc as i8, "p={p:?} loc={loc:?} d={d}");
            }
        }
        for sc in [1e110_f64, 1e-110_f64] {
            let m = fixtures::box_mesh([0.0; 3], [sc; 3]);
            let s = SolidIndex::new(&m).unwrap();
            let pts = [
                [0.5 * sc; 3],
                [0.5 * sc, 0.5 * sc, sc],
                [1.5 * sc, 0.5 * sc, 0.5 * sc],
            ];
            let locs = s.locate_all(&pts);
            let sds = s.signed_distance(&pts);
            assert_eq!(
                locs,
                [Location::Inside, Location::Boundary, Location::Outside]
            );
            for (&loc, &d) in locs.iter().zip(&sds) {
                assert_eq!(Sign::of(d).to_i8(), loc as i8);
            }
        }
    }

    #[test]
    fn same_result_on_one_and_four_threads() {
        let s = SolidIndex::new(&fixtures::sphere(3)).unwrap();
        let pts = fixtures::random_points(7, 5000, [-1.2; 3], [1.2; 3]);
        let run = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| (s.locate_all(&pts), s.signed_distance(&pts)))
        };
        let (a, b) = (run(1), run(4));
        assert_eq!(a.0, b.0);
        assert!(
            a.1.iter()
                .zip(&b.1)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }

    fn grid_points(seed: u64, n: usize) -> Vec<[f64; 3]> {
        let mut rng = fixtures::Rng::new(seed);
        (0..n)
            .map(|_| [0, 1, 2].map(|_| rng.below(9) as f64 * 0.25 - 0.5))
            .collect()
    }

    proptest! {
        #[test]
        fn locate_matches_brute_force_and_sign_of_distance(seed in 0u64..500) {
            for mesh in [fixtures::torus(10, 6), fixtures::cube(), fixtures::nested_shells()] {
                let s = SolidIndex::new(&mesh).unwrap();
                let mut pts = fixtures::random_points(seed, 30, [-1.5; 3], [1.5; 3]);
                pts.extend(grid_points(seed, 30));
                let loc = s.locate_all(&pts);
                let sd = s.signed_distance(&pts);
                for ((p, l), d) in pts.iter().zip(&loc).zip(&sd) {
                    prop_assert_eq!(*l as i8, locate_point(mesh.vertices(), mesh.triangles(), *p));
                    prop_assert_eq!(*l as i8 as f64, d.signum() * (*d != 0.0) as u8 as f64);
                }
            }
        }

        #[test]
        fn vertices_locate_on_the_boundary(sub in 0u32..3) {
            let m = fixtures::sphere(sub);
            let s = SolidIndex::new(&m).unwrap();
            prop_assert!(s.locate_all(m.vertices()).iter().all(|&l| l == Location::Boundary));
        }
    }
}
