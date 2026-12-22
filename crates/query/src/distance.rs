use rayon::prelude::*;
use wireframes_core::intersect::closest_on_triangle_origin as closest_on_triangle;
use wireframes_core::predicates::{Sign, coords_in_robust_range};
use wireframes_core::tolerance::check_finite;
use wireframes_core::topology::Shells;
use wireframes_core::validate::degenerate_mask;
use wireframes_core::vec3::{add, dot, scale, sub};
use wireframes_core::{Aabb, Bvh, EdgeMap, Error, Mesh, Result};

use crate::Hit;
use crate::ray::{Line, RawHit, face_hit, hit_point, sort_and_collapse};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Closest {
    pub point: [f64; 3],
    pub face: u32,
    pub distance: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ClosestFeature {
    Interior(f64),
    Edge(u8, f64),
    Vertex,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct NearestDetail {
    pub face: u32,
    pub d2: f64,
    pub q: [f64; 3],
    pub feature: ClosestFeature,
    pub top: [(f64, u32); 3],
}

pub struct SurfaceIndex {
    pub(crate) mesh: Mesh,
    pub(crate) bvh: Bvh,
    pub(crate) faces: Vec<[[f64; 3]; 3]>,
    degenerate: Vec<bool>,
    has_degenerate: bool,
    closed: bool,
    pub(crate) coords_in_robust_range: bool,
    pub(crate) max_coord: f64,
    min_face_extent: f64,
}

fn check_pairs(names: [&str; 2], a: &[[f64; 3]], b: &[[f64; 3]]) -> Result<()> {
    if a.len() != b.len() {
        return Err(Error::invalid(format!(
            "{} and {} must have the same length: {} vs {}",
            names[0],
            names[1],
            a.len(),
            b.len()
        )));
    }
    check_finite(a, names[0])?;
    check_finite(b, names[1])
}

fn is_closed_with_degenerate(mesh: &Mesh, degenerate: &[bool]) -> bool {
    if degenerate.iter().all(|&s| s) {
        return false;
    }
    let edges = EdgeMap::new(mesh, Some(degenerate));
    let n = |e: u32| edges.faces_of_edge(e).len();
    if (0..edges.edges.len() as u32).any(|e| n(e) < 2) {
        return false;
    }
    (0..edges.edges.len() as u32).all(|e| n(e) == 2)
        || Shells::new(mesh, &edges).non_manifold.is_empty()
}

fn pack_faces(mesh: &Mesh) -> Vec<[[f64; 3]; 3]> {
    let verts = mesh.vertices();
    let tris = mesh.triangles();
    if tris.len() >= 4096 {
        tris.par_iter()
            .map(|&[a, b, c]| [verts[a as usize], verts[b as usize], verts[c as usize]])
            .collect()
    } else {
        tris.iter()
            .map(|&[a, b, c]| [verts[a as usize], verts[b as usize], verts[c as usize]])
            .collect()
    }
}

fn bvh_coord_stats(bvh: &Bvh) -> (f64, f64) {
    let Some(bounds) = bvh.bounds() else {
        return (0.0, 0.0);
    };
    let max_coord = bounds
        .min
        .iter()
        .chain(&bounds.max)
        .map(|x| x.abs())
        .fold(0.0f64, f64::max);
    let leaf_boxes = bvh.leaf_boxes();
    let extent = |b: &Aabb| {
        (b.max[0] - b.min[0])
            .max(b.max[1] - b.min[1])
            .max(b.max[2] - b.min[2])
    };
    let min_extent = if leaf_boxes.len() >= 16384 {
        leaf_boxes
            .par_iter()
            .map(extent)
            .reduce(|| f64::INFINITY, f64::min)
    } else {
        leaf_boxes.iter().map(extent).fold(f64::INFINITY, f64::min)
    };
    (
        max_coord,
        if min_extent.is_finite() {
            min_extent
        } else {
            0.0
        },
    )
}

/// Bit-identical fast path of `closest_on_triangle_origin` when all relative
/// coordinates are guaranteed to have max abs in `[1e-60, 1e60]` and the face
/// is non-degenerate.
#[inline]
fn closest_on_triangle_origin_fast(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], ClosestFeature) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let neg = |v: [f64; 3]| v.map(|x| -x);
    let (d1, d2) = (dot(ab, neg(a)), dot(ac, neg(a)));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, ClosestFeature::Vertex);
    }
    let (d3, d4) = (dot(ab, neg(b)), dot(ac, neg(b)));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, ClosestFeature::Vertex);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let t = d1 / (d1 - d3);
        return (add(a, scale(ab, t)), ClosestFeature::Edge(0, t));
    }
    let (d5, d6) = (dot(ab, neg(c)), dot(ac, neg(c)));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, ClosestFeature::Vertex);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let t = d2 / (d2 - d6);
        return (add(a, scale(ac, t)), ClosestFeature::Edge(2, 1.0 - t));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add(b, scale(sub(c, b), t)), ClosestFeature::Edge(1, t));
    }
    let sum = va + vb + vc;
    if sum == 0.0 {
        return (closest_on_triangle([a, b, c], true), ClosestFeature::Vertex);
    }
    let denom = 1.0 / sum;
    let (v, w) = (vb * denom, vc * denom);
    let u = va * denom;
    let q = [0, 1, 2].map(|k| a[k] + ab[k] * v + ac[k] * w);
    (q, ClosestFeature::Interior(u.min(v).min(w)))
}

impl SurfaceIndex {
    /// Any mesh. Degenerate faces count for `closest` but never for ray hits.
    pub fn new(mesh: &Mesh) -> SurfaceIndex {
        let degenerate = degenerate_mask(mesh);
        let has_degenerate = degenerate.contains(&true);
        let closed = is_closed_with_degenerate(mesh, &degenerate);
        let bvh = Bvh::from_owned(mesh.face_aabbs());
        let faces = pack_faces(mesh);
        let robust = coords_in_robust_range(mesh.vertices());
        let (max_coord, min_face_extent) = bvh_coord_stats(&bvh);
        SurfaceIndex {
            mesh: mesh.clone(),
            bvh,
            faces,
            degenerate,
            has_degenerate,
            closed,
            coords_in_robust_range: robust,
            max_coord,
            min_face_extent,
        }
    }

    /// Reuses an already-validated solid's BVH and skips redundant degeneracy
    /// and closedness passes.
    pub(crate) fn from_validated_solid(mesh: &Mesh, bvh: Bvh, closed: bool) -> SurfaceIndex {
        let faces = pack_faces(mesh);
        let robust = coords_in_robust_range(mesh.vertices());
        let (max_coord, min_face_extent) = bvh_coord_stats(&bvh);
        SurfaceIndex {
            mesh: mesh.clone(),
            bvh,
            faces,
            degenerate: Vec::new(),
            has_degenerate: false,
            closed,
            coords_in_robust_range: robust,
            max_coord,
            min_face_extent,
        }
    }

    #[inline]
    fn can_use_fast_closest(&self, p: [f64; 3]) -> bool {
        if self.has_degenerate || self.min_face_extent < 2e-60 {
            return false;
        }
        let p_max = p[0].abs().max(p[1].abs()).max(p[2].abs());
        self.max_coord + p_max <= 1e60
    }

    #[inline]
    fn closest_rel(&self, f: u32, p: [f64; 3], fast: bool) -> ([f64; 3], ClosestFeature) {
        let c = self.faces[f as usize];
        let a = sub(c[0], p);
        let b = sub(c[1], p);
        let d = sub(c[2], p);
        if fast {
            closest_on_triangle_origin_fast(a, b, d)
        } else {
            let deg = self.has_degenerate && self.degenerate[f as usize];
            (closest_on_triangle([a, b, d], deg), ClosestFeature::Vertex)
        }
    }

    /// Distances use corners relative to the query point. A mesh without faces
    /// gives a NaN point, face `u32::MAX` and infinite distance.
    pub(crate) fn closest_one(&self, p: [f64; 3]) -> Closest {
        let fast = self.can_use_fast_closest(p);
        let mut best_face = u32::MAX;
        let mut best_d2 = f64::INFINITY;
        let mut best_q = [0.0; 3];
        match self.bvh.nearest(p, |f| {
            let (q, _) = self.closest_rel(f, p, fast);
            let d2 = dot(q, q);
            if d2 < best_d2 || (d2 == best_d2 && f < best_face) {
                best_d2 = d2;
                best_face = f;
                best_q = q;
            }
            d2
        }) {
            Some((face, d2)) => Closest {
                point: add(p, best_q),
                face,
                distance: d2.sqrt(),
            },
            None => Closest {
                point: [f64::NAN; 3],
                face: u32::MAX,
                distance: f64::INFINITY,
            },
        }
    }

    #[inline]
    pub(crate) fn distance_one(&self, p: [f64; 3]) -> f64 {
        let fast = self.can_use_fast_closest(p);
        match self.bvh.nearest(p, |f| {
            let (q, _) = self.closest_rel(f, p, fast);
            dot(q, q)
        }) {
            Some((_, d2)) => d2.sqrt(),
            None => f64::INFINITY,
        }
    }

    pub(crate) fn nearest_for_signed_distance(&self, p: [f64; 3]) -> Option<NearestDetail> {
        let fast = self.can_use_fast_closest(p);
        let mut best_q = [0.0; 3];
        let mut best_feature = ClosestFeature::Vertex;
        let mut top = [(f64::INFINITY, u32::MAX); 3];
        let (face, d2) = self.bvh.nearest(p, |f| {
            let (q, feature) = self.closest_rel(f, p, fast);
            let d2 = dot(q, q);
            if d2 < top[2].0 || (d2 == top[2].0 && f < top[2].1) {
                if d2 < top[0].0 || (d2 == top[0].0 && f < top[0].1) {
                    top[2] = top[1];
                    top[1] = top[0];
                    top[0] = (d2, f);
                    best_q = q;
                    best_feature = feature;
                } else if d2 < top[1].0 || (d2 == top[1].0 && f < top[1].1) {
                    top[2] = top[1];
                    top[1] = (d2, f);
                } else {
                    top[2] = (d2, f);
                }
            }
            d2
        })?;
        Some(NearestDetail {
            face,
            d2,
            q: best_q,
            feature: best_feature,
            top,
        })
    }

    /// Points must be finite.
    pub fn closest(&self, points: &[[f64; 3]]) -> Vec<Closest> {
        points.par_iter().map(|&p| self.closest_one(p)).collect()
    }

    pub fn distance(&self, points: &[[f64; 3]]) -> Vec<f64> {
        points.par_iter().map(|&p| self.distance_one(p)).collect()
    }

    pub(crate) fn raw_hits(&self, line: &Line) -> Vec<RawHit> {
        let use_robust = self.coords_in_robust_range && line.in_robust_range();
        let has_deg = self.has_degenerate;
        let mut hits = Vec::new();
        let visit = |f: u32| {
            if has_deg && self.degenerate[f as usize] {
                return;
            }
            if let Some(h) = face_hit(&self.faces[f as usize], f, line, use_robust) {
                hits.push(h);
            }
        };
        match *line {
            Line::Ray(o, d) => self.bvh.ray(o, d, f64::INFINITY, visit),
            Line::Segment(p, q) => {
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                if d[0].is_finite() && d[1].is_finite() && d[2].is_finite() && d != [0.0; 3] {
                    self.bvh.ray(p, d, 1.0 + 8.0 * f64::EPSILON, visit);
                } else {
                    self.bvh.query(&Aabb::from_points(&[p, q]), visit);
                }
            }
        }
        hits
    }

    fn hits(&self, line: Line) -> Vec<Hit> {
        let mut raw = self.raw_hits(&line);
        sort_and_collapse(&mut raw);
        raw.iter()
            .map(|h| Hit {
                t: h.lo.value(),
                face: h.face,
                point: hit_point(&self.faces[h.face as usize], &line, h),
                kind: h.kind,
                entering: match (self.closed, h.crossing) {
                    (false, _) | (_, Sign::Zero) => None,
                    (true, s) => Some(s == Sign::Negative),
                },
            })
            .collect()
    }

    /// Hits with `t >= 0`, sorted by `t` then face, one per distinct exact point.
    pub fn ray_hits(&self, origins: &[[f64; 3]], dirs: &[[f64; 3]]) -> Result<Vec<Vec<Hit>>> {
        check_pairs(["origins", "dirs"], origins, dirs)?;
        if let Some(i) = dirs.iter().position(|d| *d == [0.0; 3]) {
            return Err(Error::invalid(format!(
                "dirs must be nonzero: dir {i} is zero"
            )));
        }
        Ok(origins
            .par_iter()
            .zip(dirs.par_iter())
            .map(|(&o, &d)| self.hits(Line::Ray(o, d)))
            .collect())
    }

    /// Hits with `0 <= t <= 1` along `a + t * (b - a)`.
    pub fn segment_hits(&self, a: &[[f64; 3]], b: &[[f64; 3]]) -> Result<Vec<Vec<Hit>>> {
        check_pairs(["a", "b"], a, b)?;
        if let Some(i) = a.iter().zip(b).position(|(p, q)| p == q) {
            return Err(Error::invalid(format!(
                "segments must have nonzero length: segment {i} has equal ends"
            )));
        }
        Ok(a.par_iter()
            .zip(b.par_iter())
            .map(|(&p, &q)| self.hits(Line::Segment(p, q)))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HitKind;
    use proptest::prelude::*;
    use wireframes_core::fixtures;

    fn brute(mesh: &Mesh, p: [f64; 3]) -> (u32, f64) {
        let deg = degenerate_mask(mesh);
        (0..mesh.n_faces() as u32)
            .map(|f| {
                let q = closest_on_triangle(mesh.corners(f).map(|v| sub(v, p)), deg[f as usize]);
                (f, dot(q, q))
            })
            .fold(
                (u32::MAX, f64::INFINITY),
                |b, x| if x.1 < b.1 { x } else { b },
            )
    }

    #[test]
    fn closest_on_a_cube() {
        let s = SurfaceIndex::new(&fixtures::cube());
        let c = s.closest(&[[0.5, 0.5, 2.0], [2.0, 2.0, 2.0], [0.5, 0.5, 0.25]]);
        assert_eq!(c[0].point, [0.5, 0.5, 1.0]);
        assert_eq!(c[0].distance, 1.0);
        assert_eq!(c[1].point, [1.0, 1.0, 1.0]);
        assert_eq!(c[1].distance, 3f64.sqrt());
        assert_eq!(c[2].distance, 0.25);
        assert_eq!(c[2].point, [0.5, 0.5, 0.0]);
        let empty = SurfaceIndex::new(&Mesh::empty());
        assert_eq!(empty.closest(&[[0.0; 3]])[0].face, u32::MAX);
    }

    #[test]
    fn rays_through_a_cube_collapse_shared_edges() {
        let s = SurfaceIndex::new(&fixtures::cube());
        let h = s
            .ray_hits(
                &[[0.25, 0.75, -1.0], [0.5, 0.5, -1.0]],
                &[[0.0, 0.0, 1.0]; 2],
            )
            .unwrap();
        assert_eq!(h[0].len(), 2);
        assert_eq!(h[0][0].entering, Some(true));
        assert_eq!(h[0][1].entering, Some(false));
        assert_eq!((h[0][0].t, h[0][1].t), (1.0, 2.0));
        assert_eq!(
            h[1].len(),
            2,
            "diagonal edge on bottom and top: one hit each"
        );
        assert_eq!(h[1][0].kind, HitKind::Edge);
        assert_eq!(h[1][0].point, [0.5, 0.5, 0.0]);
        let open = SurfaceIndex::new(&fixtures::open_cube());
        let h = open
            .ray_hits(&[[0.25, 0.75, -1.0]], &[[0.0, 0.0, 1.0]])
            .unwrap();
        assert!(h[0].iter().all(|x| x.entering.is_none()));
        assert!(s.ray_hits(&[[0.0; 3]], &[[0.0; 3]]).is_err());
        assert!(s.ray_hits(&[[0.0; 3]], &[]).is_err());
        assert!(
            s.ray_hits(&[[f64::NAN, 0.0, 0.0]], &[[1.0, 0.0, 0.0]])
                .is_err()
        );
    }

    #[test]
    fn segments_and_coplanar_rays() {
        let s = SurfaceIndex::new(&fixtures::cube());
        let h = s
            .segment_hits(&[[0.25, 0.75, -1.0]], &[[0.25, 0.75, 0.5]])
            .unwrap();
        assert_eq!(h[0].len(), 1);
        assert_eq!(h[0][0].point, [0.25, 0.75, 0.0]);
        assert!((h[0][0].t - 2.0 / 3.0).abs() < 1e-15);
        let h = s
            .ray_hits(&[[-1.0, 0.25, 0.0]], &[[1.0, 0.0, 0.0]])
            .unwrap();
        assert!(
            h[0].iter()
                .any(|x| x.kind == HitKind::Coplanar && x.entering.is_none())
        );
        assert_eq!(h[0][0].t, 1.0);
        assert!(s.segment_hits(&[[0.0; 3]], &[[0.0; 3]]).is_err());
    }

    proptest! {
        #[test]
        fn closest_matches_brute_force(seed in 0u64..1000) {
            let mesh = fixtures::torus(12, 8);
            let s = SurfaceIndex::new(&mesh);
            for p in fixtures::random_points(seed, 20, [-2.0; 3], [2.0; 3]) {
                let c = s.closest(&[p])[0];
                let (_, d2) = brute(&mesh, p);
                prop_assert_eq!(c.distance, d2.sqrt());
                for v in mesh.vertices() {
                    prop_assert!(c.distance <= dot(sub(*v, p), sub(*v, p)).sqrt());
                }
            }
        }
    }
}
