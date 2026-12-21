use rayon::prelude::*;
use wireframes_core::intersect::closest_on_triangle_origin as closest_on_triangle;
use wireframes_core::predicates::Sign;
use wireframes_core::tolerance::check_finite;
use wireframes_core::validate::degenerate_mask;
use wireframes_core::vec3::{add, dot, sub};
use wireframes_core::{Aabb, Bvh, Error, Mesh, Result};

use crate::Hit;
use crate::ray::{Line, RawHit, face_hit, hit_point, sort_and_collapse};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Closest {
    pub point: [f64; 3],
    pub face: u32,
    pub distance: f64,
}

pub struct SurfaceIndex {
    pub(crate) mesh: Mesh,
    pub(crate) bvh: Bvh,
    degenerate: Vec<bool>,
    closed: bool,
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

impl SurfaceIndex {
    /// Any mesh. Degenerate faces count for `closest` but never for ray hits.
    pub fn new(mesh: &Mesh) -> SurfaceIndex {
        SurfaceIndex {
            mesh: mesh.clone(),
            bvh: Bvh::new(&mesh.face_aabbs()),
            degenerate: degenerate_mask(mesh),
            closed: mesh.is_closed(),
        }
    }

    /// Distances use corners relative to the query point. A mesh without faces
    /// gives a NaN point, face `u32::MAX` and infinite distance.
    pub(crate) fn closest_one(&self, p: [f64; 3]) -> Closest {
        let rel = |f: u32| {
            let c = self.mesh.corners(f).map(|v| sub(v, p));
            closest_on_triangle(c, self.degenerate[f as usize])
        };
        match self.bvh.nearest(p, |f| {
            let q = rel(f);
            dot(q, q)
        }) {
            Some((face, d2)) => {
                let q = rel(face);
                Closest {
                    point: add(p, q),
                    face,
                    distance: d2.sqrt(),
                }
            }
            None => Closest {
                point: [f64::NAN; 3],
                face: u32::MAX,
                distance: f64::INFINITY,
            },
        }
    }

    /// Points must be finite.
    pub fn closest(&self, points: &[[f64; 3]]) -> Vec<Closest> {
        points.par_iter().map(|&p| self.closest_one(p)).collect()
    }

    pub fn distance(&self, points: &[[f64; 3]]) -> Vec<f64> {
        points
            .par_iter()
            .map(|&p| self.closest_one(p).distance)
            .collect()
    }

    pub(crate) fn raw_hits(&self, line: &Line) -> Vec<RawHit> {
        let mut faces = vec![];
        match *line {
            Line::Ray(o, d) => self.bvh.ray(o, d, f64::INFINITY, |f| faces.push(f)),
            Line::Segment(p, q) => self
                .bvh
                .query(&Aabb::from_points(&[p, q]), |f| faces.push(f)),
        }
        faces.sort_unstable();
        faces
            .into_iter()
            .filter(|&f| !self.degenerate[f as usize])
            .filter_map(|f| face_hit(&self.mesh.corners(f), f, line))
            .collect()
    }

    fn hits(&self, line: Line) -> Vec<Hit> {
        let mut raw = self.raw_hits(&line);
        sort_and_collapse(&mut raw);
        raw.iter()
            .map(|h| Hit {
                t: h.lo.value(),
                face: h.face,
                point: hit_point(&self.mesh.corners(h.face), &line, h),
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
