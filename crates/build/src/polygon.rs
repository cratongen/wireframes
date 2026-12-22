use rayon::prelude::*;
use wireframes_core::tolerance::check_finite;
use wireframes_core::{Column, Error, Mesh, Polylines, Result};

use crate::geom::{flip_tris, newell, triangulate_rings};

/// Triangles of one planar region bounded by `rings` (even-odd), wound along
/// the Newell normal of the ring with the largest vector area.
pub(crate) fn triangulate_region(
    rings: &[Vec<[f64; 3]>],
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>)> {
    let normals: Vec<[f64; 3]> = rings.iter().map(|r| newell(r)).collect();
    let size = |n: [f64; 3]| n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    let outer = (0..rings.len())
        .max_by(|&a, &b| {
            size(normals[a])
                .total_cmp(&size(normals[b]))
                .then(b.cmp(&a))
        })
        .ok_or_else(|| Error::invalid("polygon has no closed ring"))?;
    let n = normals[outer];
    let drop = (0..3)
        .max_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs()).then(b.cmp(&a)))
        .unwrap();
    if n[drop] == 0.0 {
        return Err(Error::invalid("polygon ring has zero area"));
    }
    let (verts, mut tris) = triangulate_rings(rings, drop)?;
    if n[drop] < 0.0 {
        flip_tris(&mut tris);
    }
    Ok((verts, tris))
}

type FeatureRegion = Option<(usize, Vec<[f64; 3]>, Vec<[u32; 3]>)>;

/// Triangulates each feature with closed rings, passing each region to `emit`
/// to build a mesh tagged with `"feature"` and `polygons`' spatial metadata.
pub(crate) fn map_regions(
    polygons: &Polylines,
    mut emit: impl FnMut(
        usize,
        Vec<[f64; 3]>,
        Vec<[u32; 3]>,
        &mut Vec<[f64; 3]>,
        &mut Vec<[u32; 3]>,
    ) -> Result<()>,
) -> Result<Mesh> {
    check_finite(polygons.vertices(), "polygons")?;
    let n_features = polygons.len();
    let build_one = |f: usize| -> Result<FeatureRegion> {
        let rings: Vec<Vec<[f64; 3]>> = polygons
            .rings(f)
            .into_iter()
            .map(|p| polygons.part(p).to_vec())
            .collect();
        if rings.is_empty() {
            return Ok(None);
        }
        let (v, t) = triangulate_region(&rings)?;
        Ok(Some((f, v, t)))
    };
    let results: Vec<Result<FeatureRegion>> = if n_features > 1 {
        (0..n_features).into_par_iter().map(build_one).collect()
    } else {
        (0..n_features).map(build_one).collect()
    };
    let mut verts = vec![];
    let mut tris = vec![];
    let mut feature = vec![];
    for res in results {
        let Some((f, v, t)) = res? else { continue };
        let start = tris.len();
        emit(f, v, t, &mut verts, &mut tris)?;
        feature.extend(std::iter::repeat_n(f as i64, tris.len() - start));
    }
    Ok(Mesh::new(verts, tris)?
        .with_face_column("feature", Column::i64(feature))?
        .with_meta(&polygons.crs, &polygons.length_unit))
}

pub fn triangulate_polygons(polygons: &Polylines) -> Result<Mesh> {
    map_regions(polygons, |_, v, t, verts, tris| {
        let base = verts.len() as u32;
        tris.extend(t.iter().map(|t| t.map(|i| i + base)));
        verts.extend(v);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{dot, face_normal};
    use proptest::prelude::*;
    use wireframes_core::fixtures::Rng;

    fn star(rng: &mut Rng, c: [f64; 2], r: f64, n: usize, ccw: bool) -> Vec<[f64; 3]> {
        let mut ring: Vec<[f64; 3]> = (0..n)
            .map(|k| {
                let a = std::f64::consts::TAU * k as f64 / n as f64;
                let rr = r * rng.uniform(0.5, 1.0);
                [c[0] + rr * a.cos(), c[1] + rr * a.sin(), 0.0]
            })
            .collect();
        if !ccw {
            ring.reverse();
        }
        ring
    }

    fn plan_area(m: &Mesh) -> f64 {
        (0..m.n_faces() as u32)
            .map(|f| face_normal(m.corners(f))[2] / 2.0)
            .sum()
    }

    proptest! {
        #[test]
        fn area_matches_polylines_area(seed in 0u64..10_000, n in 3usize..30, holes in 0usize..3, ccw: bool) {
            let mut rng = Rng::new(seed);
            let mut parts = vec![star(&mut rng, [0.0, 0.0], 100.0, n, ccw)];
            for h in 0..holes {
                let c = [-20.0 + 40.0 * h as f64, 0.0];
                parts.push(star(&mut rng, c, 10.0, 3 + h, !ccw));
            }
            let k = parts.len();
            let p = Polylines::from_parts(parts, vec![true; k], Some(vec![0; k])).unwrap();
            let m = triangulate_polygons(&p).unwrap();
            let want = p.area()[0];
            let got = plan_area(&m);
            let sign = if ccw { 1.0 } else { -1.0 };
            prop_assert!((got * sign - want).abs() <= 1e-9 * want.max(1.0), "{} vs {}", got, want);
            prop_assert_eq!(m.n_vertices(), p.n_vertices());
        }
    }

    #[test]
    fn vertical_polygon_follows_newell_normal() {
        let ring = vec![
            [0.0, 5.0, 0.0],
            [2.0, 5.0, 0.0],
            [2.0, 5.0, 3.0],
            [1.0, 5.0, 4.0],
            [0.0, 5.0, 3.0],
        ];
        let n = newell(&ring);
        let p = Polylines::from_parts(vec![ring], vec![true], None).unwrap();
        let m = triangulate_polygons(&p).unwrap();
        assert_eq!(m.n_faces(), 3);
        for f in 0..3 {
            assert!(dot(face_normal(m.corners(f)), n) > 0.0);
        }
        let area: f64 = (0..3)
            .map(|f| crate::geom::norm(face_normal(m.corners(f))) / 2.0)
            .sum();
        assert!((area - 7.0).abs() < 1e-12);
    }
}
