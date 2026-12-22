use rayon::prelude::*;
use wireframes_core::{Error, Mesh, Result};

use crate::geom::{add, scale};

pub fn offset(mesh: &Mesh, distance: f64) -> Result<Mesh> {
    if !distance.is_finite() {
        return Err(Error::invalid(format!(
            "distance must be finite, got {distance}"
        )));
    }
    let normals = wireframes_ops::vertex_normals(mesh);
    let src = mesh.vertices();
    let v: Vec<[f64; 3]> = if src.len() >= 1024 {
        src.par_iter()
            .zip(normals.par_iter())
            .map(|(&p, &n)| add(p, scale(n, distance)))
            .collect()
    } else {
        src.iter()
            .zip(&normals)
            .map(|(&p, &n)| add(p, scale(n, distance)))
            .collect()
    };
    let out = Mesh::new(v, mesh.triangles().to_vec())?
        .with_attributes(
            mesh.vertex_attributes().clone(),
            mesh.face_attributes().clone(),
        )?
        .with_meta_from(mesh);
    let report = out.validate(0.0)?;
    let s = &report.summary;
    if s.degenerate_faces > 0
        || s.self_intersections > 0
        || s.coplanar_overlaps > 0
        || s.inward_shells > 0
    {
        let context = if s.degenerate_faces > 0
            && s.self_intersections == 0
            && s.coplanar_overlaps == 0
            && s.inward_shells == 0
        {
            "offset result collapses faces to zero area; use a smaller distance"
        } else {
            "offset result self-intersects; use a smaller distance"
        };
        return Err(Error::InvalidMesh {
            context: context.into(),
            report: Box::new(report),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wireframes_core::fixtures::{cube, sphere};

    #[test]
    fn sphere_grows_and_shrinks() {
        let m = sphere(3);
        let v0 = wireframes_ops::volume(&m).unwrap();
        let big = offset(&m, 0.1).unwrap();
        let small = offset(&m, -0.1).unwrap();
        let r = |d: f64| (1.0f64 + d).powi(3);
        assert!((wireframes_ops::volume(&big).unwrap() / v0 / r(0.1) - 1.0).abs() < 0.01);
        assert!((wireframes_ops::volume(&small).unwrap() / v0 / r(-0.1) - 1.0).abs() < 0.01);
        assert!(big.validate(0.0).unwrap().summary.is_solid());
    }

    #[test]
    fn collapsing_offset_is_refused() {
        assert!(matches!(
            offset(&cube(), -2.0),
            Err(Error::InvalidMesh { .. })
        ));
    }
}
