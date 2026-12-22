use rayon::prelude::*;
use wireframes_core::exact::{Expansion, quotient_estimate};
use wireframes_core::intersect::closest_on_triangle;
use wireframes_core::predicates::{
    collinear3, coords_in_robust_range, orient2d, orient2d_robust, point_in_robust_range,
};
use wireframes_core::vec3::{cross, dot, norm2, sub};
use wireframes_core::{Aabb, Bvh, Mesh, Result, units};

const PAR_THRESHOLD: usize = 4096;
/// Rigorous Shewchuk orient2d fast-filter bound (> 3.3307e-16) for inputs in robust range.
const ORIENT2D_ERR_BOUND: f64 = 4.0 * f64::EPSILON;
const NONDEGEN_FACTOR: f64 = 1e-24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThicknessMode {
    Vertical,
    Normal,
}

fn plan_index(surface: &Mesh) -> Bvh {
    let verts = surface.vertices();
    let tris = surface.triangles();
    let mk = |&[a, b, c]: &[u32; 3]| {
        let (pa, pb, pc) = (verts[a as usize], verts[b as usize], verts[c as usize]);
        Aabb {
            min: [
                pa[0].min(pb[0]).min(pc[0]),
                pa[1].min(pb[1]).min(pc[1]),
                0.0,
            ],
            max: [
                pa[0].max(pb[0]).max(pc[0]),
                pa[1].max(pb[1]).max(pc[1]),
                0.0,
            ],
        }
    };
    let boxes: Vec<Aabb> = if tris.len() >= PAR_THRESHOLD {
        tris.par_iter().map(mk).collect()
    } else {
        tris.iter().map(mk).collect()
    };
    Bvh::from_owned(boxes)
}

#[inline]
fn orient2d_fast(a: [f64; 2], b: [f64; 2], c: [f64; 2], robust: bool) -> f64 {
    if robust {
        let detleft = (a[0] - c[0]) * (b[1] - c[1]);
        let detright = (a[1] - c[1]) * (b[0] - c[0]);
        let det = detleft - detright;
        let detsum = detleft.abs() + detright.abs();
        if det.abs() > ORIENT2D_ERR_BOUND * detsum {
            return det;
        }
        orient2d_robust(a, b, c)
    } else {
        orient2d(a, b, c)
    }
}

fn orient2d_ex(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Expansion {
    let ax = Expansion::diff_f64(a[0], c[0]);
    let ay = Expansion::diff_f64(a[1], c[1]);
    let bx = Expansion::diff_f64(b[0], c[0]);
    let by = Expansion::diff_f64(b[1], c[1]);
    ax.product(&by).diff(&bx.product(&ay))
}

/// z of face `c` above `p` when its closed plan triangle covers `p`.
#[inline]
fn z_on(c: [[f64; 3]; 3], p: [f64; 2], robust: bool) -> Option<f64> {
    let q0 = [c[0][0], c[0][1]];
    let q1 = [c[1][0], c[1][1]];
    let q2 = [c[2][0], c[2][1]];
    let min_x = q0[0].min(q1[0]).min(q2[0]);
    let max_x = q0[0].max(q1[0]).max(q2[0]);
    if !(p[0] >= min_x && p[0] <= max_x) {
        return None;
    }
    let min_y = q0[1].min(q1[1]).min(q2[1]);
    let max_y = q0[1].max(q1[1]).max(q2[1]);
    if !(p[1] >= min_y && p[1] <= max_y) {
        return None;
    }

    let whole = orient2d_fast(q0, q1, q2, robust);
    if whole == 0.0 {
        return None;
    }
    let pos = whole > 0.0;
    let w0 = orient2d_fast(q1, q2, p, robust);
    if w0 != 0.0 && (w0 > 0.0) != pos {
        return None;
    }
    let w1 = orient2d_fast(q2, q0, p, robust);
    if w1 != 0.0 && (w1 > 0.0) != pos {
        return None;
    }
    let w2 = orient2d_fast(q0, q1, p, robust);
    if w2 != 0.0 && (w2 > 0.0) != pos {
        return None;
    }
    let w = [w0, w1, w2];
    // Every w shares the sign of `whole` or is 0, and not all are 0, so sum != 0.
    let sum = w0 + w1 + w2;
    if sum != 0.0
        && sum.is_finite()
        && w.iter()
            .all(|&x| x == 0.0 || (x.is_normal() && x.abs() < f64::MAX))
    {
        let z = c[0][2] + (w1 * (c[1][2] - c[0][2]) + w2 * (c[2][2] - c[0][2])) / sum;
        if z.is_finite() {
            return Some(z);
        }
    }
    let ew = [
        orient2d_ex(q1, q2, p),
        orient2d_ex(q2, q0, p),
        orient2d_ex(q0, q1, p),
    ];
    let esum = ew[0].sum(&ew[1]).sum(&ew[2]);
    let num = ew[0]
        .scale(c[0][2])
        .sum(&ew[1].scale(c[1][2]))
        .sum(&ew[2].scale(c[2][2]));
    Some(quotient_estimate(&num, &esum))
}

#[inline]
fn surface_z_with(surface: &Mesh, index: &Bvh, p: [f64; 2], robust_mesh: bool) -> f64 {
    if !p[0].is_finite() || !p[1].is_finite() {
        return f64::NAN;
    }
    let robust = robust_mesh && point_in_robust_range([p[0], p[1], 0.0]);
    let probe = Aabb {
        min: [p[0], p[1], 0.0],
        max: [p[0], p[1], 0.0],
    };
    let mut best = f64::NAN;
    index.query(&probe, |f| {
        if let Some(z) = z_on(surface.corners(f), p, robust)
            && (best.is_nan() || z > best)
        {
            best = z;
        }
    });
    best
}

/// Highest surface z at each `(x, y)`; NaN where no face covers it.
pub fn surface_z(surface: &Mesh, xy: &[[f64; 2]]) -> Vec<f64> {
    if xy.is_empty() {
        return vec![];
    }
    let index = plan_index(surface);
    let robust_mesh = coords_in_robust_range(surface.vertices());
    xy.par_iter()
        .map(|&p| surface_z_with(surface, &index, p, robust_mesh))
        .collect()
}

/// `z - surface_z` per point.
pub fn vertical_distance(surface: &Mesh, points: &[[f64; 3]]) -> Vec<f64> {
    if points.is_empty() {
        return vec![];
    }
    let index = plan_index(surface);
    let robust_mesh = coords_in_robust_range(surface.vertices());
    points
        .par_iter()
        .map(|&p| p[2] - surface_z_with(surface, &index, [p[0], p[1]], robust_mesh))
        .collect()
}

fn local_degenerate_mask(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> Vec<bool> {
    let robust_all = coords_in_robust_range(verts);
    let check = |&[i0, i1, i2]: &[u32; 3]| {
        if i0 == i1 || i1 == i2 || i0 == i2 {
            return true;
        }
        let a = verts[i0 as usize];
        let b = verts[i1 as usize];
        let c = verts[i2 as usize];
        if robust_all {
            let e01 = sub(b, a);
            let e02 = sub(c, a);
            let n = cross(e01, e02);
            if dot(n, n) > NONDEGEN_FACTOR * norm2(e01) * norm2(e02) {
                return false;
            }
        }
        collinear3(a, b, c)
    };
    if tris.len() >= PAR_THRESHOLD {
        tris.par_iter().map(check).collect()
    } else {
        tris.iter().map(check).collect()
    }
}

pub fn thickness(
    top: &Mesh,
    bottom: &Mesh,
    xy: &[[f64; 2]],
    mode: ThicknessMode,
) -> Result<Vec<f64>> {
    units::check_same(
        "top",
        (&top.crs, &top.length_unit),
        (&bottom.crs, &bottom.length_unit),
    )?;
    if xy.is_empty() {
        return Ok(vec![]);
    }
    let top_index = plan_index(top);
    let bot_index = plan_index(bottom);
    let robust_top = coords_in_robust_range(top.vertices());
    let robust_bot = coords_in_robust_range(bottom.vertices());
    if mode == ThicknessMode::Vertical {
        return Ok(xy
            .par_iter()
            .map(|&p| {
                surface_z_with(top, &top_index, p, robust_top)
                    - surface_z_with(bottom, &bot_index, p, robust_bot)
            })
            .collect());
    }

    let o = bottom.bounds().map_or([0.0; 3], |b| b.min);
    let bot_verts = bottom.vertices();
    let bot_tris = bottom.triangles();
    let local_verts: Vec<[f64; 3]> = if bot_verts.len() >= PAR_THRESHOLD {
        bot_verts.par_iter().map(|&p| sub(p, o)).collect()
    } else {
        bot_verts.iter().map(|&p| sub(p, o)).collect()
    };
    let deg = local_degenerate_mask(&local_verts, bot_tris);
    let boxes: Vec<Aabb> = if bot_tris.len() >= PAR_THRESHOLD {
        bot_tris
            .par_iter()
            .map(|&[a, b, c]| {
                Aabb::from_triangle(
                    local_verts[a as usize],
                    local_verts[b as usize],
                    local_verts[c as usize],
                )
            })
            .collect()
    } else {
        bot_tris
            .iter()
            .map(|&[a, b, c]| {
                Aabb::from_triangle(
                    local_verts[a as usize],
                    local_verts[b as usize],
                    local_verts[c as usize],
                )
            })
            .collect()
    };
    let index = Bvh::from_owned(boxes);
    Ok(xy
        .par_iter()
        .map(|&p2| {
            let zt = surface_z_with(top, &top_index, p2, robust_top);
            let zb = surface_z_with(bottom, &bot_index, p2, robust_bot);
            let vert = zt - zb;
            if vert.is_nan() {
                return f64::NAN;
            }
            let p = sub([p2[0], p2[1], zt], o);
            let d2 = |f: u32| {
                let [i0, i1, i2] = bot_tris[f as usize];
                let c = [
                    local_verts[i0 as usize],
                    local_verts[i1 as usize],
                    local_verts[i2 as usize],
                ];
                norm2(sub(closest_on_triangle(p, c, deg[f as usize]), p))
            };
            let d = index.nearest(p, d2).map_or(f64::NAN, |(_, d2)| d2.sqrt());
            if vert < 0.0 { -d } else { d }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use wireframes_core::fixtures;

    fn plane(z0: f64, gx: f64, gy: f64) -> Mesh {
        let v = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
            .map(|[x, y]| [x, y, z0 + gx * x + gy * y])
            .to_vec();
        Mesh::new(v, vec![[0, 1, 2], [0, 2, 3]]).unwrap()
    }

    #[test]
    fn surface_z_takes_the_highest_cover_and_counts_edges() {
        let c = fixtures::cube();
        let z = surface_z(&c, &[[0.5, 0.5], [1.0, 1.0], [0.0, 0.5], [2.0, 2.0]]);
        assert_eq!(&z[..3], &[1.0, 1.0, 1.0]);
        assert!(z[3].is_nan());
        let d = vertical_distance(&c, &[[0.5, 0.5, 3.0]]);
        assert_eq!(d, vec![2.0]);
    }

    #[test]
    fn surface_z_is_defined_at_a_vertex_of_a_thin_face() {
        let third = 1.0 / 3.0;
        let m = Mesh::new(
            vec![[0.0, 0.0, 5.0], [3.0, 1.0, 5.0], [1.0, third, 5.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let z = surface_z(&m, &[[0.0, 0.0], [3.0, 1.0], [1.0, third]]);
        assert_eq!(z, vec![5.0, 5.0, 5.0]);
    }

    #[test]
    fn normal_thickness_of_parallel_tilted_planes() {
        let (top, bottom) = (plane(5.0, 0.0, 1.0), plane(1.0, 0.0, 1.0));
        let t = thickness(&top, &bottom, &[[5.0, 5.0]], ThicknessMode::Normal).unwrap();
        assert!((t[0] - 4.0 / 2f64.sqrt()).abs() < 1e-12, "{t:?}");
        let crossed = thickness(&bottom, &top, &[[5.0, 5.0]], ThicknessMode::Normal).unwrap();
        assert!(crossed[0] < 0.0);
        let utm = plane(1.0, 0.0, 0.0).with_length_unit(Some("m".into()));
        let ft = plane(1.0, 0.0, 0.0).with_length_unit(Some("ft".into()));
        assert!(thickness(&utm, &ft, &[[1.0, 1.0]], ThicknessMode::Vertical).is_err());
    }

    proptest! {
        #[test]
        fn vertical_thickness_of_two_planes_is_analytic(
            a in -50.0..50.0f64, b in -50.0..50.0f64,
            g in proptest::array::uniform4(-1.0..1.0f64),
            p in proptest::array::uniform2(0.0..10.0f64),
        ) {
            let top = plane(a, g[0], g[1]);
            let bottom = plane(b, g[2], g[3]);
            let t = thickness(&top, &bottom, &[p], ThicknessMode::Vertical).unwrap()[0];
            let want = (a + g[0] * p[0] + g[1] * p[1]) - (b + g[2] * p[0] + g[3] * p[1]);
            prop_assert!((t - want).abs() <= 1e-9 * 1f64.max(want.abs()).max(t.abs()), "{} {}", t, want);
        }
    }
}
