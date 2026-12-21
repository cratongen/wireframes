use proptest::prelude::*;
use wireframes_core::fixtures::{self, Rng};
use wireframes_core::predicates::{Sign, orient2d, side_of_plane};
use wireframes_core::validate::earliest_within;
use wireframes_core::{Error, Mesh};
use wireframes_ops::{
    RepairAction, RepairOptions, RepairReport, ThicknessMode, area, centroid, component_labels,
    components, flip, repair, surface_z, thickness, transform, translate, volume,
    volume_by_elevation,
};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * 1f64.max(a.abs()).max(b.abs())
}

fn ldexp(mut x: f64, mut e: i32) -> f64 {
    while e > 1000 {
        x *= 2f64.powi(1000);
        e -= 1000;
    }
    while e < -1000 {
        x *= 2f64.powi(-1000);
        e += 1000;
    }
    x * 2f64.powi(e)
}

fn weld_coincident(m: &Mesh) -> Mesh {
    let first = earliest_within(m.vertices(), 0.0);
    let tris = m
        .triangles()
        .iter()
        .map(|t| t.map(|i| first[i as usize]))
        .collect();
    Mesh::new(m.vertices().to_vec(), tris)
        .unwrap()
        .filter_faces(&vec![true; m.n_faces()])
        .unwrap()
}

fn touching_box_parts(
    origin: [f64; 3],
    s1: [f64; 3],
    s2: [f64; 3],
    edge_contact: bool,
    welded: bool,
) -> (Mesh, Mesh, Mesh) {
    let b1 = fixtures::box_mesh([0.0; 3], s1);
    let b2 = if edge_contact {
        fixtures::box_mesh([s1[0], s1[1], 0.0], [s1[0] + s2[0], s1[1] + s2[1], s1[2]])
    } else {
        fixtures::box_mesh(s1, [s1[0] + s2[0], s1[1] + s2[1], s1[2] + s2[2]])
    };
    let pair = Mesh::concat(&[&b1, &b2]).unwrap();
    let pair = if welded { weld_coincident(&pair) } else { pair };
    (
        fixtures::translated(&pair, origin),
        fixtures::translated(&b1, origin),
        fixtures::translated(&b2, origin),
    )
}

fn inscribed_octahedron_box(lo: [f64; 3], size: [f64; 3], frac: [f64; 3], welded: bool) -> Mesh {
    let hi = [0, 1, 2].map(|k| lo[k] + size[k]);
    let mid = [0, 1, 2].map(|k| lo[k] + frac[k] * size[k]);
    let mut v: Vec<[f64; 3]> = (0..8)
        .map(|i| [0, 1, 2].map(|k| if i & (1 << k) == 0 { lo[k] } else { hi[k] }))
        .collect();
    let contacts = [
        [mid[0], mid[1], lo[2]],
        [mid[0], mid[1], hi[2]],
        [mid[0], lo[1], mid[2]],
        [mid[0], hi[1], mid[2]],
        [lo[0], mid[1], mid[2]],
        [hi[0], mid[1], mid[2]],
    ];
    v.extend_from_slice(&contacts);

    let quads: [([u32; 4], u32); 6] = [
        ([0, 2, 3, 1], 8),
        ([4, 5, 7, 6], 9),
        ([0, 1, 5, 4], 10),
        ([2, 6, 7, 3], 11),
        ([0, 4, 6, 2], 12),
        ([1, 3, 7, 5], 13),
    ];
    let mut outer_tris = Vec::with_capacity(24);
    for ([a, b, c, d], p) in quads {
        outer_tris.extend([[a, b, p], [b, c, p], [c, d, p], [d, a, p]]);
    }

    let mut oct_tris = Vec::with_capacity(8);
    for xi in [4usize, 5] {
        for yi in [2usize, 3] {
            for zi in [0usize, 1] {
                let s = side_of_plane(mid, contacts[xi], contacts[yi], contacts[zi]);
                let tri = if s == Sign::Positive {
                    [xi as u32, yi as u32, zi as u32]
                } else {
                    [xi as u32, zi as u32, yi as u32]
                };
                oct_tris.push(tri);
            }
        }
    }

    if welded {
        let mut all_tris = outer_tris;
        all_tris.extend(oct_tris.into_iter().map(|t| t.map(|i| i + 8)));
        Mesh::new(v, all_tris).unwrap()
    } else {
        let outer = Mesh::new(v, outer_tris).unwrap();
        let inner = Mesh::new(contacts.to_vec(), oct_tris).unwrap();
        Mesh::concat(&[&outer, &inner]).unwrap()
    }
}

fn plane_mesh(z0: f64, gx: f64, gy: f64) -> Mesh {
    let v = [[-50.0, -50.0], [50.0, -50.0], [50.0, 50.0], [-50.0, 50.0]]
        .map(|[x, y]| [x, y, z0 + gx * x + gy * y])
        .to_vec();
    Mesh::new(v, vec![[0, 1, 2], [0, 2, 3]]).unwrap()
}

fn check_maps_exact(input: &Mesh, out: &Mesh, r: &RepairReport) -> std::result::Result<(), String> {
    if r.vertex_map.len() != input.n_vertices() || r.face_map.len() != input.n_faces() {
        return Err("map lengths differ from input".into());
    }
    for (f, m) in r.face_map.iter().enumerate() {
        let Some(g) = m else { continue };
        let mut want =
            input.triangles()[f].map(|i| r.vertex_map[i as usize].expect("corner of kept face"));
        let mut got = out.triangles()[*g as usize];
        want.sort_unstable();
        got.sort_unstable();
        if want != got {
            return Err(format!("face {f}: {want:?} != {got:?}"));
        }
    }
    Ok(())
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum::<f64>()))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Commit `5bf6099`: empty mesh measures and elevation slabs returned
    /// errors or non-zero results.
    #[test]
    fn empty_mesh_measures_and_elevation_slabs_are_zero(
        start in -1e4f64..1e4,
        steps in proptest::collection::vec(0.01f64..1e3, 1..12),
    ) {
        let mut edges = Vec::with_capacity(steps.len() + 1);
        edges.push(start);
        for s in steps {
            edges.push(*edges.last().unwrap() + s);
        }
        let m = Mesh::empty();
        prop_assert_eq!(volume(&m).unwrap(), 0.0);
        prop_assert_eq!(area(&m), 0.0);
        prop_assert_eq!(
            volume_by_elevation(&m, &edges).unwrap(),
            vec![0.0; edges.len() - 1]
        );
    }

    /// Commit `f315bf0`: touching shells failed measures, elevation slabs, and
    /// component extraction.
    #[test]
    fn touching_shells_measures_slabs_and_components_match_parts(
        origin in proptest::array::uniform3(-1e3f64..1e3),
        s1 in proptest::array::uniform3(0.5f64..15.0),
        s2 in proptest::array::uniform3(0.5f64..15.0),
        edge_contact: bool,
        welded: bool,
        cuts in 1usize..6,
        seed in any::<u64>(),
    ) {
        let (m, b1, b2) = touching_box_parts(origin, s1, s2, edge_contact, welded);
        let v1 = volume(&b1).unwrap();
        let v2 = volume(&b2).unwrap();
        let c1 = centroid(&b1).unwrap();
        let c2 = centroid(&b2).unwrap();
        let v_sum = v1 + v2;

        prop_assert!(close(volume(&m).unwrap(), v_sum));
        let c = centroid(&m).unwrap();
        for k in 0..3 {
            let want = (v1 * c1[k] + v2 * c2[k]) / v_sum;
            prop_assert!(
                (c[k] - want).abs() <= 1e-9 * 1f64.max(want.abs()).max(s1[k] + s2[k]),
                "axis {k}: got {} vs want {}",
                c[k],
                want
            );
        }

        let bounds = m.bounds().unwrap();
        let mut rng = Rng::new(seed);
        let mut edges: Vec<f64> = (0..cuts)
            .map(|_| rng.uniform(bounds.min[2], bounds.max[2]))
            .collect();
        edges.push(bounds.min[2] - 1.0);
        edges.push(bounds.max[2] + 1.0);
        edges.sort_by(f64::total_cmp);
        edges.dedup();
        let slabs = volume_by_elevation(&m, &edges).unwrap();
        prop_assert!(close(slabs.iter().sum(), v_sum));

        let parts = components(&m).unwrap();
        prop_assert_eq!(parts.len(), 2);
        let mut got_vols: Vec<f64> = parts
            .iter()
            .map(|p| {
                assert!(p.validate(0.0).unwrap().summary.is_solid());
                volume(p).unwrap()
            })
            .collect();
        let mut want_vols = [v1, v2];
        got_vols.sort_by(f64::total_cmp);
        want_vols.sort_by(f64::total_cmp);
        prop_assert!(close(got_vols[0], want_vols[0]) && close(got_vols[1], want_vols[1]));

        let labels = component_labels(&m);
        prop_assert_eq!(labels.len(), 24);
        prop_assert_eq!(labels.iter().filter(|&&l| l == 0).count(), 12);
        prop_assert_eq!(labels.iter().filter(|&&l| l == 1).count(), 12);
    }

    /// Commit `e1a7a10`: `repair` orient relied on `f64` signed volume, which
    /// underflowed or overflowed at extreme coordinate scales.
    #[test]
    fn repair_orients_shells_at_extreme_scales(
        k in prop_oneof![-1050i32..-980, 450i32..490],
        use_tet: bool,
        lo_i in proptest::array::uniform3(-4i32..=4),
        sz_i in proptest::array::uniform3(1i32..=8),
        flip_all: bool,
        as_soup: bool,
        seed in any::<u64>(),
    ) {
        let lo = lo_i.map(|c| ldexp(f64::from(c), k));
        let hi = [0, 1, 2].map(|a| ldexp(f64::from(lo_i[a] + sz_i[a]), k));
        let base = if use_tet {
            Mesh::new(
                vec![
                    lo,
                    [hi[0], lo[1], lo[2]],
                    [lo[0], hi[1], lo[2]],
                    [lo[0], lo[1], hi[2]],
                ],
                vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            )
            .unwrap()
        } else {
            fixtures::box_mesh(lo, hi)
        };
        let mut m = if flip_all { flip(&base) } else { base };
        let mut rng = Rng::new(seed);
        let mut tris = m.triangles().to_vec();
        for t in &mut tris {
            if rng.below(3) == 0 {
                *t = [t[0], t[2], t[1]];
            }
        }
        m = Mesh::new(m.vertices().to_vec(), tris).unwrap();
        if as_soup {
            m = fixtures::soup(&m);
        }

        let (out, r) = repair(&m, &RepairOptions::default()).unwrap();
        prop_assert!(r.after.is_solid(), "k={k}: {:?}", r.after);
        prop_assert_eq!(r.after.inward_shells, 0);
        prop_assert_eq!(r.after.shells, 1);

        let (again, r2) = repair(&out, &RepairOptions::default()).unwrap();
        prop_assert!(r2.actions.is_empty(), "{:?}", r2.actions);
        prop_assert_eq!(again, out);
    }

    /// Commit `8bc2160`: `repair` mis-oriented cavities whose every vertex
    /// touched the outer shell.
    #[test]
    fn repair_preserves_all_vertices_touching_cavity(
        lo in proptest::array::uniform3(-100.0f64..100.0),
        size in proptest::array::uniform3(2.0f64..30.0),
        frac in proptest::array::uniform3(0.2f64..0.8),
        welded: bool,
        flip_all: bool,
        as_soup: bool,
        seed in any::<u64>(),
    ) {
        let base = inscribed_octahedron_box(lo, size, frac, welded);
        let mut rng = Rng::new(seed);
        let mut tris = base.triangles().to_vec();
        if flip_all {
            for t in &mut tris {
                *t = [t[0], t[2], t[1]];
            }
        }
        for t in &mut tris {
            if rng.below(3) == 0 {
                *t = [t[0], t[2], t[1]];
            }
        }
        rng.shuffle(&mut tris);
        let mut m = Mesh::new(base.vertices().to_vec(), tris).unwrap();
        if as_soup {
            m = fixtures::soup(&m);
        }

        let (out, r) = repair(&m, &RepairOptions::default()).unwrap();
        prop_assert!(r.after.is_solid(), "{:?}", r.after);
        prop_assert_eq!(r.after.shells, 2);
        prop_assert_eq!(r.after.inward_shells, 0);
        let want_vol = (5.0 / 6.0) * size[0] * size[1] * size[2];
        prop_assert!(
            close(volume(&out).unwrap(), want_vol),
            "got {} vs want {}",
            volume(&out).unwrap(),
            want_vol
        );
    }

    /// Commit `febd66e`: `surface_z` returned NaN at vertices of thin faces and
    /// `ThicknessMode::Normal` needed exact geometric consistency against
    /// `ThicknessMode::Vertical`.
    #[test]
    fn surface_z_at_thin_face_vertices_and_normal_vs_vertical_thickness(
        x0 in -500.0f64..500.0,
        y0 in -500.0f64..500.0,
        zs in proptest::array::uniform3(-500.0f64..500.0),
        theta in -std::f64::consts::PI..std::f64::consts::PI,
        len in 1.0f64..50.0,
        log_aspect in 3.0f64..7.0,
        along in 0.2f64..0.8,
        z0_top in -5.0f64..5.0,
        z0_bot in -5.0f64..5.0,
        grads in proptest::array::uniform4(-1.0f64..1.0),
        p in proptest::array::uniform2(-2.0f64..2.0),
    ) {
        // (a) Thin triangle with aspect ratio 1e3..1e7 queried at its 3 vertices.
        let aspect = 10f64.powf(log_aspect);
        let h = len / aspect;
        let (dx, dy) = (len * theta.cos(), len * theta.sin());
        let p0 = [x0, y0, zs[0]];
        let p1 = [x0 + dx, y0 + dy, zs[1]];
        let p2 = [x0 + along * dx - h * theta.sin(), y0 + along * dy + h * theta.cos(), zs[2]];
        prop_assert_ne!(orient2d([p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]), 0.0);
        let tri = Mesh::new(vec![p0, p1, p2], vec![[0, 1, 2]]).unwrap();
        let got_z = surface_z(&tri, &[[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]]);
        for i in 0..3 {
            prop_assert!(got_z[i].is_finite(), "vertex {i}: {:?}", got_z);
            prop_assert!(
                (got_z[i] - zs[i]).abs() <= 1e-12,
                "vertex {i}: got {} vs want {}",
                got_z[i],
                zs[i]
            );
        }

        // (b) Normal vs vertical thickness between two tilted planes.
        let top = plane_mesh(z0_top, grads[0], grads[1]);
        let bot = plane_mesh(z0_bot, grads[2], grads[3]);
        let vert = thickness(&top, &bot, &[p], ThicknessMode::Vertical).unwrap()[0];
        let norm = thickness(&top, &bot, &[p], ThicknessMode::Normal).unwrap()[0];
        prop_assert!(vert.is_finite() && norm.is_finite());
        if vert > 0.0 {
            prop_assert!(norm > 0.0, "vert={vert}, norm={norm}");
        } else if vert < 0.0 {
            prop_assert!(norm < 0.0, "vert={vert}, norm={norm}");
        } else {
            prop_assert_eq!(norm, 0.0);
        }
        prop_assert!(norm.abs() <= vert.abs() + 1e-12, "vert={vert}, norm={norm}");

        // Parallel tilted planes: Normal = Vertical / sqrt(1 + gx^2 + gy^2).
        let bot_par = plane_mesh(z0_bot, grads[0], grads[1]);
        let vert_par = thickness(&top, &bot_par, &[p], ThicknessMode::Vertical).unwrap()[0];
        let norm_par = thickness(&top, &bot_par, &[p], ThicknessMode::Normal).unwrap()[0];
        let want_par = vert_par / (1.0 + grads[0] * grads[0] + grads[1] * grads[1]).sqrt();
        prop_assert!(
            (norm_par - want_par).abs() <= 1e-11 * 1f64.max(want_par.abs()),
            "got {norm_par} vs want {want_par}"
        );
    }

    /// Commit `febd66e`: `transform` with negative determinant must flip faces
    /// to preserve solid orientation and reject non-affine or overflowing
    /// inputs.
    #[test]
    fn transform_negative_det_keeps_solid_and_rejects_bad_matrices(
        lo in proptest::array::uniform3(-50.0f64..50.0),
        size in proptest::array::uniform3(0.5f64..20.0),
        diag in proptest::array::uniform3(0.5f64..3.0),
        shears in proptest::array::uniform6(-1.5f64..1.5),
        shift in proptest::array::uniform3(-100.0f64..100.0),
        neg_det: bool,
        bad_col in 0usize..4,
        bad_delta in prop_oneof![-5.0f64..-0.25, 0.25f64..5.0],
    ) {
        let hi = [0, 1, 2].map(|k| lo[k] + size[k]);
        let box_m = fixtures::box_mesh(lo, hi);
        let d0 = if neg_det { -diag[0] } else { diag[0] };
        let l = [
            [1.0, 0.0, 0.0],
            [shears[0], 1.0, 0.0],
            [shears[1], shears[2], 1.0],
        ];
        let d = [
            [d0, 0.0, 0.0],
            [0.0, diag[1], 0.0],
            [0.0, 0.0, diag[2]],
        ];
        let u = [
            [1.0, shears[3], shears[4]],
            [0.0, 1.0, shears[5]],
            [0.0, 0.0, 1.0],
        ];
        let a = mat3_mul(mat3_mul(l, d), u);
        let det = d0 * diag[1] * diag[2];
        let mat = [
            [a[0][0], a[0][1], a[0][2], shift[0]],
            [a[1][0], a[1][1], a[1][2], shift[1]],
            [a[2][0], a[2][1], a[2][2], shift[2]],
            [0.0, 0.0, 0.0, 1.0],
        ];

        let out = transform(&box_m, mat).unwrap();
        prop_assert!(out.validate(0.0).unwrap().summary.is_solid());
        prop_assert!(close(
            volume(&out).unwrap(),
            det.abs() * volume(&box_m).unwrap()
        ));

        let mut bad_mat = mat;
        bad_mat[3][bad_col] += bad_delta;
        prop_assert!(matches!(transform(&box_m, bad_mat), Err(Error::InvalidInput(_))));

        let huge = fixtures::box_mesh([0.5e308; 3], [1.0e308; 3]);
        prop_assert!(matches!(translate(&huge, [1.0e308; 3]), Err(Error::InvalidInput(_))));
    }

    /// Commits `febd66e`, `09f7b6d`: `repair` with `weld_touching_shells` set
    /// to `false` vs `true` must keep solids valid, split shared contact
    /// vertices when `false`, preserve valid maps, and be idempotent.
    #[test]
    fn repair_weld_touching_shells_and_idempotent_maps(
        origin in proptest::array::uniform3(-1e3f64..1e3),
        s1 in proptest::array::uniform3(0.5f64..15.0),
        s2 in proptest::array::uniform3(0.5f64..15.0),
        edge_contact: bool,
        start_welded: bool,
    ) {
        let (m, _, _) = touching_box_parts(origin, s1, s2, edge_contact, start_welded);
        let shared_count = if edge_contact { 2 } else { 1 };

        let opts_split = RepairOptions {
            weld_touching_shells: false,
            ..RepairOptions::default()
        };
        let (out_split, r_split) = repair(&m, &opts_split).unwrap();
        prop_assert!(r_split.after.is_solid(), "{:?}", r_split.after);
        prop_assert_eq!(r_split.after.shells, 2);
        prop_assert_eq!(out_split.n_vertices(), 16);
        prop_assert_eq!(r_split.vertex_map.len(), m.n_vertices());
        prop_assert_eq!(r_split.face_map.len(), m.n_faces());
        let split_actions = r_split
            .actions
            .iter()
            .filter(|a| matches!(a, RepairAction::VertexSplit { .. }))
            .count();
        prop_assert_eq!(split_actions, if start_welded { shared_count } else { 0 });
        for (f, g) in r_split.face_map.iter().enumerate() {
            let g = g.expect("all faces kept");
            let in_c = m.corners(f as u32);
            let out_c = out_split.corners(g);
            prop_assert_eq!(in_c, out_c);
        }
        let (again_split, r_split_2) = repair(&out_split, &opts_split).unwrap();
        prop_assert!(r_split_2.actions.is_empty(), "{:?}", r_split_2.actions);
        prop_assert_eq!(again_split, out_split);

        let opts_weld = RepairOptions {
            weld_touching_shells: true,
            ..RepairOptions::default()
        };
        let (out_weld, r_weld) = repair(&m, &opts_weld).unwrap();
        prop_assert!(r_weld.after.is_solid(), "{:?}", r_weld.after);
        prop_assert_eq!(r_weld.after.shells, 2);
        prop_assert_eq!(out_weld.n_vertices(), 16 - shared_count);
        check_maps_exact(&m, &out_weld, &r_weld).map_err(TestCaseError::fail)?;
        let (again_weld, r_weld_2) = repair(&out_weld, &opts_weld).unwrap();
        prop_assert!(r_weld_2.actions.is_empty(), "{:?}", r_weld_2.actions);
        prop_assert_eq!(again_weld, out_weld);
    }
}
