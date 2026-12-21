use proptest::prelude::*;
use wireframes_core::fixtures::{self, Rng};
use wireframes_core::{Aabb, Mesh, vec3};
use wireframes_ops::{
    HoleFill, RepairOptions, RepairReport, ThicknessMode, area, box_volume, centroid, components,
    flip, repair, surface_z, thickness, transform, translate, volume, volume_by_elevation,
};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * 1f64.max(a.abs()).max(b.abs())
}

fn solid(which: usize) -> Mesh {
    match which {
        0 => fixtures::cube(),
        1 => fixtures::sphere(1),
        2 => fixtures::torus(8, 6),
        _ => fixtures::nested_shells(),
    }
}

fn plane(z0: f64, gx: f64, gy: f64) -> Mesh {
    let v = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
        .map(|[x, y]| [x, y, z0 + gx * x + gy * y])
        .to_vec();
    Mesh::new(v, vec![[0, 1, 2], [0, 2, 3]]).unwrap()
}

/// Shuffled faces and vertices, a few duplicated faces, about a third flipped,
/// then exploded into a soup.
fn scrambled(seed: u64, base: &Mesh) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut faces = base.triangles().to_vec();
    for _ in 0..rng.below(4) {
        let f = faces[rng.below(faces.len())];
        faces.push(f);
    }
    rng.shuffle(&mut faces);
    for t in faces.iter_mut() {
        if rng.below(3) == 0 {
            *t = [t[0], t[2], t[1]];
        }
    }
    let mut perm: Vec<u32> = (0..base.n_vertices() as u32).collect();
    rng.shuffle(&mut perm);
    let mut v = vec![[0.0; 3]; base.n_vertices()];
    for (i, &p) in perm.iter().enumerate() {
        v[p as usize] = base.vertices()[i];
    }
    let t = faces.iter().map(|t| t.map(|i| perm[i as usize])).collect();
    fixtures::soup(&Mesh::new(v, t).unwrap())
}

fn check_maps(input: &Mesh, out: &Mesh, r: &RepairReport) -> std::result::Result<(), String> {
    if r.vertex_map.len() != input.n_vertices() || r.face_map.len() != input.n_faces() {
        return Err("map lengths differ from the input".into());
    }
    for (f, m) in r.face_map.iter().enumerate() {
        let Some(g) = m else { continue };
        let mut want =
            input.triangles()[f].map(|i| r.vertex_map[i as usize].expect("corner of a kept face"));
        let mut got = out.triangles()[*g as usize];
        want.sort_unstable();
        got.sort_unstable();
        if want != got {
            return Err(format!("face {f}: {want:?} != {got:?}"));
        }
    }
    Ok(())
}

fn options() -> Vec<RepairOptions> {
    let mut all = vec![RepairOptions::default()];
    for how in [HoleFill::Fan, HoleFill::MinArea] {
        all.push(RepairOptions {
            fill_holes: Some(how),
            ..RepairOptions::default()
        });
    }
    all
}

fn open_surface(which: usize, seed: u64) -> Mesh {
    match which {
        0 => fixtures::open_cube(),
        1 => fixtures::flipped(&fixtures::open_cube()),
        2 => fixtures::pit_surface(6, seed),
        3 => plane(1.0, 0.5, -0.25),
        _ => Mesh::new(
            vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap(),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn volume_is_translation_invariant_and_flips_sign(
        which in 0usize..4,
        d in proptest::array::uniform3(-1e5..1e5f64),
    ) {
        let m = solid(which);
        let v = volume(&m).unwrap();
        prop_assert!(close(volume(&translate(&m, d).unwrap()).unwrap(), v));
        prop_assert_eq!(volume(&flip(&m)).unwrap(), -v);
    }

    #[test]
    fn box_measures_are_analytic(
        lo in proptest::array::uniform3(-1e3..1e3f64),
        size in proptest::array::uniform3(0.1..50.0f64),
    ) {
        let hi = [lo[0] + size[0], lo[1] + size[1], lo[2] + size[2]];
        let m = fixtures::box_mesh(lo, hi);
        let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        prop_assert!(close(volume(&m).unwrap(), d[0] * d[1] * d[2]));
        prop_assert!(close(area(&m), 2.0 * (d[0] * d[1] + d[1] * d[2] + d[0] * d[2])));
        let c = centroid(&m).unwrap();
        for k in 0..3 {
            let want = 0.5 * (lo[k] + hi[k]);
            prop_assert!((c[k] - want).abs() <= 1e-9 * 1f64.max(want.abs()).max(d[k]), "{:?}", c);
        }
    }

    #[test]
    fn elevation_slabs_sum_to_the_volume(which in 0usize..4, cuts in 1usize..8, seed in any::<u64>()) {
        let m = solid(which);
        let b = m.bounds().unwrap();
        let mut rng = Rng::new(seed);
        let mut edges: Vec<f64> = (0..cuts).map(|_| rng.uniform(b.min[2], b.max[2])).collect();
        edges.push(b.min[2] - 1.0);
        edges.push(b.max[2] + 1.0);
        edges.sort_by(f64::total_cmp);
        edges.dedup();
        let slabs = volume_by_elevation(&m, &edges).unwrap();
        prop_assert_eq!(slabs.len(), edges.len() - 1);
        prop_assert!(close(slabs.iter().sum(), volume(&m).unwrap()), "{:?}", slabs);
    }

    #[test]
    fn box_volumes_over_a_covering_grid_sum_to_the_volume(
        which in 0usize..4,
        n in proptest::array::uniform3(1usize..4),
        shift in proptest::array::uniform3(0.0..0.5f64),
    ) {
        let m = solid(which);
        let b = m.bounds().unwrap();
        let lo: [f64; 3] = std::array::from_fn(|k| b.min[k] - shift[k]);
        let step: [f64; 3] = std::array::from_fn(|k| (b.max[k] + 1.0 - lo[k]) / n[k] as f64);
        let faces: Vec<u32> = (0..m.n_faces() as u32).collect();
        let mut total = 0.0;
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    let at = [i, j, k];
                    let min: [f64; 3] = std::array::from_fn(|a| lo[a] + at[a] as f64 * step[a]);
                    let max: [f64; 3] = std::array::from_fn(|a| lo[a] + (at[a] + 1) as f64 * step[a]);
                    total += box_volume(&m, &faces, &Aabb { min, max });
                }
            }
        }
        prop_assert!(close(total, volume(&m).unwrap()), "{} {}", total, volume(&m).unwrap());
    }

    #[test]
    fn repair_restores_a_scrambled_solid_and_is_idempotent(which in 0usize..4, seed in any::<u64>()) {
        let base = solid(which);
        let m = scrambled(seed, &base);
        let (out, r) = repair(&m, &RepairOptions::default()).unwrap();
        prop_assert!(r.after.is_solid(), "{:?}", r.after);
        prop_assert!(close(volume(&out).unwrap(), volume(&base).unwrap()));
        check_maps(&m, &out, &r).map_err(TestCaseError::fail)?;
        let (again, r2) = repair(&out, &RepairOptions::default()).unwrap();
        prop_assert!(r2.actions.is_empty(), "{:?}", r2.actions);
        prop_assert_eq!(again, out);
    }

    #[test]
    fn repair_of_open_surfaces_is_idempotent(which in 0usize..5, seed in any::<u64>(), opt in 0usize..3) {
        let opts = &options()[opt];
        let m = open_surface(which, seed);
        let (out, r) = repair(&m, opts).unwrap();
        check_maps(&m, &out, &r).map_err(TestCaseError::fail)?;
        prop_assert_eq!(r.after.degenerate_faces, 0);
        let (again, r2) = repair(&out, opts).unwrap();
        prop_assert!(r2.actions.is_empty(), "{:?}", r2.actions);
        prop_assert_eq!(again, out);
    }

    #[test]
    fn components_partition_faces_and_volume(
        lows in proptest::collection::vec(proptest::array::uniform3(-10.0..10.0f64), 1..5),
        which in 0usize..4,
    ) {
        let mut parts: Vec<Mesh> = lows
            .iter()
            .map(|&lo| fixtures::box_mesh(lo, [lo[0] + 1.0, lo[1] + 2.0, lo[2] + 0.5]))
            .collect();
        parts.push(fixtures::translated(&solid(which), [30.0, 0.0, 0.0]));
        let m = Mesh::concat(&parts.iter().collect::<Vec<_>>()).unwrap();
        let cs = components(&m).unwrap();
        prop_assert_eq!(cs.iter().map(Mesh::n_faces).sum::<usize>(), m.n_faces());
        let sum: f64 = cs.iter().map(|c| volume(c).unwrap()).sum();
        prop_assert!(close(sum, volume(&m).unwrap()), "{} {}", sum, volume(&m).unwrap());
    }

    #[test]
    fn vertical_thickness_of_two_planes_is_analytic(
        a in -50.0..50.0f64, b in -50.0..50.0f64,
        g in proptest::array::uniform4(-1.0..1.0f64),
        p in proptest::array::uniform2(0.0..10.0f64),
    ) {
        let t = thickness(&plane(a, g[0], g[1]), &plane(b, g[2], g[3]), &[p], ThicknessMode::Vertical)
            .unwrap()[0];
        let want = (a + g[0] * p[0] + g[1] * p[1]) - (b + g[2] * p[0] + g[3] * p[1]);
        prop_assert!(close(t, want), "{} {}", t, want);
    }

    #[test]
    fn affine_transform_scales_volume_by_abs_det(
        which in 0usize..4,
        a in proptest::array::uniform3(proptest::array::uniform3(-3.0..3.0f64)),
        t in proptest::array::uniform3(-50.0..50.0f64),
    ) {
        let det = vec3::det3(a);
        prop_assume!(det.abs() > 0.2);
        let m = solid(which);
        let mat = [
            [a[0][0], a[0][1], a[0][2], t[0]],
            [a[1][0], a[1][1], a[1][2], t[1]],
            [a[2][0], a[2][1], a[2][2], t[2]],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let out = transform(&m, mat).unwrap();
        let v = volume(&out).unwrap();
        prop_assert!(v > 0.0, "volume should remain positive: {v}");
        prop_assert!(
            close(v, det.abs() * volume(&m).unwrap()),
            "{v} vs {}",
            det.abs() * volume(&m).unwrap()
        );
    }
}

#[test]
fn repair_flips_inward_self_touching_and_edge_touching_shells() {
    let modes = [
        ("default", RepairOptions::default(), 16usize),
        (
            "weld_touching_shells",
            RepairOptions {
                weld_touching_shells: true,
                ..RepairOptions::default()
            },
            14,
        ),
        (
            "no_weld",
            RepairOptions {
                weld: None,
                ..RepairOptions::default()
            },
            14,
        ),
    ];

    let self_touch = fixtures::flipped(&fixtures::voxels(&fixtures::EDGE_LOOP));
    assert_eq!(self_touch.validate(0.0).unwrap().summary.inward_shells, 1);
    for (name, opts, _) in &modes {
        let (out, r) = repair(&self_touch, opts).unwrap();
        assert!(r.after.is_solid(), "EDGE_LOOP {name}: {:?}", r.after);
        assert_eq!(r.after.inward_shells, 0, "EDGE_LOOP {name}");
        assert_eq!(r.after.shells, 1, "EDGE_LOOP {name}");
        assert!(close(volume(&out).unwrap(), 5.0), "EDGE_LOOP {name}");
        let (again, r2) = repair(&out, opts).unwrap();
        assert!(r2.actions.is_empty(), "EDGE_LOOP {name}: {:?}", r2.actions);
        assert_eq!(again, out, "EDGE_LOOP {name}");
    }

    let welded_touch = fixtures::flipped(&fixtures::edge_touching_cubes(true));
    for (name, opts, want_verts) in &modes {
        let (out, r) = repair(&welded_touch, opts).unwrap();
        assert!(r.after.is_solid(), "edge_touching {name}: {:?}", r.after);
        assert_eq!(r.after.inward_shells, 0, "edge_touching {name}");
        assert_eq!(r.after.shells, 2, "edge_touching {name}");
        assert_eq!(out.n_vertices(), *want_verts, "edge_touching {name}");
        assert!(close(volume(&out).unwrap(), 2.0), "edge_touching {name}");
        let (again, r2) = repair(&out, opts).unwrap();
        assert!(
            r2.actions.is_empty(),
            "edge_touching {name}: {:?}",
            r2.actions
        );
        assert_eq!(again, out, "edge_touching {name}");
    }
}

#[test]
fn transform_flips_reflections_at_extreme_scales() {
    let cube = fixtures::cube();
    let t0 = cube.triangles()[0];
    let flipped_t0 = [t0[0], t0[2], t0[1]];

    let tiny = 1e-110;
    let m_tiny = [
        [-tiny, 0.0, 0.0, 0.0],
        [0.0, tiny, 0.0, 0.0],
        [0.0, 0.0, tiny, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let out_tiny = transform(&cube, m_tiny).unwrap();
    assert_eq!(out_tiny.triangles()[0], flipped_t0);
    assert!(out_tiny.validate(0.0).unwrap().summary.is_solid());

    let small_cube = cube
        .clone()
        .with_vertices(
            cube.vertices()
                .iter()
                .map(|p| p.map(|x| x * 1e-100))
                .collect(),
        )
        .unwrap();
    let huge = 1e110;
    for mat in [
        [
            [-huge, 0.0, 0.0, 0.0],
            [0.0, huge, 0.0, 0.0],
            [0.0, 0.0, huge, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        [
            [huge, huge, 0.0, 0.0],
            [2.0 * huge, huge, 0.0, 0.0],
            [0.0, 0.0, huge, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    ] {
        let out_huge = transform(&small_cube, mat).unwrap();
        assert_eq!(out_huge.triangles()[0], flipped_t0);
        assert!(out_huge.validate(0.0).unwrap().summary.is_solid());
        assert!(volume(&out_huge).unwrap() > 0.0);
    }
}

#[test]
fn thickness_normal_handles_degenerate_faces_and_surface_z_handles_extreme_scale() {
    let top = plane(5.0, 0.0, 0.0);
    let mut bv = plane(1.0, 0.0, 0.0).vertices().to_vec();
    bv.push([5.0, 0.0, 1.0]);
    let bottom = Mesh::new(bv, vec![[0, 0, 1], [0, 4, 1], [0, 1, 2], [0, 2, 3]]).unwrap();
    let t = thickness(
        &top,
        &bottom,
        &[[5.0, 5.0], [0.0, 0.0], [5.0, 0.0]],
        ThicknessMode::Normal,
    )
    .unwrap();
    for x in &t {
        assert!(x.is_finite() && close(*x, 4.0), "{t:?}");
    }

    let s = 1e160;
    let big = Mesh::new(
        vec![[0.0, 0.0, 10.0], [s, 0.0, 20.0], [0.0, s, 30.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let zs = surface_z(
        &big,
        &[
            [0.25 * s, 0.25 * s],
            [0.0, 0.0],
            [s, 0.0],
            [0.0, s],
            [0.5 * s, 0.5 * s],
        ],
    );
    for (&got, want) in zs.iter().zip([17.5, 10.0, 20.0, 30.0, 25.0]) {
        assert!(got.is_finite() && close(got, want), "{got} vs {want}");
    }

    let thin = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 1.0 / 3.0, 0.0], [3.0, 1.0, 10.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let zt = surface_z(&thin, &[[0.0, 0.0], [1.0, 1.0 / 3.0], [3.0, 1.0]]);
    for (&got, want) in zt.iter().zip([0.0, 0.0, 10.0]) {
        assert!(got.is_finite() && close(got, want), "{got} vs {want}");
    }
}

#[test]
fn touching_shells_measure_and_split_into_components() {
    use wireframes_ops::{centroid, components, volume, volume_by_elevation};
    for (name, m, c) in [
        (
            "edge, apart",
            fixtures::edge_touching_cubes(false),
            [1.0, 1.0, 0.5],
        ),
        (
            "edge, welded",
            fixtures::edge_touching_cubes(true),
            [1.0, 1.0, 0.5],
        ),
        ("vertex", fixtures::vertex_touching_cubes(), [1.0, 1.0, 1.0]),
    ] {
        let v = volume(&m).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!((v - 2.0).abs() < 1e-12, "{name}: {v}");
        let g = centroid(&m).unwrap();
        assert!((0..3).all(|k| (g[k] - c[k]).abs() < 1e-12), "{name}: {g:?}");
        let slabs = volume_by_elevation(&m, &[-1.0, 0.5, 1.0, 3.0]).unwrap();
        assert!(
            (slabs.iter().sum::<f64>() - 2.0).abs() < 1e-12,
            "{name}: {slabs:?}"
        );
        let parts = components(&m).unwrap();
        assert_eq!(parts.len(), 2, "{name}");
        for p in &parts {
            assert!((volume(p).unwrap() - 1.0).abs() < 1e-12, "{name}");
            assert!(p.validate(0.0).unwrap().summary.is_solid(), "{name}");
        }
    }
}
