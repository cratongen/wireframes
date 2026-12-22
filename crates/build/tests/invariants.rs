use std::collections::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use proptest::prelude::*;
use wireframes_build::{
    DecimateOptions, DtmOptions, LoftOptions, close_to_elevation, contours, decimate, dtm, extrude,
    loft, offset, remesh, smooth_taubin, triangulate_polygons,
};
use wireframes_core::fixtures::{Rng, box_mesh, cube, pit_surface, random_points, sphere, torus};
use wireframes_core::predicates::{incircle, orient2d};
use wireframes_core::tolerance::key2;
use wireframes_core::vec3::{cross, dot, normalize};
use wireframes_core::{Error, Mesh, Polylines};
use wireframes_query::SurfaceIndex;

#[test]
fn dtm_tiny_min_spacing_does_not_panic() {
    let pts = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
    let r = catch_unwind(|| {
        dtm(
            &pts,
            &DtmOptions {
                min_spacing: 1e-300,
                ..Default::default()
            },
        )
    });
    assert!(r.is_ok(), "dtm panicked for min_spacing = 1e-300");
}

#[test]
fn dtm_crossing_at_a_vertex_of_the_second_breakline_takes_z_of_the_first() {
    let pts = [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [4.0, 4.0, 0.0],
        [0.0, 4.0, 0.0],
    ];
    let lines = Polylines::from_parts(
        vec![
            vec![[1.0, 2.0, 10.0], [3.0, 2.0, 20.0]],
            vec![[2.0, 1.0, -5.0], [2.0, 2.0, -5.0], [2.0, 3.0, -5.0]],
        ],
        vec![false, false],
        None,
    )
    .unwrap();
    let m = dtm(
        &pts,
        &DtmOptions {
            breaklines: Some(&lines),
            ..Default::default()
        },
    )
    .unwrap();
    let at = m
        .vertices()
        .iter()
        .find(|p| p[0] == 2.0 && p[1] == 2.0)
        .unwrap();
    assert_eq!(
        at[2], 15.0,
        "crossing of the two breaklines at (2, 2) should take z along the first breakline"
    );
}

#[test]
fn decimate_face_with_repeated_vertex_does_not_panic() {
    let v = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
    ];
    let m = Mesh::new(v, vec![[0, 1, 2], [0, 2, 3], [1, 4, 4]]).unwrap();
    let r = catch_unwind(AssertUnwindSafe(|| {
        decimate(
            &m,
            &DecimateOptions {
                target_faces: Some(1),
                ..Default::default()
            },
        )
    }));
    assert!(
        r.is_ok(),
        "decimate panicked on a face with a repeated vertex"
    );
    assert!(matches!(r.unwrap(), Err(Error::InvalidInput(_))));
    let r = catch_unwind(AssertUnwindSafe(|| remesh(&m, 0.5, 2)));
    assert!(
        r.is_ok(),
        "remesh panicked on a face with a repeated vertex"
    );
    assert!(matches!(r.unwrap(), Err(Error::InvalidInput(_))));
}

#[test]
fn dtm_point_on_a_breakline_keeps_its_z() {
    let pts = [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [4.0, 4.0, 0.0],
        [0.0, 4.0, 0.0],
        [2.0, 2.0, 7.0],
    ];
    let lines = Polylines::from_parts(
        vec![vec![[1.0, 2.0, 10.0], [3.0, 2.0, 20.0]]],
        vec![false],
        None,
    )
    .unwrap();
    let m = dtm(
        &pts,
        &DtmOptions {
            breaklines: Some(&lines),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(&m.vertices()[..pts.len()], &pts[..]);
}

#[test]
fn dtm_tiny_min_spacing_on_utm_coordinates_keeps_distinct_points() {
    let pts = [
        [7.0e6, 7.0e6, 0.0],
        [7.0e6 + 1.0, 7.0e6, 1.0],
        [7.0e6, 7.0e6 + 1.0, 2.0],
        [7.0e6, 7.0e6, 3.0],
    ];
    let m = dtm(
        &pts,
        &DtmOptions {
            min_spacing: 1e-13,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(m.vertices(), &pts[..3]);
}

#[test]
fn close_to_elevation_bowtie_is_solid_or_refused() {
    let v = vec![
        [0.0, 0.0, 10.0],
        [1.0, 0.0, 10.0],
        [1.0, 1.0, 10.0],
        [2.0, 1.0, 10.0],
        [2.0, 2.0, 10.0],
    ];
    let m = Mesh::new(v, vec![[0, 1, 2], [2, 3, 4]]).unwrap();
    if let Ok(s) = close_to_elevation(&m, 0.0) {
        let r = s.validate(0.0).unwrap();
        assert!(r.summary.is_solid(), "{:?}", r.summary);
    }
}

#[test]
fn close_to_elevation_volume_equals_cut_fill_against_flat_plane() {
    let top = pit_surface(12, 3);
    let flat = Mesh::new(
        top.vertices().iter().map(|p| [p[0], p[1], 0.0]).collect(),
        top.triangles().to_vec(),
    )
    .unwrap();
    let s = close_to_elevation(&top, 0.0).unwrap();
    let vol = wireframes_ops::volume(&s).unwrap();
    let cf = wireframes_boolean::cut_fill(&flat, &top, None).unwrap();
    let net = cf.net.abs();
    assert!(
        (vol - net).abs() <= 1e-9 * vol.max(1.0),
        "volume {vol} vs cut_fill net {net} ({cf:?})"
    );
}

#[test]
fn contour_through_a_row_of_vertices_is_one_straight_line_on_the_plane() {
    let n = 5u32;
    let mut v = vec![];
    for j in 0..n {
        for i in 0..n {
            let (x, y) = (i as f64, j as f64);
            v.push([x, y, x]);
        }
    }
    let id = |i: u32, j: u32| j * n + i;
    let mut f = vec![];
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            f.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            f.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let m = Mesh::new(v, f).unwrap();
    let p = contours(&m, &[2.0]).unwrap();
    assert_eq!(p.len(), 1, "expected one contour line, got {}", p.len());
    for q in p.part(0) {
        assert_eq!(q[0], 2.0);
        assert_eq!(q[2], 2.0);
    }
}

#[test]
fn loft_squares_with_different_vertex_counts_is_a_box() {
    let a = 3.0;
    let h = 2.0;
    let dense = vec![
        [0.0, 0.0, 0.0],
        [a / 2.0, 0.0, 0.0],
        [a, 0.0, 0.0],
        [a, a / 2.0, 0.0],
        [a, a, 0.0],
        [a / 2.0, a, 0.0],
        [0.0, a, 0.0],
        [0.0, a / 2.0, 0.0],
    ];
    let sparse = vec![[0.0, 0.0, h], [a, 0.0, h], [a, a, h], [0.0, a, h]];
    let p = Polylines::from_parts(vec![dense, sparse], vec![true, true], None).unwrap();
    let m = loft(&p, &LoftOptions::default()).unwrap();
    let got = wireframes_ops::volume(&m).unwrap();
    let want = a * a * h;
    assert!((got - want).abs() <= 1e-9 * want, "{got} vs {want}");
}

fn sampled_hausdorff(a: &Mesh, b: &Mesh) -> f64 {
    let samples = |m: &Mesh| -> Vec<[f64; 3]> {
        let mut s = m.vertices().to_vec();
        for t in m.triangles() {
            let c = t.map(|i| m.vertices()[i as usize]);
            s.push([0, 1, 2].map(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0));
            for e in 0..3 {
                let (p, q) = (c[e], c[(e + 1) % 3]);
                s.push([0, 1, 2].map(|k| (p[k] + q[k]) / 2.0));
            }
        }
        s
    };
    let one =
        |m: &Mesh, idx: &SurfaceIndex| idx.distance(&samples(m)).into_iter().fold(0.0, f64::max);
    one(a, &SurfaceIndex::new(b)).max(one(b, &SurfaceIndex::new(a)))
}

#[test]
fn remesh_keeps_closed_inputs_closed_and_near() {
    let cases: Vec<(&str, Mesh, Vec<f64>)> = vec![
        ("cube", cube(), vec![0.2, 0.35, 0.5, 0.9]),
        (
            "slab",
            box_mesh([0.0; 3], [4.0, 4.0, 0.2]),
            vec![0.3, 0.6, 1.0],
        ),
        ("torus", torus(16, 8), vec![0.3, 0.6]),
        ("sphere", sphere(2), vec![0.15, 0.4]),
    ];
    let mut failures = vec![];
    for (name, m, ls) in cases {
        for l in ls {
            let r = remesh(&m, l, 5).unwrap();
            let rep = r.validate(0.0).unwrap();
            let h = sampled_hausdorff(&m, &r);
            if !r.is_closed() || rep.summary.non_manifold_edges > 0 || h >= l {
                failures.push(format!(
                    "{name} l={l}: closed={} non_manifold_edges={} hausdorff={h}",
                    r.is_closed(),
                    rep.summary.non_manifold_edges
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn decimate_keeps_closed_manifold(which in 0usize..3, frac in 0.05f64..0.9, preserve: bool) {
        let m = match which {
            0 => sphere(2),
            1 => torus(12, 6),
            _ => box_mesh([0.0; 3], [3.0, 1.0, 0.5]),
        };
        let target = ((m.n_faces() as f64) * frac) as usize;
        let d = decimate(&m, &DecimateOptions { target_faces: Some(target), preserve_boundary: preserve, ..Default::default() }).unwrap();
        let s = d.validate(0.0).unwrap().summary;
        prop_assert!(d.is_closed(), "{:?}", s);
        prop_assert_eq!(s.non_manifold_edges, 0);
        prop_assert_eq!(s.non_manifold_vertices, 0);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]
    #[test]
    fn remesh_boxes_stay_closed_and_near(
        sx in 0.1f64..4.0, sy in 0.1f64..4.0, sz in 0.1f64..4.0, l in 0.3f64..1.2,
    ) {
        let m = box_mesh([0.0; 3], [sx, sy, sz]);
        let r = remesh(&m, l, 3).unwrap();
        let s = r.validate(0.0).unwrap().summary;
        prop_assert!(r.is_closed(), "{:?}", s);
        prop_assert_eq!(s.non_manifold_edges, 0);
        let h = sampled_hausdorff(&m, &r);
        prop_assert!(h < l, "hausdorff {} >= edge_length {}", h, l);
    }
}

#[test]
fn remesh_thin_slab_keeps_its_corners_within_edge_length() {
    let m = box_mesh([0.0; 3], [4.0, 4.0, 0.2]);
    let l = 1.0;
    let r = remesh(&m, l, 5).unwrap();
    let in_to_out = SurfaceIndex::new(&r)
        .distance(m.vertices())
        .into_iter()
        .fold(0.0, f64::max);
    let (v0, v1) = (
        wireframes_ops::volume(&m).unwrap(),
        wireframes_ops::volume(&r).unwrap(),
    );
    assert!(
        in_to_out < l,
        "input corner lies {in_to_out} from the remeshed slab ({} faces, volume {v0} -> {v1})",
        r.n_faces()
    );
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let solid = sphere(2);
    let big_solid = sphere(4);
    let top = pit_surface(30, 3);
    let pts = random_points(11, 2000, [0.0; 3], [100.0, 100.0, 10.0]);
    let boundary = Polylines::from_parts(
        vec![vec![
            [10.0, 10.0, 0.0],
            [90.0, 10.0, 0.0],
            [90.0, 90.0, 0.0],
            [10.0, 90.0, 0.0],
        ]],
        vec![true],
        None,
    )
    .unwrap();
    let loft_sections = Polylines::from_parts(
        (0..4)
            .map(|k| regular_ring(12, 3.0 + k as f64 * 0.2, k as f64 * 2.0))
            .collect(),
        vec![true; 4],
        None,
    )
    .unwrap();
    let multi_poly = Polylines::from_parts(
        (0..4)
            .map(|k| {
                let ox = k as f64 * 10.0;
                vec![
                    [ox, 0.0, 0.0],
                    [ox + 5.0, 0.0, 0.0],
                    [ox + 5.0, 5.0, 0.0],
                    [ox, 5.0, 0.0],
                ]
            })
            .collect(),
        vec![true; 4],
        None,
    )
    .unwrap();
    let run = |n: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                (
                    remesh(&solid, 0.3, 3).unwrap(),
                    decimate(
                        &big_solid,
                        &DecimateOptions {
                            target_faces: Some(big_solid.n_faces() / 2),
                            ..Default::default()
                        },
                    )
                    .unwrap(),
                    offset(&big_solid, 0.05).unwrap(),
                    close_to_elevation(&top, 0.0).unwrap(),
                    smooth_taubin(&big_solid, 5, 0.5, -0.53, true).unwrap(),
                    dtm(
                        &pts,
                        &DtmOptions {
                            boundary: Some(&boundary),
                            max_edge: Some(15.0),
                            ..Default::default()
                        },
                    )
                    .unwrap(),
                    contours(&top, &[95.0, 98.0, 100.0, 102.0]).unwrap(),
                    loft(&loft_sections, &LoftOptions::default()).unwrap(),
                    triangulate_polygons(&multi_poly).unwrap(),
                )
            })
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn remesh_refuses_sub_ulp_edge_length_at_unit_and_utm_coordinates() {
    let unit = cube();
    for l in [1e-20, 1e-16] {
        assert!(
            matches!(remesh(&unit, l, 1), Err(Error::InvalidInput(_))),
            "expected InvalidInput for unit cube with edge_length = {l}"
        );
    }
    let utm = box_mesh([7.0e6, 7.0e6, 0.0], [7.0e6 + 10.0, 7.0e6 + 10.0, 10.0]);
    for l in [1e-10, 1e-9] {
        assert!(
            matches!(remesh(&utm, l, 1), Err(Error::InvalidInput(_))),
            "expected InvalidInput for UTM box with edge_length = {l}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn remesh_refuses_edge_length_below_coordinate_ulp(
        exp in 0i32..10,
        frac in 0.01f64..1.0,
    ) {
        let origin = 10.0f64.powi(exp);
        let m = box_mesh([origin, origin, 0.0], [origin + 1.0, origin + 1.0, 1.0]);
        let max_coord = origin + 1.0;
        let ulp = max_coord.next_up() - max_coord;
        let l = frac * ulp;
        prop_assert!(matches!(remesh(&m, l, 2), Err(Error::InvalidInput(_))));
    }
}

fn regular_ring(n: usize, r: f64, z: f64) -> Vec<[f64; 3]> {
    (0..n)
        .map(|k| {
            let t = std::f64::consts::TAU * k as f64 / n as f64;
            [r * t.cos(), r * t.sin(), z]
        })
        .collect()
}

#[test]
fn loft_extreme_scale_does_not_panic() {
    for s in [1e150_f64, 1e155_f64] {
        let sq = |z: f64| vec![[0.0, 0.0, z], [s, 0.0, z], [s, s, z], [0.0, s, z]];
        let p = Polylines::from_parts(vec![sq(0.0), sq(s)], vec![true, true], None).unwrap();
        let open = catch_unwind(AssertUnwindSafe(|| {
            loft(&p, &LoftOptions { cap_ends: false })
        }));
        assert!(open.is_ok(), "loft(cap_ends=false) panicked at scale {s}");
        let m = open.unwrap().unwrap();
        assert_eq!(m.n_faces(), 8);

        let capped = catch_unwind(AssertUnwindSafe(|| {
            loft(&p, &LoftOptions { cap_ends: true })
        }));
        assert!(capped.is_ok(), "loft(cap_ends=true) panicked at scale {s}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn loft_extreme_scale_never_panics(
        exp in 140i32..=156,
        n0 in 3usize..9,
        n1 in 3usize..9,
        cap_ends: bool,
    ) {
        let r = 10.0f64.powi(exp);
        let p = Polylines::from_parts(
            vec![regular_ring(n0, r, 0.0), regular_ring(n1, r, r)],
            vec![true, true],
            None,
        )
        .unwrap();
        let res = catch_unwind(AssertUnwindSafe(|| loft(&p, &LoftOptions { cap_ends })));
        prop_assert!(res.is_ok(), "loft panicked at scale 1e{exp}");
        if !cap_ends {
            let m = res.unwrap().unwrap();
            prop_assert_eq!(m.n_faces(), n0 + n1);
        }
    }
}

#[test]
fn offset_rejects_collapsing_degenerate_mesh() {
    let r = offset(&cube(), -0.5 * 3.0f64.sqrt());
    match r {
        Err(Error::InvalidMesh { report, .. }) => {
            assert!(
                report.summary.degenerate_faces > 0,
                "expected degenerate_faces > 0, got {:?}",
                report.summary
            );
        }
        other => panic!("expected InvalidMesh for collapsed cube, got {other:?}"),
    }
    let slab = box_mesh([0.0; 3], [4.0, 4.0, 1.0]);
    assert!(matches!(
        offset(&slab, -0.5 * 3.0f64.sqrt()),
        Err(Error::InvalidMesh { .. })
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn offset_rejects_collapsing_boxes(k in -6i32..=6) {
        let s = 2.0f64.powi(k);
        let m = box_mesh([0.0; 3], [s, s, s]);
        let collapsed = offset(&m, -0.5 * s * 3.0f64.sqrt());
        prop_assert!(
            matches!(
                collapsed,
                Err(Error::InvalidMesh { report, .. }) if report.summary.degenerate_faces > 0
            ),
            "expected collapsing offset to fail with degenerate_faces > 0"
        );
        prop_assert!(
            matches!(
                offset(&m, -s * 3.0f64.sqrt()),
                Err(Error::InvalidMesh { .. })
            ),
            "expected inverting offset to fail with InvalidMesh"
        );
        for d in [-0.1 * s, 0.2 * s] {
            let ok = offset(&m, d).unwrap();
            prop_assert!(ok.validate(0.0).unwrap().summary.is_solid());
        }
    }
}

#[test]
fn close_to_elevation_rejects_pinched_figure_8_boundary() {
    let v = vec![
        [1.0, 1.0, 10.0],
        [2.0, 1.0, 10.0],
        [2.0, 2.0, 10.0],
        [0.0, 0.0, 10.0],
        [1.0, 0.0, 10.0],
    ];
    for tris in [vec![[0, 1, 2], [3, 4, 0]], vec![[3, 4, 0], [0, 1, 2]]] {
        let m = Mesh::new(v.clone(), tris).unwrap();
        assert!(
            matches!(close_to_elevation(&m, 0.0), Err(Error::InvalidInput(_))),
            "pinched figure-8 boundary must be refused"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn close_to_elevation_valid_height_field_conserves_volume(
        seed in 0u64..10_000,
        nx in 2u32..7,
        ny in 2u32..7,
        above_surface: bool,
    ) {
        let mut rng = Rng::new(seed);
        let mut verts = Vec::with_capacity((nx * ny) as usize);
        for j in 0..ny {
            for i in 0..nx {
                verts.push([i as f64, j as f64, rng.uniform(10.0, 50.0)]);
            }
        }
        let id = |i: u32, j: u32| j * nx + i;
        let mut tris = Vec::with_capacity(2 * ((nx - 1) * (ny - 1)) as usize);
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let surf = Mesh::new(verts, tris).unwrap();
        let z0 = if above_surface {
            rng.uniform(55.0, 90.0)
        } else {
            rng.uniform(-20.0, 5.0)
        };
        let want: f64 = (0..surf.n_faces() as u32)
            .map(|f| {
                let c = surf.corners(f);
                let area = 0.5 * orient2d([c[0][0], c[0][1]], [c[1][0], c[1][1]], [c[2][0], c[2][1]]);
                area * ((c[0][2] + c[1][2] + c[2][2]) / 3.0 - z0).abs()
            })
            .sum();
        let solid = close_to_elevation(&surf, z0).unwrap();
        let report = solid.validate(0.0).unwrap();
        prop_assert!(report.summary.is_solid(), "{:?}", report.summary);
        let got = wireframes_ops::volume(&solid).unwrap();
        prop_assert!(
            (got - want).abs() <= 1e-9 * want.max(1.0),
            "volume {got} vs integral {want}"
        );
    }
}

#[test]
fn dtm_min_spacing_1e_200_merges_exact_duplicates() {
    let pts = [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 2.0],
        [0.0, 1.0, 3.0],
        [0.0, 0.0, 99.0],
        [1.0, 0.0, 99.0],
    ];
    let m = dtm(
        &pts,
        &DtmOptions {
            min_spacing: 1e-200,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(m.vertices(), &pts[..3]);
    assert_eq!(m.n_faces(), 1);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn dtm_sub_1e154_min_spacing_merges_exact_duplicates(
        seed in 0u64..10_000,
        n in 3usize..40,
        exp in 155i32..=300,
    ) {
        let raw = random_points(seed, n, [0.0; 3], [100.0, 100.0, 10.0]);
        let mut seen = HashSet::new();
        let pts: Vec<[f64; 3]> = raw
            .into_iter()
            .filter(|p| seen.insert(key2([p[0], p[1]])))
            .collect();
        prop_assume!(pts.len() >= 3);
        let mut all = pts.clone();
        all.extend(pts.iter().map(|&[x, y, z]| [x, y, z + 5.0]));
        let m = dtm(
            &all,
            &DtmOptions {
                min_spacing: 10.0f64.powi(-exp),
                ..Default::default()
            },
        )
        .unwrap();
        prop_assert_eq!(m.vertices(), &pts[..]);
    }
}

fn ortho_frame(alpha: f64, beta: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let (ca, sa) = (alpha.cos(), alpha.sin());
    let (cb, sb) = (beta.cos(), beta.sin());
    let u = [ca, sa, 0.0];
    let w = [-sa * cb, ca * cb, sb];
    let n = normalize(cross(u, w));
    (u, w, n)
}

fn star_ring_2d(rng: &mut Rng, n: usize, r_min: f64, r_max: f64) -> Vec<[f64; 2]> {
    (0..n)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / n as f64;
            let r = rng.uniform(r_min, r_max);
            [r * a.cos(), r * a.sin()]
        })
        .collect()
}

fn area_2d(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    let sum: f64 = (0..n)
        .map(|i| {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    0.5 * sum.abs()
}

fn embed_ring(ring: &[[f64; 2]], u: [f64; 3], w: [f64; 3], ccw: bool) -> Vec<[f64; 3]> {
    let mut out: Vec<[f64; 3]> = ring
        .iter()
        .map(|&[x, y]| [0, 1, 2].map(|k| x * u[k] + y * w[k]))
        .collect();
    if !ccw {
        out.reverse();
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn extrude_conserves_volume_on_tilted_polygons(
        seed in 0u64..10_000,
        n in 3usize..16,
        alpha in 0.0f64..std::f64::consts::TAU,
        beta in -1.2f64..1.2,
        ccw: bool,
        with_hole: bool,
    ) {
        let mut rng = Rng::new(seed);
        let (u, w, normal) = ortho_frame(alpha, beta);
        let su = rng.uniform(-5.0, 5.0);
        let sw = rng.uniform(-5.0, 5.0);
        let sn = rng.uniform(0.5, 10.0) * if rng.below(2) == 0 { -1.0 } else { 1.0 };
        let v = [0, 1, 2].map(|k| su * u[k] + sw * w[k] + sn * normal[k]);
        let outer_2d = star_ring_2d(&mut rng, n, 4.0, 10.0);
        let mut want_area = area_2d(&outer_2d);
        let mut parts = vec![embed_ring(&outer_2d, u, w, ccw)];
        if with_hole {
            let hole_2d = star_ring_2d(&mut rng, 3 + (seed as usize % 4), 0.5, 1.5);
            want_area -= area_2d(&hole_2d);
            parts.push(embed_ring(&hole_2d, u, w, !ccw));
        }
        let k = parts.len();
        let p = Polylines::from_parts(parts, vec![true; k], Some(vec![0; k])).unwrap();
        let m = extrude(&p, v).unwrap();
        let report = m.validate(0.0).unwrap();
        prop_assert!(report.summary.is_solid(), "{:?}", report.summary);
        let want = want_area * dot(normal, v).abs();
        let got = wireframes_ops::volume(&m).unwrap();
        prop_assert!(
            (got - want).abs() <= 1e-9 * want.max(1.0),
            "volume {got} vs {want}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn smooth_taubin_preserve_volume_conserves_volume_and_topology(
        which in 0usize..3,
        iterations in 1usize..8,
        lambda in 0.1f64..0.4,
        gap in 0.01f64..0.05,
    ) {
        let m = match which {
            0 => sphere(1),
            1 => sphere(2),
            _ => torus(16, 8),
        };
        let v0 = wireframes_ops::volume(&m).unwrap();
        let mu = -(lambda + gap);
        let s = smooth_taubin(&m, iterations, lambda, mu, true).unwrap();
        prop_assert_eq!(s.triangles(), m.triangles());
        prop_assert_eq!(s.n_vertices(), m.n_vertices());
        prop_assert!(s.validate(0.0).unwrap().summary.is_solid());
        let v1 = wireframes_ops::volume(&s).unwrap();
        prop_assert!(
            (v1 - v0).abs() <= 1e-11 * v0.max(1.0),
            "volume drifted: {v0} -> {v1}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn triangulate_polygons_conserves_3d_area(
        seed in 0u64..10_000,
        n in 3usize..20,
        alpha in 0.0f64..std::f64::consts::TAU,
        beta in -1.2f64..1.2,
        ccw: bool,
        with_hole: bool,
    ) {
        let mut rng = Rng::new(seed);
        let (u, w, _) = ortho_frame(alpha, beta);
        let outer_2d = star_ring_2d(&mut rng, n, 4.0, 10.0);
        let mut want_area = area_2d(&outer_2d);
        let mut parts = vec![embed_ring(&outer_2d, u, w, ccw)];
        if with_hole {
            let hole_2d = star_ring_2d(&mut rng, 3 + (seed as usize % 5), 0.5, 1.5);
            want_area -= area_2d(&hole_2d);
            parts.push(embed_ring(&hole_2d, u, w, !ccw));
        }
        let k = parts.len();
        let p = Polylines::from_parts(parts, vec![true; k], Some(vec![0; k])).unwrap();
        let m = triangulate_polygons(&p).unwrap();
        let got_area = wireframes_ops::area(&m);
        prop_assert!(
            (got_area - want_area).abs() <= 1e-9 * want_area.max(1.0),
            "area {got_area} vs {want_area}"
        );
        prop_assert_eq!(m.n_vertices(), p.n_vertices());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn dtm_exact_interpolation_and_locally_delaunay(
        seed in 0u64..10_000,
        n in 4usize..70,
    ) {
        let pts = random_points(seed, n, [0.0; 3], [50.0, 50.0, 20.0]);
        let m = dtm(&pts, &DtmOptions::default()).unwrap();
        prop_assert_eq!(m.vertices(), &pts[..]);

        let v = m.vertices();
        let tris = m.triangles();
        let xy = |p: [f64; 3]| [p[0], p[1]];

        let mut used = vec![false; v.len()];
        let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (f, t) in tris.iter().enumerate() {
            let c = t.map(|i| xy(v[i as usize]));
            prop_assert!(orient2d(c[0], c[1], c[2]) > 0.0);
            for k in 0..3 {
                used[t[k] as usize] = true;
                let (a, b) = (t[k], t[(k + 1) % 3]);
                let key = if a < b { (a, b) } else { (b, a) };
                edge_faces.entry(key).or_default().push(f);
            }
        }
        prop_assert!(used.iter().all(|&u| u));

        for ((a, b), fs) in edge_faces {
            if fs.len() != 2 {
                continue;
            }
            let t0 = tris[fs[0]];
            let opp = tris[fs[1]]
                .into_iter()
                .find(|&x| x != a && x != b)
                .unwrap();
            let c = t0.map(|i| xy(v[i as usize]));
            prop_assert!(
                incircle(c[0], c[1], c[2], xy(v[opp as usize])) <= 0.0,
                "unconstrained edge ({a}, {b}) fails incircle <= 0"
            );
        }
    }
}
