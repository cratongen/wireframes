use proptest::prelude::*;
use wireframes_core::fixtures::{self, broken};
use wireframes_core::intersect::{closest_on_triangle_origin, tri_tri};
use wireframes_core::predicates::projection_axis;
use wireframes_core::topology::{shell_depths, shell_location};
use wireframes_core::units::normalize_crs;
use wireframes_core::validate::for_each_pair_within;
use wireframes_core::{
    Aabb, Bvh, Column, ColumnData, EdgeMap, HalfEdges, Mesh, MeshProblemKind, Polylines, Table,
};

fn rotate(p: [f64; 3], a: [f64; 3]) -> [f64; 3] {
    let (s, c) = (a.map(f64::sin), a.map(f64::cos));
    let x = [p[0], c[0] * p[1] - s[0] * p[2], s[0] * p[1] + c[0] * p[2]];
    let y = [c[1] * x[0] + s[1] * x[2], x[1], -s[1] * x[0] + c[1] * x[2]];
    [c[2] * y[0] - s[2] * y[1], s[2] * y[0] + c[2] * y[1], y[2]]
}

fn hypot3(p: [f64; 3]) -> f64 {
    let m = p[0].abs().max(p[1].abs()).max(p[2].abs());
    if m == 0.0 {
        return 0.0;
    }
    let s = p.map(|x| x / m);
    m * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt()
}

fn check_manifold_invariants(m: &Mesh, genus: isize) {
    let em = EdgeMap::new(m, None);
    let (v, e, f) = (
        m.n_vertices() as isize,
        em.edges.len() as isize,
        m.n_faces() as isize,
    );
    assert_eq!(3 * f, 2 * e, "handshaking lemma 3F = 2E failed");
    assert_eq!(
        v - e + f,
        2 - 2 * genus,
        "Euler characteristic V - E + F = 2 - 2g failed"
    );
    let he = HalfEdges::new(m).unwrap();
    assert_eq!(he.twin.len(), 3 * m.n_faces());
    for h in 0..he.twin.len() as u32 {
        let t = he.twin[h as usize];
        assert_ne!(t, u32::MAX);
        assert_ne!(t, h);
        assert_eq!(he.twin[t as usize], h);
        assert_eq!(HalfEdges::next(HalfEdges::prev(h)), h);
        assert_eq!(HalfEdges::prev(HalfEdges::next(h)), h);
        assert_eq!(he.origin(m, h), he.origin(m, HalfEdges::next(t)));
    }
}

fn check_column_canonical(col: &Column) {
    match &col.valid {
        None => assert_eq!(col.null_count(), 0),
        Some(mask) => {
            assert_eq!(mask.len(), col.len());
            assert!(
                mask.iter().any(|&ok| !ok),
                "all-true validity mask must normalize to None"
            );
            for (i, &ok) in mask.iter().enumerate() {
                if !ok {
                    match &col.data {
                        ColumnData::Float64(v) => assert!(v[i].is_nan()),
                        ColumnData::Int64(v) => assert_eq!(v[i], 0),
                        ColumnData::Bool(v) => assert!(!v[i]),
                        ColumnData::Utf8(v) => assert!(v[i].is_empty()),
                    }
                }
            }
        }
    }
}

fn non_degenerate_tri() -> impl Strategy<Value = [[f64; 3]; 3]> {
    proptest::array::uniform3(proptest::array::uniform3(-4i8..=4))
        .prop_map(|t| t.map(|p| p.map(|x| x as f64 * 0.5)))
        .prop_filter("non-degenerate", |t| projection_axis(*t).is_some())
}

fn random_boxes() -> impl Strategy<Value = Vec<Aabb>> {
    proptest::collection::vec(
        (
            proptest::array::uniform3(-20.0..20.0f64),
            proptest::array::uniform3(0.0..5.0f64),
        ),
        0..50,
    )
    .prop_map(|v| {
        v.into_iter()
            .map(|(min, ext)| Aabb {
                min,
                max: [min[0] + ext[0], min[1] + ext[1], min[2] + ext[2]],
            })
            .collect()
    })
}

#[test]
fn solids_report_is_solid_and_lose_it_with_one_face() {
    for m in [
        fixtures::cube(),
        fixtures::sphere(3),
        fixtures::torus(16, 9),
    ] {
        let r = m.validate(0.0).unwrap();
        assert!(r.summary.is_solid(), "{:?}", r.summary);
        let keep: Vec<bool> = (0..m.n_faces()).map(|f| f != 5).collect();
        let s = m
            .filter_faces(&keep)
            .unwrap()
            .validate(0.0)
            .unwrap()
            .summary;
        assert_eq!(s.boundary_edges, 3);
    }
    let s = broken::inward_cube().validate(0.0).unwrap().summary;
    assert_eq!(s.inward_shells, 1);
    assert!(s.is_closed && !s.is_solid());
}

#[test]
fn polylines_default_invariants() {
    let p = Polylines::default();
    assert_eq!(p.len(), 0);
    assert!(p.is_empty());
    assert_eq!(p.n_parts(), 0);
    assert_eq!(p.n_vertices(), 0);
    assert!(p.area().is_empty());
    assert!(p.length().is_empty());
    assert_eq!(Polylines::concat(&[&p, &p]).unwrap(), p);
    assert_eq!(Polylines::from_parts(vec![], vec![], None).unwrap(), p);
}

#[test]
fn polylines_area_with_touching_rings() {
    // Two disjoint exterior squares sharing ring[0] = (1, 0) and edge (1, 0)-(1, 1).
    let left = vec![
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let right = vec![
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let touching_exteriors =
        Polylines::from_parts(vec![left, right], vec![true, true], Some(vec![0, 0])).unwrap();
    assert_eq!(touching_exteriors.area(), vec![2.0]);

    // Hole touching outer square at ring[0] = (0, 0) and along bottom edge.
    let outer = vec![
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [4.0, 4.0, 0.0],
        [0.0, 4.0, 0.0],
    ];
    let hole = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
    let hole_touching =
        Polylines::from_parts(vec![outer, hole], vec![true, true], Some(vec![0, 0])).unwrap();
    assert_eq!(hole_touching.area(), vec![15.0]);

    // Diamond hole whose vertices all lie on the outer square's edges.
    let sq = vec![
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
    ];
    let diamond = vec![
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let inscribed =
        Polylines::from_parts(vec![sq, diamond], vec![true, true], Some(vec![0, 0])).unwrap();
    assert_eq!(inscribed.area(), vec![2.0]);
}

#[test]
fn inscribed_tetrahedron_cavity_nests_and_is_solid() {
    // Unit cube triangulated along diagonals (0,3), (5,6), (0,5), (3,6), (0,6), (3,5).
    let cube_verts = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let cube_tris = vec![
        [0, 2, 3],
        [0, 3, 1],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 5],
        [0, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 6],
        [0, 6, 2],
        [1, 3, 5],
        [3, 7, 5],
    ];
    let outer = Mesh::new(cube_verts, cube_tris).unwrap();

    // Inward-wound regular tetrahedron on {0, 3, 5, 6}: every vertex and every
    // edge lies on the outer cube's boundary, leaving only face interiors strictly inside.
    let tet_verts = vec![
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let tet_tris = vec![[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]];
    let inner = Mesh::new(tet_verts, tet_tris).unwrap();

    let combined = Mesh::concat(&[&outer, &inner]).unwrap();
    let outer_faces = combined.triangles()[..12].to_vec();
    let inner_faces = combined.triangles()[12..].to_vec();
    assert_eq!(
        shell_location(combined.vertices(), &inner_faces, &outer_faces),
        Some(-1)
    );
    assert_eq!(
        shell_depths(combined.vertices(), &[outer_faces, inner_faces]),
        vec![0, 1]
    );

    let report = combined.validate(0.0).unwrap();
    assert!(report.summary.is_solid(), "{:?}", report.problems);
    assert!(report.problems.is_empty(), "{:?}", report.problems);
    assert_eq!(report.summary.shells, 2);
    assert_eq!(report.summary.inward_shells, 0);
    assert_eq!(report.summary.touching_shell_edges, 6);
    assert_eq!(report.summary.touching_shell_vertices, 4);

    // Flipping the cavity outward must be detected as an inward-shell violation.
    let outward_inner = fixtures::flipped(&inner);
    let bad = Mesh::concat(&[&outer, &outward_inner]).unwrap();
    let bad_summary = bad.validate(0.0).unwrap().summary;
    assert_eq!(bad_summary.inward_shells, 1);
    assert!(!bad_summary.is_solid());
}

#[test]
fn for_each_pair_within_at_subnormal_and_extreme_tol() {
    let verts = [
        [0.0, 0.0, 0.0],
        [1e-160, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1e-201, 0.0, 0.0],
    ];
    let mut pairs = vec![];
    for_each_pair_within(&verts, 1e-200, |i, j| pairs.push((i, j)));
    assert_eq!(pairs, vec![(3, 0)]);

    let report = fixtures::cube().validate(1e-200).unwrap();
    assert!(report.summary.is_solid(), "{:?}", report.problems);
    assert_eq!(report.summary.duplicate_vertices, 0);
}

#[test]
fn units_normalize_crs_ignores_nested_authority() {
    let wkt_without_top = concat!(
        r#"PROJCS["Local Grid","#,
        r#"GEOGCS["WGS 84","#,
        r#"DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],"#,
        r#"PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],"#,
        r#"UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],"#,
        r#"AUTHORITY["EPSG","4326"]],"#,
        r#"UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#
    );
    assert_eq!(normalize_crs(wkt_without_top), wkt_without_top);

    let wkt_with_top = concat!(
        r#"PROJCS["SIRGAS 2000 / UTM zone 23S","#,
        r#"GEOGCS["SIRGAS 2000",DATUM["SIRGAS_2000",AUTHORITY["EPSG","6674"]],AUTHORITY["EPSG","4674"]],"#,
        r#"UNIT["metre",1,AUTHORITY["EPSG","9001"]],"#,
        r#"AUTHORITY["EPSG","31983"]]"#
    );
    assert_eq!(normalize_crs(wkt_with_top), "EPSG:31983");

    let wkt2_with_top = concat!(
        r#"PROJCRS["SIRGAS 2000 / UTM zone 23S","#,
        r#"BASEGEOGCRS["SIRGAS 2000",ID["EPSG",4674]],"#,
        r#"LENGTHUNIT["metre",1,ID["EPSG",9001]],"#,
        r#"ID["EPSG",31983]]"#
    );
    assert_eq!(normalize_crs(wkt2_with_top), "EPSG:31983");
}

#[test]
fn closest_on_triangle_origin_at_extreme_scales() {
    for s in [1e-200, 1e78, 1e150, 1e250] {
        let tri = [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]];
        let got = closest_on_triangle_origin(tri, false);
        assert!(got.iter().all(|x| x.is_finite()), "scale {s}: {got:?}");
        let want = s / 3.0;
        for c in got {
            assert!((c - want).abs() <= 1e-12 * s, "scale {s}: {got:?}");
        }

        let lifted = [[s, 0.0, s], [0.0, s, s], [0.0, 0.0, s]];
        let got = closest_on_triangle_origin(lifted, false);
        assert!(got.iter().all(|x| x.is_finite()), "scale {s}: {got:?}");
        assert!((got[0]).abs() <= 1e-12 * s);
        assert!((got[1]).abs() <= 1e-12 * s);
        assert!((got[2] - s).abs() <= 1e-12 * s);
    }
}

#[test]
fn aabb_center_at_extreme_coordinates() {
    let b = Aabb {
        min: [1e308; 3],
        max: [1.5e308; 3],
    };
    let c = b.center();
    assert!(c.iter().all(|x| x.is_finite()), "{c:?}");
    assert!(b.contains(c));
    assert_eq!(c, [1.25e308; 3]);
}

#[test]
fn closed_orientable_manifold_euler_and_half_edges() {
    for m in [
        fixtures::cube(),
        fixtures::tetrahedron(),
        fixtures::sphere(0),
        fixtures::sphere(1),
        fixtures::sphere(2),
    ] {
        check_manifold_invariants(&m, 0);
    }
    check_manifold_invariants(&fixtures::torus(10, 6), 1);
}

proptest! {
    #[test]
    fn mesh_new_rejects_bad_indices_and_coordinates(n in 1usize..20, bad in 0u32..3, value in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY)]) {
        let v = vec![[0.0; 3]; n];
        let t = vec![[0, 0, n as u32 + bad]];
        prop_assert!(Mesh::new(v.clone(), t).is_err());
        let mut w = v.clone();
        w[n - 1][bad as usize] = value;
        prop_assert!(Mesh::new(w, vec![]).is_err());
        prop_assert!(Mesh::new(v, vec![[0, 0, n as u32 - 1]]).is_ok());
    }

    /// A rotated, shifted pair of unit cubes crosses only while they overlap.
    #[test]
    fn crossings_follow_overlap(
        angles in proptest::array::uniform3(-3.0..3.0f64),
        offset in proptest::array::uniform3(-1e3..1e3f64),
        shift in 0.1..1.9f64,
    ) {
        let pair = Mesh::concat(&[&fixtures::cube(), &fixtures::translated(&fixtures::cube(), [shift, 0.3, 0.2])]).unwrap();
        let moved: Vec<[f64; 3]> = pair
            .vertices()
            .iter()
            .map(|&p| rotate(p, angles))
            .map(|p| [0, 1, 2].map(|k| p[k] + offset[k]))
            .collect();
        let pair = pair.with_vertices(moved).unwrap();
        let s = pair.validate(0.0).unwrap().summary;
        prop_assert_eq!(s.self_intersections > 0, shift < 1.0);
        let keep: Vec<bool> = (0..24).map(|f| f < 12).collect();
        let one = pair.filter_faces(&keep).unwrap().validate(0.0).unwrap();
        prop_assert!(one.problems.iter().all(|p| p.kind == MeshProblemKind::UnusedVertex));
    }

    #[test]
    fn polylines_touching_squares_and_holes_area(
        s1 in 0.5..50.0f64,
        s2 in 0.5..50.0f64,
        ox in -1e3..1e3f64,
        oy in -1e3..1e3f64,
        rot1 in 0usize..4,
        rot2 in 0usize..4,
    ) {
        let mut r1 = vec![
            [ox, oy, 0.0],
            [ox, oy + s1, 0.0],
            [ox - s1, oy + s1, 0.0],
            [ox - s1, oy, 0.0],
        ];
        let mut r2 = vec![
            [ox, oy, 0.0],
            [ox + s2, oy, 0.0],
            [ox + s2, oy + s2, 0.0],
            [ox, oy + s2, 0.0],
        ];
        r1.rotate_left(rot1);
        r2.rotate_left(rot2);
        let ext = Polylines::from_parts(vec![r1, r2], vec![true, true], Some(vec![0, 0])).unwrap();
        let want_ext = s1 * s1 + s2 * s2;
        prop_assert!((ext.area()[0] - want_ext).abs() <= 1e-9 * want_ext);

        let outer_s = s1 + s2;
        let inner_s = s1;
        let mut outer = vec![
            [ox, oy, 0.0],
            [ox + outer_s, oy, 0.0],
            [ox + outer_s, oy + outer_s, 0.0],
            [ox, oy + outer_s, 0.0],
        ];
        let mut hole = vec![
            [ox, oy, 0.0],
            [ox + inner_s, oy, 0.0],
            [ox + inner_s, oy + inner_s, 0.0],
            [ox, oy + inner_s, 0.0],
        ];
        outer.rotate_left(rot1);
        hole.rotate_left(rot2);
        let with_hole =
            Polylines::from_parts(vec![outer, hole], vec![true, true], Some(vec![0, 0])).unwrap();
        let want_hole = outer_s * outer_s - inner_s * inner_s;
        prop_assert!((with_hole.area()[0] - want_hole).abs() <= 1e-9 * (outer_s * outer_s));
    }

    #[test]
    fn for_each_pair_within_never_false_positives_at_tiny_tol(
        exp in -300i32..=-150,
        coords in proptest::collection::vec(proptest::array::uniform3(-10.0..10.0f64), 2..20),
    ) {
        let tol = 10f64.powi(exp);
        let mut seen = std::collections::HashSet::new();
        for_each_pair_within(&coords, tol, |i, j| {
            assert!(j < i);
            assert!(seen.insert((i, j)), "duplicate pair ({i}, {j})");
            let d = hypot3([
                coords[i as usize][0] - coords[j as usize][0],
                coords[i as usize][1] - coords[j as usize][1],
                coords[i as usize][2] - coords[j as usize][2],
            ]);
            assert!(d <= tol * (1.0 + 1e-12));
        });
        for i in 0..coords.len() {
            for j in 0..i {
                let d = hypot3([
                    coords[i][0] - coords[j][0],
                    coords[i][1] - coords[j][1],
                    coords[i][2] - coords[j][2],
                ]);
                if d < tol * (1.0 - 1e-12) {
                    prop_assert!(seen.contains(&(i as u32, j as u32)));
                }
            }
        }
    }

    #[test]
    fn normalize_crs_depth_filtering(top in 1000u32..99999, nested in 1000u32..99999) {
        let no_top = format!(
            r#"PROJCS["Custom",UNIT["metre",1,AUTHORITY["EPSG","{nested}"]]]"#
        );
        prop_assert_eq!(normalize_crs(&no_top), no_top);

        let with_top = format!(
            r#"PROJCS["Custom",UNIT["metre",1,AUTHORITY["EPSG","{nested}"]],AUTHORITY["EPSG","{top}"]]"#
        );
        prop_assert_eq!(normalize_crs(&with_top), format!("EPSG:{top}"));
    }

    #[test]
    fn closest_on_triangle_origin_scales_homogeneously(
        tri in non_degenerate_tri(),
        exp in -250i32..=250,
    ) {
        let s = 10f64.powi(exp);
        let tri_s = tri.map(|p| p.map(|x| x * s));
        let q_unit = closest_on_triangle_origin(tri, false);
        let q_s = closest_on_triangle_origin(tri_s, false);
        prop_assert!(q_s.iter().all(|x| x.is_finite()));
        let scale_ref = tri
            .as_flattened()
            .iter()
            .map(|x| x.abs())
            .fold(0.0f64, f64::max)
            * s;
        for k in 0..3 {
            prop_assert!((q_s[k] - q_unit[k] * s).abs() <= 1e-10 * scale_ref);
        }
        let dq = hypot3(q_s);
        for v in tri_s {
            prop_assert!(dq <= hypot3(v) * (1.0 + 1e-12) + 1e-12 * scale_ref);
        }
    }

    #[test]
    fn aabb_center_stays_finite_and_contained(
        a_mag in proptest::array::uniform3(1e100..1.7e308f64),
        b_mag in proptest::array::uniform3(1e100..1.7e308f64),
        a_neg in proptest::array::uniform3(any::<bool>()),
        b_neg in proptest::array::uniform3(any::<bool>()),
    ) {
        let a = [0, 1, 2].map(|k| if a_neg[k] { -a_mag[k] } else { a_mag[k] });
        let b = [0, 1, 2].map(|k| if b_neg[k] { -b_mag[k] } else { b_mag[k] });
        let bb = Aabb {
            min: [0, 1, 2].map(|k| a[k].min(b[k])),
            max: [0, 1, 2].map(|k| a[k].max(b[k])),
        };
        let c = bb.center();
        prop_assert!(c.iter().all(|x| x.is_finite()));
        prop_assert!(bb.contains(c));
    }

    #[test]
    fn torus_manifold_euler_and_half_edges(major in 3u32..16, minor in 3u32..16) {
        check_manifold_invariants(&fixtures::torus(major, minor), 1);
    }

    #[test]
    fn tri_tri_is_symmetric(a in non_degenerate_tri(), b in non_degenerate_tri()) {
        prop_assert_eq!(tri_tri(a, b), tri_tri(b, a));
    }

    #[test]
    fn table_concat_preserves_canonical_null_and_valid_masks(
        na in 0usize..15,
        nb in 0usize..15,
        va in proptest::collection::vec(any::<bool>(), 15),
        vb in proptest::collection::vec(any::<bool>(), 15),
    ) {
        let ta = Table::new(na)
            .with_column(
                "f",
                Column::f64((0..na).map(|i| i as f64 + 1.5).collect())
                    .with_valid(va[..na].to_vec())
                    .unwrap(),
            )
            .unwrap()
            .with_column("only_a", Column::i64((0..na as i64).collect()))
            .unwrap()
            .with_column("b", Column::bool(va[..na].to_vec()))
            .unwrap();
        let tb = Table::new(nb)
            .with_column(
                "f",
                Column::f64((0..nb).map(|i| -(i as f64)).collect())
                    .with_valid(vb[..nb].to_vec())
                    .unwrap(),
            )
            .unwrap()
            .with_column(
                "only_b",
                Column::utf8((0..nb).map(|i| format!("r{i}")).collect()),
            )
            .unwrap()
            .with_column(
                "b",
                Column::bool(vec![true; nb])
                    .with_valid(vb[..nb].to_vec())
                    .unwrap(),
            )
            .unwrap();

        let joined = Table::concat(&ta, &tb).unwrap();
        prop_assert_eq!(joined.rows(), na + nb);
        prop_assert_eq!(joined.names(), ["f", "only_a", "b", "only_b"]);
        for col in joined.columns() {
            prop_assert_eq!(col.len(), na + nb);
            check_column_canonical(col);
        }
    }

    #[test]
    fn bvh_has_zero_false_negatives_on_containment_and_overlap(
        bs in random_boxes(),
        q_min in proptest::array::uniform3(-25.0..25.0f64),
        q_ext in proptest::array::uniform3(0.0..10.0f64),
        pt in proptest::array::uniform3(-25.0..25.0f64),
    ) {
        let bvh = Bvh::new(&bs);
        let q = Aabb {
            min: q_min,
            max: [q_min[0] + q_ext[0], q_min[1] + q_ext[1], q_min[2] + q_ext[2]],
        };
        let mut hits = vec![];
        bvh.query(&q, |i| hits.push(i));
        for (i, b) in bs.iter().enumerate() {
            if b.intersects(&q) {
                prop_assert!(hits.contains(&(i as u32)));
            }
        }

        let mut pt_hits = vec![];
        bvh.query(&Aabb { min: pt, max: pt }, |i| pt_hits.push(i));
        for (i, b) in bs.iter().enumerate() {
            if b.contains(pt) {
                prop_assert!(pt_hits.contains(&(i as u32)));
            }
        }

        let mut pairs = std::collections::HashSet::new();
        bvh.self_pairs(|i, j| {
            assert!(i < j);
            assert!(pairs.insert((i, j)));
        });
        for i in 0..bs.len() {
            for j in i + 1..bs.len() {
                if bs[i].intersects(&bs[j]) {
                    prop_assert!(pairs.contains(&(i as u32, j as u32)));
                }
            }
        }
    }
}
