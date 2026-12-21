use std::f64::consts::TAU;
use std::panic::{AssertUnwindSafe, catch_unwind};

use proptest::prelude::*;
use wireframes_build::{
    DecimateOptions, DtmOptions, LoftOptions, contours, decimate, dtm, loft, remesh,
};
use wireframes_core::fixtures::box_mesh;
use wireframes_core::{Error, Mesh, Polylines};
use wireframes_query::SurfaceIndex;

fn regular_ring(n: usize, r: f64, map: impl Fn(f64, f64) -> [f64; 3]) -> Vec<[f64; 3]> {
    (0..n)
        .map(|k| {
            let t = TAU * k as f64 / n as f64;
            map(r * t.cos(), r * t.sin())
        })
        .collect()
}

fn regular_polygon_area(n: usize, r: f64) -> f64 {
    0.5 * n as f64 * r * r * (TAU / n as f64).sin()
}

fn signed_area_xy(ring: &[[f64; 3]]) -> f64 {
    (0..ring.len())
        .map(|i| {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        / 2.0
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Commit `104742c`: Lofting shrinking or expanding non-convex rings (L-shaped / C-shaped)
    /// stays a valid solid whose volume matches the exact frustum formula.
    #[test]
    fn loft_shrinking_non_convex_rings_stays_solid_with_frustum_volume(
        is_c in any::<bool>(),
        w in 3.0f64..6.0,
        h in 4.0f64..7.0,
        t1 in 0.5f64..1.2,
        t2 in 0.5f64..1.2,
        s in 0.25f64..2.5,
        dx in -3.0f64..3.0,
        dy in -3.0f64..3.0,
        dz in 1.0f64..6.0,
    ) {
        let (base_2d, a1) = if is_c {
            let pts = vec![
                [0.0, 0.0],
                [w, 0.0],
                [w, t1],
                [t1, t1],
                [t1, h - t1],
                [w, h - t1],
                [w, h],
                [0.0, h],
            ];
            let area = w * h - (w - t1) * (h - 2.0 * t1);
            (pts, area)
        } else {
            let pts = vec![
                [0.0, 0.0],
                [w, 0.0],
                [w, t2],
                [t1, t2],
                [t1, h],
                [0.0, h],
            ];
            let area = w * t2 + t1 * (h - t2);
            (pts, area)
        };

        let bottom: Vec<[f64; 3]> = base_2d.iter().map(|p| [p[0], p[1], 0.0]).collect();
        let top: Vec<[f64; 3]> = base_2d
            .iter()
            .map(|p| [s * p[0] + dx, s * p[1] + dy, dz])
            .collect();
        let sections = Polylines::from_parts(vec![bottom, top], vec![true, true], None).unwrap();
        let mesh = loft(&sections, &LoftOptions::default()).unwrap();
        let summary = mesh.validate(0.0).unwrap().summary;
        prop_assert!(summary.is_solid(), "{summary:?}");

        let a2 = a1 * s * s;
        let want = dz / 3.0 * (a1 + (a1 * a2).sqrt() + a2);
        let got = wireframes_ops::volume(&mesh).unwrap();
        prop_assert!(
            (got - want).abs() <= 1e-6,
            "volume mismatch: got {got}, want {want}, diff {}",
            (got - want).abs()
        );
    }

    /// Commit `080099d`: Lofting 2–3 closed rings is bitwise invariant to cyclic vertex
    /// rotation and reversal of any ring.
    #[test]
    fn loft_is_bitwise_invariant_to_ring_rotation_and_reversal(
        three_sections in any::<bool>(),
        ns in [4usize..12, 4usize..12, 4usize..12],
        rxs in [1.0f64..10.0, 1.0f64..10.0, 1.0f64..10.0],
        rys in [1.0f64..10.0, 1.0f64..10.0, 1.0f64..10.0],
        phases in [0.0f64..TAU, 0.0f64..TAU, 0.0f64..TAU],
        cxs in [-2.0f64..2.0, -2.0f64..2.0, -2.0f64..2.0],
        cys in [-2.0f64..2.0, -2.0f64..2.0, -2.0f64..2.0],
        dzs in [2.0f64..10.0, 2.0f64..10.0],
        rots in [0usize..20, 0usize..20, 0usize..20],
        revs in [any::<bool>(), any::<bool>(), any::<bool>()],
    ) {
        let count = if three_sections { 3 } else { 2 };
        let zs = [0.0, dzs[0], dzs[0] + dzs[1]];
        let mut orig_rings = Vec::with_capacity(count);
        let mut perm_rings = Vec::with_capacity(count);

        for s in 0..count {
            let n = ns[s];
            let ring: Vec<[f64; 3]> = (0..n)
                .map(|k| {
                    let t = TAU * k as f64 / n as f64 + phases[s];
                    [cxs[s] + rxs[s] * t.cos(), cys[s] + rys[s] * t.sin(), zs[s]]
                })
                .collect();
            let mut permuted = ring.clone();
            permuted.rotate_left(rots[s] % n);
            if revs[s] {
                permuted.reverse();
            }
            orig_rings.push(ring);
            perm_rings.push(permuted);
        }

        let orig = Polylines::from_parts(orig_rings, vec![true; count], None).unwrap();
        let perm = Polylines::from_parts(perm_rings, vec![true; count], None).unwrap();
        let want = loft(&orig, &LoftOptions::default()).unwrap();
        let got = loft(&perm, &LoftOptions::default()).unwrap();
        prop_assert_eq!(got.vertices(), want.vertices());
        prop_assert_eq!(got.triangles(), want.triangles());
    }

    /// Commit `9f9a799`: Long oblique bands (`L/R in 5..30`) and 3-section mitred bent drives
    /// stay valid solids with positive analytic volume.
    #[test]
    fn loft_long_oblique_and_mitred_bent_sections_stay_solid(
        n in 5usize..16,
        r in 1.0f64..4.0,
        ratio in 5.0f64..30.0,
        slope in 0.05f64..0.5,
        bend in 0.05f64..0.7,
    ) {
        let len = ratio * r;
        let cross_area = regular_polygon_area(n, r);

        // (a) Long oblique band
        let a = regular_ring(n, r, |y, z| [0.0, y, z]);
        let b = regular_ring(n, r, |y, z| [len + slope * y, y, z]);
        let oblique_pl = Polylines::from_parts(vec![a.clone(), b], vec![true, true], None).unwrap();
        let oblique = loft(&oblique_pl, &LoftOptions::default()).unwrap();
        let summary = oblique.validate(0.0).unwrap().summary;
        prop_assert!(summary.is_solid(), "oblique not solid: {summary:?}");
        let want_oblique = cross_area * len;
        let got_oblique = wireframes_ops::volume(&oblique).unwrap();
        prop_assert!(
            got_oblique > 0.0 && (got_oblique - want_oblique).abs() <= 1e-6 * want_oblique,
            "oblique volume {got_oblique} vs {want_oblique}"
        );

        // (b) 3-section mitred bent drive
        let (c, s, h) = (bend.cos(), bend.sin(), (bend / 2.0).tan());
        let mid = regular_ring(n, r, |y, z| [len - h * y, y, z]);
        let end = regular_ring(n, r, |y, z| [len + c * len - s * y, s * len + c * y, z]);
        let bent_pl = Polylines::from_parts(vec![a, mid, end], vec![true; 3], None).unwrap();
        let bent = loft(&bent_pl, &LoftOptions::default()).unwrap();
        let bent_summary = bent.validate(0.0).unwrap().summary;
        prop_assert!(bent_summary.is_solid(), "bent drive not solid: {bent_summary:?}");
        let want_bent = cross_area * 2.0 * len;
        let got_bent = wireframes_ops::volume(&bent).unwrap();
        prop_assert!(
            got_bent > 0.0 && (got_bent - want_bent).abs() <= 1e-6 * want_bent,
            "bent volume {got_bent} vs {want_bent}"
        );
    }

    /// Commit `663908c`: Contours taken exactly at a flat pit floor or flat plateau level `z0`
    /// trace a closed toe/crest ring at `z == z0` enclosing the flat footprint area.
    #[test]
    fn contours_at_flat_floor_or_plateau_level_trace_closed_toe(
        half in 2i32..6,
        r_pick in 0i32..4,
        step in 0.5f64..3.0,
        z0 in -50.0f64..50.0,
        slope in 0.2f64..5.0,
        is_plateau in any::<bool>(),
    ) {
        let r_flat = 1 + (r_pick % (half - 1));
        let side = (2 * half + 1) as u32;
        let mut verts = Vec::with_capacity((side * side) as usize);
        for j in -half..=half {
            for i in -half..=half {
                let x = f64::from(i) * step;
                let y = f64::from(j) * step;
                let dist = f64::from((i.abs().max(j.abs()) - r_flat).max(0)) * step;
                let z = if is_plateau {
                    z0 - slope * dist
                } else {
                    z0 + slope * dist
                };
                verts.push([x, y, z]);
            }
        }
        let id = |i: u32, j: u32| j * side + i;
        let mut tris = Vec::with_capacity(((side - 1) * (side - 1) * 2) as usize);
        for j in 0..side - 1 {
            for i in 0..side - 1 {
                tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let mesh = Mesh::new(verts, tris).unwrap();
        let pl = contours(&mesh, &[z0]).unwrap();
        prop_assert!(!pl.is_empty());
        prop_assert!(pl.closed()[0]);
        let ring = pl.part(0);
        for q in ring {
            prop_assert_eq!(q[2], z0);
        }
        let area = signed_area_xy(ring).abs();
        let want_area = (2.0 * f64::from(r_flat) * step).powi(2);
        prop_assert!(
            area > 0.0 && (area - want_area).abs() <= 1e-9 * want_area,
            "contour area {area} vs flat footprint {want_area}"
        );
    }

    /// Commit `83b7a6f`: At `min_spacing == 0.0`, `dtm` refuses duplicate `(x, y)` with
    /// different `z` (naming both heights) while merging identical `z`; at `min_spacing > 0.0`,
    /// differing `z` merges and keeps the earlier height.
    #[test]
    fn dtm_refuses_duplicate_xy_with_different_z_at_zero_spacing(
        extra_xy in prop::collection::hash_set((1i32..10, 1i32..10), 1..12),
        zs in prop::collection::vec(-100.0f64..100.0, 16),
        dup_pick in any::<usize>(),
        dz in prop_oneof![-20.0f64..-0.01, 0.01f64..20.0],
        spacing in 1e-9f64..0.5,
    ) {
        let mut base = vec![
            [0.0, 0.0, zs[0]],
            [10.0, 0.0, zs[1]],
            [0.0, 10.0, zs[2]],
        ];
        for (k, (ix, iy)) in extra_xy.into_iter().enumerate() {
            base.push([f64::from(ix), f64::from(iy), zs[3 + k]]);
        }
        let dup_idx = dup_pick % base.len();
        let orig = base[dup_idx];
        let z1 = orig[2];
        let z2 = z1 + dz;
        prop_assume!(z2 != z1);

        // Identical z succeeds at min_spacing == 0.0
        let mut same = base.clone();
        same.push(orig);
        let merged_same = dtm(&same, &DtmOptions::default()).unwrap();
        prop_assert_eq!(merged_same.vertices(), &base[..]);

        // Differing z errors at min_spacing == 0.0 and names both heights
        let mut diff = base.clone();
        diff.push([orig[0], orig[1], z2]);
        match dtm(&diff, &DtmOptions::default()).unwrap_err() {
            Error::InvalidInput(msg) => {
                prop_assert!(
                    msg.contains(&format!("{z1}")) && msg.contains(&format!("{z2}")),
                    "error did not name both heights ({z1}, {z2}): {msg}"
                );
            }
            other => prop_assert!(false, "expected Error::InvalidInput, got {other:?}"),
        }

        // Differing z succeeds at min_spacing > 0.0 and keeps the earlier height
        let merged_spaced = dtm(
            &diff,
            &DtmOptions {
                min_spacing: spacing,
                ..Default::default()
            },
        )
        .unwrap();
        prop_assert_eq!(merged_spaced.vertices(), &base[..]);
    }

    /// Commit `4711f87`: `dtm` never panics for tiny `min_spacing` (`1e-13..1e-9` and `1e-300`)
    /// at UTM coordinates, crossing breaklines take `z` from the first breakline, and an input
    /// point lying on a breakline retains its own `z`.
    #[test]
    fn dtm_tiny_min_spacing_at_utm_and_breakline_precedence(
        easting in 500_000.0f64..800_000.0,
        northing in 5_000_000.0f64..8_000_000.0,
        tiny in 1e-13f64..1e-9,
        y0 in 2.0f64..8.0,
        x_cross in 2.0f64..8.0,
        x_spot in 2.0f64..8.0,
        za in -50.0f64..50.0,
        zb in -50.0f64..50.0,
        zc in -50.0f64..50.0,
        zd in -50.0f64..50.0,
        z_spot in -50.0f64..50.0,
        explicit_mid in any::<bool>(),
    ) {
        // (a) UTM cloud with tiny min_spacing in [1e-13, 1e-9] and 1e-300 (distinct points)
        let utm_base = [
            [easting, northing, 10.0],
            [easting + 10.0, northing, 11.0],
            [easting, northing + 10.0, 12.0],
            [easting + 5.0, northing + 5.0, 13.0],
        ];
        let mut utm_dup = utm_base.to_vec();
        utm_dup.push([easting, northing, 99.0]);
        let r_tiny = catch_unwind(|| {
            dtm(
                &utm_dup,
                &DtmOptions {
                    min_spacing: tiny,
                    ..Default::default()
                },
            )
        });
        prop_assert!(r_tiny.is_ok(), "dtm panicked at UTM with min_spacing={tiny}");
        let m_tiny = r_tiny.unwrap().unwrap();
        prop_assert_eq!(m_tiny.vertices(), &utm_base[..]);

        let r_underflow = catch_unwind(|| {
            dtm(
                &utm_base,
                &DtmOptions {
                    min_spacing: 1e-300,
                    ..Default::default()
                },
            )
        });
        prop_assert!(r_underflow.is_ok(), "dtm panicked at UTM with min_spacing=1e-300");
        let m_underflow = r_underflow.unwrap().unwrap();
        prop_assert_eq!(m_underflow.vertices(), &utm_base[..]);

        // (b) Crossing breaklines take z from the first breakline
        let box_pts = [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
        ];
        let line1 = vec![[1.0, y0, za], [9.0, y0, zb]];
        let line2 = if explicit_mid {
            vec![[x_cross, 1.0, zc], [x_cross, y0, zc], [x_cross, 9.0, zd]]
        } else {
            vec![[x_cross, 1.0, zc], [x_cross, 9.0, zd]]
        };
        let crossing_lines =
            Polylines::from_parts(vec![line1.clone(), line2], vec![false, false], None).unwrap();
        let m_cross = dtm(
            &box_pts,
            &DtmOptions {
                breaklines: Some(&crossing_lines),
                ..Default::default()
            },
        )
        .unwrap();
        let expected_z = za + (zb - za) * ((x_cross - 1.0) / 8.0);
        let crossing = m_cross
            .vertices()
            .iter()
            .find(|p| (p[0] - x_cross).abs() < 1e-9 && (p[1] - y0).abs() < 1e-9);
        prop_assert!(
            crossing.is_some(),
            "missing crossing vertex at ({x_cross}, {y0})"
        );
        let got_z = crossing.unwrap()[2];
        prop_assert!(
            (got_z - expected_z).abs() <= 1e-9 * (1.0 + expected_z.abs()),
            "crossing z {got_z} vs first breakline z {expected_z}"
        );

        // (c) Input point lying on a breakline retains its own z
        let spot_pts = [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
            [x_spot, y0, z_spot],
        ];
        let single_line = Polylines::from_parts(vec![line1], vec![false], None).unwrap();
        let m_spot = dtm(
            &spot_pts,
            &DtmOptions {
                breaklines: Some(&single_line),
                ..Default::default()
            },
        )
        .unwrap();
        prop_assert_eq!(&m_spot.vertices()[..spot_pts.len()], &spot_pts[..]);
    }

    /// Commit `4711f87`: Both `decimate` and `remesh` return `Err(Error::InvalidInput(_))`
    /// without panicking when given a mesh containing a repeated-vertex face (`[a,b,b]` or `[a,a,a]`).
    #[test]
    fn decimate_and_remesh_refuse_repeated_vertex_faces(
        sx in 0.5f64..4.0,
        sy in 0.5f64..4.0,
        sz in 0.5f64..4.0,
        a in 0u32..8,
        b_step in 1u32..8,
        pattern in 0usize..4,
        insert_pick in any::<usize>(),
        edge_length in 0.3f64..1.0,
    ) {
        let base = box_mesh([0.0; 3], [sx, sy, sz]);
        let b = (a + b_step) % 8;
        let bad_face = match pattern {
            0 => [a, b, b],
            1 => [b, a, b],
            2 => [b, b, a],
            _ => [a, a, a],
        };
        let mut tris = base.triangles().to_vec();
        let pos = insert_pick % (tris.len() + 1);
        tris.insert(pos, bad_face);
        let mesh = Mesh::new(base.vertices().to_vec(), tris).unwrap();

        let r_dec = catch_unwind(AssertUnwindSafe(|| {
            decimate(
                &mesh,
                &DecimateOptions {
                    target_faces: Some(1),
                    ..Default::default()
                },
            )
        }));
        prop_assert!(r_dec.is_ok(), "decimate panicked on repeated-vertex face {bad_face:?}");
        prop_assert!(matches!(r_dec.unwrap(), Err(Error::InvalidInput(_))));

        let r_rem = catch_unwind(AssertUnwindSafe(|| remesh(&mesh, edge_length, 2)));
        prop_assert!(r_rem.is_ok(), "remesh panicked on repeated-vertex face {bad_face:?}");
        prop_assert!(matches!(r_rem.unwrap(), Err(Error::InvalidInput(_))));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Commit `4711f87`: Remeshing thin slabs stays closed with zero non-manifold edges and
    /// keeps all remeshed vertices near the original slab surface.
    #[test]
    fn remesh_thin_slabs_stays_closed_manifold_and_near(
        sx in 1.0f64..4.0,
        sy in 1.0f64..4.0,
        sz in 0.15f64..0.5,
        edge_length in 0.35f64..1.0,
    ) {
        let m = box_mesh([0.0; 3], [sx, sy, sz]);
        let r = remesh(&m, edge_length, 3).unwrap();
        let s = r.validate(0.0).unwrap().summary;
        prop_assert!(r.is_closed(), "{s:?}");
        prop_assert_eq!(s.non_manifold_edges, 0);
        let h = sampled_hausdorff(&m, &r);
        prop_assert!(h < edge_length, "hausdorff {h} >= edge_length {edge_length}");
    }
}
