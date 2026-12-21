use num_bigint::BigInt;
use num_rational::BigRational;
use proptest::prelude::*;
use wireframes_core::fixtures;
use wireframes_core::predicates::{Sign, incircle, insphere, orient2d, orient3d, side_of_plane};
use wireframes_core::topology::{Radial, radial_pairs_at};
use wireframes_core::validate::earliest_within;
use wireframes_core::{Error, Mesh, validate};

type Q = BigRational;

fn q(x: f64) -> Q {
    Q::from_float(x).expect("finite f64")
}

fn q_sign(x: &Q) -> Sign {
    let zero = Q::from_integer(BigInt::from(0));
    if *x > zero {
        Sign::Positive
    } else if *x < zero {
        Sign::Negative
    } else {
        Sign::Zero
    }
}

fn q_sub3(a: &[Q; 3], b: &[Q; 3]) -> [Q; 3] {
    [&a[0] - &b[0], &a[1] - &b[1], &a[2] - &b[2]]
}

fn q_cross3(u: &[Q; 3], v: &[Q; 3]) -> [Q; 3] {
    [
        &u[1] * &v[2] - &u[2] * &v[1],
        &u[2] * &v[0] - &u[0] * &v[2],
        &u[0] * &v[1] - &u[1] * &v[0],
    ]
}

fn q_dot3(u: &[Q; 3], v: &[Q; 3]) -> Q {
    &u[0] * &v[0] + &u[1] * &v[1] + &u[2] * &v[2]
}

fn q_det3(a: &[Q; 3], b: &[Q; 3], c: &[Q; 3]) -> Q {
    q_dot3(a, &q_cross3(b, c))
}

fn q_orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Sign {
    let ax = q(a[0]) - q(c[0]);
    let ay = q(a[1]) - q(c[1]);
    let bx = q(b[0]) - q(c[0]);
    let by = q(b[1]) - q(c[1]);
    q_sign(&(ax * by - ay * bx))
}

fn q_orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> Sign {
    let dq = d.map(q);
    let ra = q_sub3(&a.map(q), &dq);
    let rb = q_sub3(&b.map(q), &dq);
    let rc = q_sub3(&c.map(q), &dq);
    q_sign(&q_det3(&ra, &rb, &rc))
}

fn q_incircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> Sign {
    let dq = d.map(q);
    let r = [a, b, c].map(|p| [q(p[0]) - &dq[0], q(p[1]) - &dq[1]]);
    let mut acc = Q::from_integer(BigInt::from(0));
    for i in 0..3 {
        let lift = &r[i][0] * &r[i][0] + &r[i][1] * &r[i][1];
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let cross = &r[j][0] * &r[k][1] - &r[j][1] * &r[k][0];
        acc += lift * cross;
    }
    q_sign(&acc)
}

fn q_insphere(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], e: [f64; 3]) -> Sign {
    let eq = e.map(q);
    let r = [a, b, c, d].map(|p| q_sub3(&p.map(q), &eq));
    let lift: [Q; 4] = std::array::from_fn(|i| q_dot3(&r[i], &r[i]));
    let abc = q_det3(&r[0], &r[1], &r[2]);
    let abd = q_det3(&r[0], &r[1], &r[3]);
    let acd = q_det3(&r[0], &r[2], &r[3]);
    let bcd = q_det3(&r[1], &r[2], &r[3]);
    let det = &lift[3] * &abc - &lift[2] * &abd + &lift[1] * &acd - &lift[0] * &bcd;
    q_sign(&det)
}

/// Exact power-of-two scaling that handles subnormal exponents down to `2^-1074`
/// without intermediate overflow in `powi`.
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

fn origin_strategy() -> impl Strategy<Value = [f64; 3]> {
    prop_oneof![
        proptest::array::uniform3(-1e3f64..1e3),
        (
            500_000.0f64..800_000.0,
            7_000_000.0f64..8_000_000.0,
            0.0f64..5_000.0
        )
            .prop_map(|(x, y, z)| [x, y, z]),
    ]
}

/// Outer box `[lo, lo + size]` with each face subdivided around an interior
/// contact point, plus an inscribed octahedron whose 6 vertices lie strictly
/// inside the 6 faces of the box.
fn inscribed_octahedron_box(
    lo: [f64; 3],
    size: [f64; 3],
    frac: [f64; 3],
    inward_cavity: bool,
    welded: bool,
) -> Mesh {
    let hi = [0, 1, 2].map(|k| lo[k] + size[k]);
    let mid = [0, 1, 2].map(|k| lo[k] + frac[k] * size[k]);
    let mut v: Vec<[f64; 3]> = (0..8)
        .map(|i| [0, 1, 2].map(|k| if i & (1 << k) == 0 { lo[k] } else { hi[k] }))
        .collect();
    // 6 face-interior contact vertices:
    // 8: -z, 9: +z, 10: -y, 11: +y, 12: -x, 13: +x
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
                let want = if inward_cavity {
                    Sign::Positive
                } else {
                    Sign::Negative
                };
                let s = side_of_plane(mid, contacts[xi], contacts[yi], contacts[zi]);
                let tri = if s == want {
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

/// Two boxes in local coordinates touching along a vertical edge or a corner,
/// optionally welded, then translated to `origin`.
fn touching_box_pair(
    origin: [f64; 3],
    s1: [f64; 3],
    s2: [f64; 3],
    edge_contact: bool,
    welded: bool,
) -> Mesh {
    let b1 = fixtures::box_mesh([0.0; 3], s1);
    let b2 = if edge_contact {
        fixtures::box_mesh([s1[0], s1[1], 0.0], [s1[0] + s2[0], s1[1] + s2[1], s1[2]])
    } else {
        fixtures::box_mesh(s1, [s1[0] + s2[0], s1[1] + s2[1], s1[2] + s2[2]])
    };
    let pair = Mesh::concat(&[&b1, &b2]).unwrap();
    let pair = if welded { weld_coincident(&pair) } else { pair };
    fixtures::translated(&pair, origin)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Commit `ebfd7b6`: `radial_pairs_at` panicked when a face around an edge
    /// had no corner off the edge line or endpoints shared coordinates.
    #[test]
    fn validate_never_panics_on_zero_wedge_or_zero_length_edges(
        use_tet: bool,
        mode in 0u8..3,
        extra in 1usize..=4,
        lo in proptest::array::uniform3(-100.0f64..100.0),
        size in proptest::array::uniform3(1.0f64..20.0),
        fracs in proptest::array::uniform4(0.1f64..0.9),
    ) {
        let hi = [0, 1, 2].map(|k| lo[k] + size[k]);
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
        let mut v = base.vertices().to_vec();
        let mut t = base.triangles().to_vec();
        // Edge (0, 1) runs strictly along the x axis for both box_mesh and tet.
        let (u, w) = (0u32, 1u32);
        let mut edge_faces: Vec<u32> = (0..t.len() as u32)
            .filter(|&f| t[f as usize].contains(&u) && t[f as usize].contains(&w))
            .collect();
        let (p_edge, q_edge) = match mode {
            0 => {
                // Extra faces sharing edge (0, 1) with 3rd corner strictly collinear along x.
                for k in 0..extra {
                    let idx = v.len() as u32;
                    v.push([lo[0] + fracs[k] * size[0], lo[1], lo[2]]);
                    let fi = t.len() as u32;
                    t.push([u, w, idx]);
                    edge_faces.push(fi);
                }
                (v[u as usize], v[w as usize])
            }
            1 => {
                // Extra faces sharing edge (0, 1) with 3rd corner coincident with an endpoint.
                for k in 0..extra {
                    let idx = v.len() as u32;
                    let pt = if k % 2 == 0 { v[u as usize] } else { v[w as usize] };
                    v.push(pt);
                    let fi = t.len() as u32;
                    t.push([u, w, idx]);
                    edge_faces.push(fi);
                }
                (v[u as usize], v[w as usize])
            }
            _ => {
                // Zero-length edge (u, u_dup) with distinct indices but identical coordinates.
                let u_dup = v.len() as u32;
                v.push(v[u as usize]);
                edge_faces.clear();
                for k in 0..extra {
                    let other = 1 + (k as u32 % (base.n_vertices() as u32 - 1));
                    let fi = t.len() as u32;
                    t.push([u, u_dup, other]);
                    edge_faces.push(fi);
                }
                (v[u as usize], v[u_dup as usize])
            }
        };

        let m = Mesh::new(v, t).unwrap();
        let report = validate(&m, 0.0).unwrap();
        prop_assert!(!report.summary.is_solid(), "{:?}", report.summary);
        prop_assert_eq!(radial_pairs_at(&m, &edge_faces, p_edge, q_edge), Radial::Unbalanced);
    }

    /// Commit `085e204`: `validate` flagged cavities touching along an edge or
    /// touching an outer wall edge as `SelfIntersection`.
    #[test]
    fn edge_touching_cavities_and_outer_wall_edge_contacts_are_solids(
        mode in 0u8..2,
        welded: bool,
        origin in origin_strategy(),
        dims in proptest::array::uniform5(2.0f64..12.0),
        t1 in 0.2f64..0.45,
        t2 in 0.55f64..0.8,
        t3 in 0.55f64..0.8,
        t4 in 0.2f64..0.45,
        w1 in 0.2f64..0.8,
        w2 in 0.2f64..0.8,
    ) {
        let (m, expected_shells) = if mode == 0 {
            let pad = dims[0];
            let (s1x, s1y, s2x, s2y, sz) = (dims[1], dims[2], dims[3], dims[4], dims[1]);
            let mx = pad + s1x;
            let my = pad + s1y;
            let z0 = pad;
            let z1 = pad + sz;
            let outer = fixtures::box_mesh([0.0; 3], [mx + s2x + pad, my + s2y + pad, z1 + pad]);
            let cav1 = fixtures::flipped(&fixtures::box_mesh([pad, pad, z0], [mx, my, z1]));
            let cav2 =
                fixtures::flipped(&fixtures::box_mesh([mx, my, z0], [mx + s2x, my + s2y, z1]));
            (
                Mesh::concat(&[&outer, &cav1, &cav2]).unwrap(),
                if welded { 2 } else { 3 },
            )
        } else {
            let [sx, sy, sz] = [dims[0], dims[1], dims[2]];
            let outer = fixtures::box_mesh([0.0; 3], [sx, sy, sz]);
            let p0 = [sx, sy, 0.0];
            let p1 = [sx, sy, sz];
            let p2 = [sx * t1, sy * t2, sz * w1];
            let p3 = [sx * t3, sy * t4, sz * w2];
            let tet = Mesh::new(
                vec![p0, p1, p2, p3],
                vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            )
            .unwrap();
            let is_inward = validate(&tet, 0.0).unwrap().summary.inward_shells > 0;
            let cav = if is_inward { tet } else { fixtures::flipped(&tet) };
            (
                Mesh::concat(&[&outer, &cav]).unwrap(),
                if welded { 1 } else { 2 },
            )
        };
        let m = if welded { weld_coincident(&m) } else { m };
        let m = fixtures::translated(&m, origin);
        let r = validate(&m, 0.0).unwrap();
        let s = &r.summary;
        prop_assert!(s.is_solid(), "{:?}", r.problems);
        prop_assert_eq!(s.self_intersections, 0);
        prop_assert_eq!(s.inward_shells, 0);
        prop_assert_eq!(s.shells, expected_shells);
        prop_assert!(s.touching_shell_edges >= 1, "{s:?}");
    }

    /// Commit `8bc2160`: a cavity whose every vertex touched the outer shell
    /// got nesting depth 0 and failed validation as `InwardShell`.
    #[test]
    fn all_vertices_touching_cavity_nests_correctly(
        lo in proptest::array::uniform3(-1e3f64..1e3),
        size in proptest::array::uniform3(1.0f64..50.0),
        frac in proptest::array::uniform3(0.2f64..0.8),
        welded: bool,
    ) {
        let valid = inscribed_octahedron_box(lo, size, frac, true, welded);
        let r = validate(&valid, 0.0).unwrap();
        prop_assert!(r.summary.is_solid(), "{:?}", r.problems);
        prop_assert_eq!(r.summary.inward_shells, 0);
        prop_assert_eq!(r.summary.shells, 2);

        let flipped_cav = inscribed_octahedron_box(lo, size, frac, false, welded);
        let r_bad = validate(&flipped_cav, 0.0).unwrap();
        prop_assert_eq!(r_bad.summary.inward_shells, 1, "{:?}", r_bad.summary);
        prop_assert!(!r_bad.summary.is_solid());
    }

    /// Commit `e1a7a10`: `orient2d`/`orient3d`/`incircle`/`insphere` lost
    /// exactness outside `[2^-120, 2^120]`.
    #[test]
    fn exact_predicates_match_bigrational_at_extreme_scales(
        k in prop_oneof![
            -1065i32..-960,
            -200i32..-125,
            125i32..200,
            440i32..495,
        ],
        pts in proptest::array::uniform5(proptest::array::uniform3(-32i32..=32)),
    ) {
        let p3: [[f64; 3]; 5] = pts.map(|v| v.map(|c| ldexp(f64::from(c), k)));
        let p2: [[f64; 2]; 4] = std::array::from_fn(|i| [p3[i][0], p3[i][1]]);

        prop_assert_eq!(
            Sign::of(orient2d(p2[0], p2[1], p2[2])),
            q_orient2d(p2[0], p2[1], p2[2]),
            "orient2d mismatch at k={}",
            k
        );
        prop_assert_eq!(
            Sign::of(orient3d(p3[0], p3[1], p3[2], p3[3])),
            q_orient3d(p3[0], p3[1], p3[2], p3[3]),
            "orient3d mismatch at k={}",
            k
        );
        prop_assert_eq!(
            Sign::of(incircle(p2[0], p2[1], p2[2], p2[3])),
            q_incircle(p2[0], p2[1], p2[2], p2[3]),
            "incircle mismatch at k={}",
            k
        );
        prop_assert_eq!(
            Sign::of(insphere(p3[0], p3[1], p3[2], p3[3], p3[4])),
            q_insphere(p3[0], p3[1], p3[2], p3[3], p3[4]),
            "insphere mismatch at k={}",
            k
        );
    }

    /// Commit `e1a7a10`: `validate` f64 signed volume underflowed or overflowed
    /// at extreme coordinate scales.
    #[test]
    fn validate_shell_volume_sign_exact_at_extreme_scales(
        k in prop_oneof![-1055i32..-980, 450i32..495],
        use_tet: bool,
        lo_i in proptest::array::uniform3(-4i32..=4),
        sz_i in proptest::array::uniform3(1i32..=8),
    ) {
        let lo = lo_i.map(|c| ldexp(f64::from(c), k));
        let hi = [0, 1, 2].map(|a| ldexp(f64::from(lo_i[a] + sz_i[a]), k));
        let outward = if use_tet {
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
        let r_out = validate(&outward, 0.0).unwrap();
        prop_assert!(r_out.summary.is_solid(), "k={k}: {:?}", r_out.problems);
        prop_assert_eq!(r_out.summary.inward_shells, 0);

        let r_in = validate(&fixtures::flipped(&outward), 0.0).unwrap();
        prop_assert_eq!(r_in.summary.inward_shells, 1, "k={}: {:?}", k, r_in.summary);
        prop_assert!(!r_in.summary.is_solid());
    }

    /// Commit `956b3b7`: `Error::InvalidMesh` omitted defect counts and
    /// remediation hints.
    #[test]
    fn invalid_mesh_error_names_every_nonzero_defect_and_remediation(
        mask in 1u8..32,
        drop_idx in 0usize..12,
        flip_idx in 0usize..12,
        dup_idx in 0usize..12,
        context in prop_oneof![
            Just("solid".to_string()),
            Just("volume".to_string()),
            Just("boolean input".to_string()),
            Just("surface op".to_string()),
        ],
    ) {
        let base = fixtures::cube();
        let mut verts = base.vertices().to_vec();
        let mut tris = base.triangles().to_vec();

        if mask & 1 != 0 {
            tris.remove(drop_idx);
        }
        if mask & 2 != 0 {
            let f = flip_idx % tris.len();
            tris[f] = [tris[f][0], tris[f][2], tris[f][1]];
        }
        if mask & 4 != 0 {
            let f = dup_idx % tris.len();
            tris.push(tris[f]);
        }
        if mask & 8 != 0 {
            let mid = verts.len() as u32;
            verts.push([0.5, 0.0, 0.0]);
            tris.push([0, mid, 1]);
        }
        let mut m = Mesh::new(verts, tris).unwrap();
        if mask & 16 != 0 {
            let inward = fixtures::flipped(&fixtures::box_mesh([5.0; 3], [6.0; 3]));
            m = Mesh::concat(&[&m, &inward]).unwrap();
        }

        let report = validate(&m, 0.0).unwrap();
        let s = &report.summary;
        prop_assert!(!s.is_solid());

        let defects = s.defects();
        let all_defects = [
            ("degenerate_faces", s.degenerate_faces),
            ("duplicate_faces", s.duplicate_faces),
            ("duplicate_vertices", s.duplicate_vertices),
            ("boundary_edges", s.boundary_edges),
            ("non_manifold_edges", s.non_manifold_edges),
            ("non_manifold_vertices", s.non_manifold_vertices),
            ("inconsistent_edges", s.inconsistent_edges),
            ("inward_shells", s.inward_shells),
            ("self_intersections", s.self_intersections),
            ("coplanar_overlaps", s.coplanar_overlaps),
        ];
        for (name, count) in all_defects {
            if count > 0 {
                let needle = format!("{name}={count}");
                prop_assert!(defects.contains(&needle), "{needle:?} not in {defects:?}");
            } else {
                prop_assert!(!defects.contains(name), "zero defect {name:?} in {defects:?}");
            }
        }

        let err = Error::InvalidMesh {
            context: context.clone(),
            report: Box::new(report),
        };
        let msg = err.to_string();
        prop_assert!(msg.contains(&context), "{msg}");
        prop_assert!(msg.contains(&defects), "{msg}");
        prop_assert!(msg.contains("mesh.validate()"), "{msg}");
        prop_assert!(msg.contains("repair=True"), "{msg}");
    }

    /// Commit `f315bf0`: `Mesh::is_closed` treated welded touching edges as open.
    #[test]
    fn mesh_is_closed_accepts_welded_and_unwelded_touching_shells(
        origin in proptest::array::uniform3(-1e3f64..1e3),
        s1 in proptest::array::uniform3(0.5f64..20.0),
        s2 in proptest::array::uniform3(0.5f64..20.0),
        edge_contact: bool,
        welded: bool,
        drop_face in 0usize..24,
    ) {
        let m = touching_box_pair(origin, s1, s2, edge_contact, welded);
        prop_assert!(m.is_closed());
        prop_assert!(m.validate(0.0).unwrap().summary.is_solid());

        let keep: Vec<bool> = (0..m.n_faces()).map(|f| f != drop_face).collect();
        let opened = m.filter_faces(&keep).unwrap();
        prop_assert!(!opened.is_closed());
    }
}
