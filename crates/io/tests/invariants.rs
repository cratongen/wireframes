use proptest::prelude::*;
use wireframes_core::{Column, Mesh, Table};
use wireframes_io::{
    Data, DxfEntity, Format, WriteOptions, canonicalize, datamine_csv, dxf, medit, msh, obj, off,
    ply, stl, vtk, vtu,
};

const DXF_UNITS: [&str; 8] = ["in", "ft", "mm", "cm", "m", "km", "yd", "us_ft"];

fn mesh_data(m: Mesh) -> Data {
    Data {
        mesh: Some(m),
        ..Data::default()
    }
}

fn coord() -> impl Strategy<Value = f64> {
    prop_oneof![
        -1e5..1e5f64,
        (-1000i32..1000).prop_map(f64::from),
        Just(0.0),
    ]
}

fn distinct_tri(n: u32) -> impl Strategy<Value = [u32; 3]> {
    (0..n, 1..n, 1..(n - 1)).prop_map(move |(a, db, dc)| {
        let b = (a + db) % n;
        let mut c = (a + dc) % n;
        if c == b {
            c = (a + n - 1) % n;
        }
        [a, b, c]
    })
}

fn random_mesh() -> impl Strategy<Value = Mesh> {
    (3usize..10).prop_flat_map(|n| {
        (
            prop::collection::vec([coord(), coord(), coord()], n),
            prop::collection::vec(distinct_tri(n as u32), 1..8),
            prop::collection::vec(-100.0..100.0f64, n),
        )
            .prop_flat_map(|(verts, tris, grade)| {
                let nf = tris.len();
                (
                    Just(verts),
                    Just(tris),
                    Just(grade),
                    prop::collection::vec(-100.0..100.0f64, nf),
                )
            })
            .prop_map(|(verts, tris, grade, density)| {
                let vt = Table::new(verts.len())
                    .with_column("grade", Column::f64(grade))
                    .unwrap();
                let ft = Table::new(tris.len())
                    .with_column("density", Column::f64(density))
                    .unwrap();
                Mesh::new(verts, tris)
                    .unwrap()
                    .with_attributes(vt, ft)
                    .unwrap()
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn obj_off_ply_stl_canonical_round_trip(m in random_mesh()) {
        let c_obj = canonicalize(&m, Format::Obj);
        prop_assert_eq!(&canonicalize(&c_obj, Format::Obj), &c_obj);
        let b = obj::write(&mesh_data(c_obj.clone()), &WriteOptions::default()).unwrap();
        prop_assert_eq!(obj::read(&b).unwrap().mesh, Some(c_obj));

        let c_off = canonicalize(&m, Format::Off);
        prop_assert_eq!(&canonicalize(&c_off, Format::Off), &c_off);
        let b = off::write(&mesh_data(c_off.clone()), &WriteOptions::default()).unwrap();
        prop_assert_eq!(off::read(&b).unwrap().mesh, Some(c_off));

        let c_ply = canonicalize(&m, Format::Ply);
        prop_assert_eq!(&canonicalize(&c_ply, Format::Ply), &c_ply);
        for ascii in [true, false] {
            let opts = WriteOptions { ascii, ..WriteOptions::default() };
            let b = ply::write(&mesh_data(c_ply.clone()), &opts).unwrap();
            prop_assert_eq!(ply::read(&b).unwrap().mesh, Some(c_ply.clone()));
        }

        let c_stl = canonicalize(&m, Format::Stl);
        prop_assert_eq!(&canonicalize(&c_stl, Format::Stl), &c_stl);
        for ascii in [true, false] {
            let opts = WriteOptions { ascii, ..WriteOptions::default() };
            let b = stl::write(&mesh_data(c_stl.clone()), &opts).unwrap();
            prop_assert_eq!(stl::read(&b).unwrap().mesh, Some(c_stl.clone()));
        }
    }

    #[test]
    fn dxf_canonical_and_insunits_round_trip(m in random_mesh(), unit_idx in 0usize..8) {
        let unit = DXF_UNITS[unit_idx];
        let c = canonicalize(&m, Format::Dxf);
        prop_assert_eq!(&canonicalize(&c, Format::Dxf), &c);
        let expected = c.clone().with_length_unit(Some(unit.into()));
        let data = Data {
            mesh: Some(expected.clone()),
            length_unit: Some(unit.into()),
            ..Data::default()
        };
        for entity in [DxfEntity::Face3d, DxfEntity::Polyface] {
            let opts = WriteOptions {
                dxf_entity: entity,
                ..WriteOptions::default()
            };
            let b = dxf::write(&data, &opts).unwrap();
            let back = dxf::read(&b).unwrap();
            prop_assert_eq!(back.length_unit.as_deref(), Some(unit));
            prop_assert_eq!(back.mesh, Some(expected.clone()));
        }
    }

    #[test]
    fn vtk_vtu_vtp_canonical_round_trip(m in random_mesh()) {
        let c_vtk = canonicalize(&m, Format::Vtk);
        prop_assert_eq!(&canonicalize(&c_vtk, Format::Vtk), &c_vtk);
        for ascii in [true, false] {
            let opts = WriteOptions { ascii, ..WriteOptions::default() };
            let b = vtk::write(&mesh_data(c_vtk.clone()), &opts).unwrap();
            prop_assert_eq!(vtk::read(&b).unwrap().mesh, Some(c_vtk.clone()));
        }

        let c_vtu = canonicalize(&m, Format::Vtu);
        prop_assert_eq!(&canonicalize(&c_vtu, Format::Vtu), &c_vtu);
        for zlib in [false, true] {
            let opts = WriteOptions { zlib, ..WriteOptions::default() };
            let b = vtu::write(&mesh_data(c_vtu.clone()), &opts).unwrap();
            prop_assert_eq!(vtu::read(&b).unwrap().mesh, Some(c_vtu.clone()));
        }

        let c_vtp = canonicalize(&m, Format::Vtp);
        prop_assert_eq!(&canonicalize(&c_vtp, Format::Vtp), &c_vtp);
        for zlib in [false, true] {
            let opts = WriteOptions { zlib, ..WriteOptions::default() };
            let b = vtu::write_vtp(&mesh_data(c_vtp.clone()), &opts).unwrap();
            prop_assert_eq!(vtu::read(&b).unwrap().mesh, Some(c_vtp.clone()));
        }
    }

    #[test]
    fn datamine_msh_medit_canonical_round_trip(m in random_mesh()) {
        let c_dm = canonicalize(&m, Format::DatamineCsv);
        prop_assert_eq!(&canonicalize(&c_dm, Format::DatamineCsv), &c_dm);
        let (pt, tr) = datamine_csv::write(&mesh_data(c_dm.clone()), &WriteOptions::default()).unwrap();
        prop_assert_eq!(datamine_csv::read(&pt, &tr).unwrap().mesh, Some(c_dm));

        let c_msh = canonicalize(&m, Format::Msh);
        prop_assert_eq!(&canonicalize(&c_msh, Format::Msh), &c_msh);
        for ascii in [true, false] {
            let opts = WriteOptions { ascii, ..WriteOptions::default() };
            let b = msh::write(&mesh_data(c_msh.clone()), &opts).unwrap();
            prop_assert_eq!(msh::read(&b).unwrap().mesh, Some(c_msh.clone()));
        }

        let c_med = canonicalize(&m, Format::Medit);
        prop_assert_eq!(&canonicalize(&c_med, Format::Medit), &c_med);
        let b = medit::write(&mesh_data(c_med.clone()), &WriteOptions::default()).unwrap();
        prop_assert_eq!(medit::read(&b).unwrap().mesh, Some(c_med));
    }
}

#[test]
fn dxf_insunits_round_trips_all_core_units() {
    let tri = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    for (input, want_name, want_code) in [
        ("in", "in", 1),
        ("ft", "ft", 2),
        ("feet", "ft", 2),
        ("mm", "mm", 4),
        ("cm", "cm", 5),
        ("m", "m", 6),
        ("meter", "m", 6),
        ("km", "km", 7),
        ("yd", "yd", 10),
        ("us_ft", "us_ft", 21),
        ("us_survey_foot", "us_ft", 21),
    ] {
        let data = Data {
            mesh: Some(tri.clone().with_length_unit(Some(input.into()))),
            length_unit: Some(input.into()),
            ..Data::default()
        };
        let bytes = dxf::write(&data, &WriteOptions::default()).unwrap();
        let text = String::from_utf8(bytes.clone()).unwrap();
        assert!(
            text.contains(&format!("$INSUNITS\n 70\n{want_code}\n")),
            "{input} did not write code {want_code}"
        );
        let back = dxf::read(&bytes).unwrap();
        assert_eq!(back.length_unit.as_deref(), Some(want_name), "{input}");
        assert_eq!(
            back.mesh.unwrap().length_unit.as_deref(),
            Some(want_name),
            "{input}"
        );
    }
}
