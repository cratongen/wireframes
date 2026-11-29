mod cad_common;

use cad_common::*;
use proptest::prelude::*;
use wireframes_core::{ColumnData, Mesh};
use wireframes_io::{Data, WriteOptions, medit, msh};

fn skip(ascii: bool) -> WriteOptions {
    WriteOptions {
        ascii,
        skip_unsupported_columns: true,
        ..WriteOptions::default()
    }
}

fn through(m: &Mesh, ascii: bool, gmsh: bool) -> Mesh {
    let data = mesh_data(m.clone());
    let back: Data = if gmsh {
        msh::read(&msh::write(&data, &skip(ascii)).unwrap()).unwrap()
    } else {
        medit::read(&medit::write(&data, &skip(ascii)).unwrap()).unwrap()
    };
    back.mesh.unwrap()
}

fn sorted(m: &Mesh) -> Vec<[u32; 3]> {
    let mut t = m.triangles().to_vec();
    t.sort_unstable();
    t
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// MSH keeps vertices, faces in order, and Float64 columns bit for bit;
    /// an Int64 column comes back as Float64 when every value is within 2^53.
    #[test]
    fn msh_keeps_geometry_order_and_numeric_columns(m in attributed_mesh(), ascii in any::<bool>()) {
        let back = through(&m, ascii, true);
        prop_assert_eq!(back.vertices(), m.vertices());
        prop_assert_eq!(back.triangles(), m.triangles());
        prop_assert_eq!(back.vertex_attributes().column("grade"), m.vertex_attributes().column("grade"));
        prop_assert_eq!(back.face_attributes().column("density"), m.face_attributes().column("density"));
        for (table, back_table, name) in [
            (m.vertex_attributes(), back.vertex_attributes(), "code"),
            (m.face_attributes(), back.face_attributes(), "domain"),
        ] {
            let ColumnData::Int64(v) = &table.column(name).unwrap().data else { unreachable!() };
            let exact = v.iter().all(|x| x.unsigned_abs() <= 1 << 53);
            match back_table.column(name) {
                Some(c) => {
                    prop_assert!(exact);
                    let want: Vec<f64> = v.iter().map(|&x| x as f64).collect();
                    prop_assert_eq!(&c.data, &ColumnData::Float64(want));
                }
                None => prop_assert!(!exact),
            }
        }
        prop_assert_eq!(through(&back, !ascii, true), back);
    }

    /// Medit keeps vertices and the set of faces (triangles first, then
    /// quadrilaterals) and is a fixed point after one write and read.
    #[test]
    fn medit_keeps_vertices_and_faces(m in attributed_mesh()) {
        let back = through(&m, false, false);
        prop_assert_eq!(back.vertices(), m.vertices());
        prop_assert_eq!(sorted(&back), sorted(&m));
        prop_assert_eq!(through(&back, false, false), back);
    }
}

#[test]
fn damaged_files_never_panic() {
    let m = attributed_mesh_example();
    for ascii in [true, false] {
        let bytes = msh::write(&mesh_data(m.clone()), &skip(ascii)).unwrap();
        never_panics(&bytes, |b| drop(msh::read(b)));
    }
    let bytes = medit::write(&mesh_data(m), &skip(true)).unwrap();
    never_panics(&bytes, |b| drop(medit::read(b)));
}

fn attributed_mesh_example() -> Mesh {
    use proptest::strategy::ValueTree;
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
    let rng = TestRng::from_seed(RngAlgorithm::ChaCha, &[7; 32]);
    let mut runner = TestRunner::new_with_rng(Config::default(), rng);
    loop {
        let m = attributed_mesh().new_tree(&mut runner).unwrap().current();
        if m.n_faces() >= 4 {
            return m;
        }
    }
}
