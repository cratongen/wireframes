mod cad_common;
mod plain_support;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use proptest::prelude::*;
use wireframes_core::{Column, ColumnData, Error, Mesh, Table};
use wireframes_io::{
    DxfEntity, UnstructuredGrid, WriteOptions, datamine_csv, dxf, off, ply, stl, vtk, vtu,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "wireframes_io_prop_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn bad_f64(kind: usize) -> (f64, &'static str) {
    match kind % 3 {
        0 => (f64::NAN, "nan"),
        1 => (f64::INFINITY, "inf"),
        _ => (f64::NEG_INFINITY, "-inf"),
    }
}

fn bounded_coord() -> impl Strategy<Value = f64> {
    prop_oneof![
        -1e6..1e6f64,
        (-1000i32..1000).prop_map(f64::from),
        Just(0.0),
    ]
}

fn simple_tri_mesh() -> impl Strategy<Value = Mesh> {
    (3usize..10).prop_flat_map(|n| {
        (
            prop::collection::vec([bounded_coord(), bounded_coord(), bounded_coord()], n),
            prop::collection::vec([0..n as u32, 0..n as u32, 0..n as u32], 1..8),
        )
            .prop_map(|(verts, tris)| Mesh::new(verts, tris).unwrap())
    })
}

fn build_ascii_vtu_with_bad_point(m: &Mesh, bad_flat: usize, bad_str: &str) -> (Vec<u8>, usize) {
    let mut pt_tokens = Vec::with_capacity(m.n_vertices() * 3);
    for (vi, p) in m.vertices().iter().enumerate() {
        for (ci, &x) in p.iter().enumerate() {
            if vi * 3 + ci == bad_flat {
                pt_tokens.push(bad_str.to_string());
            } else {
                pt_tokens.push(format!("{x:?}"));
            }
        }
    }
    let conn: Vec<String> = m
        .triangles()
        .iter()
        .flat_map(|t| t.iter().map(|i| i.to_string()))
        .collect();
    let offsets: Vec<String> = (1..=m.n_faces()).map(|i| (i * 3).to_string()).collect();
    let types = vec!["5"; m.n_faces()].join(" ");
    let prefix = format!(
        "<?xml version=\"1.0\"?>\n\
         <VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\">\n\
         <UnstructuredGrid>\n\
         <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">\n\
         <Points><DataArray type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">",
        m.n_vertices(),
        m.n_faces()
    );
    let data_at = prefix.len();
    let xml = format!(
        "{prefix}{}</DataArray></Points>\n\
         <Cells>\n\
         <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">{}</DataArray>\n\
         <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">{}</DataArray>\n\
         <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">{types}</DataArray>\n\
         </Cells>\n\
         </Piece>\n\
         </UnstructuredGrid>\n\
         </VTKFile>\n",
        pt_tokens.join(" "),
        conn.join(" "),
        offsets.join(" "),
    );
    (xml.into_bytes(), data_at)
}

fn parse_dxf_pairs(text: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::with_capacity(lines.len() / 2);
    let mut i = 0;
    while i + 1 < lines.len() {
        out.push((lines[i].to_string(), lines[i + 1].to_string()));
        i += 2;
    }
    out
}

fn join_dxf_pairs(pairs: &[(String, String)]) -> Vec<u8> {
    let mut out = String::new();
    for (c, v) in pairs {
        out.push_str(c);
        out.push('\n');
        out.push_str(v);
        out.push('\n');
    }
    out.into_bytes()
}

fn random_corruptions(
    bytes: &[u8],
    cuts: &[usize],
    flips: &[(usize, u8)],
    read_fn: impl Fn(&[u8]),
) {
    if bytes.is_empty() {
        read_fn(bytes);
        return;
    }
    for &cut in cuts {
        let end = cut % bytes.len();
        read_fn(&bytes[..end]);
    }
    for &(idx, val) in flips {
        let mut copy = bytes.to_vec();
        let pos = idx % copy.len();
        copy[pos] = val;
        read_fn(&copy);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Commit `3433c07`: Unknown extension errors list every supported format,
    /// and plain `.csv` explains the `<name>_tr.csv` / `<name>_pt.csv` Datamine pair rule.
    #[test]
    fn unknown_extension_error_lists_all_supported_formats(
        stem in "[a-zA-Z0-9_-]{1,12}",
        ext in prop_oneof![
            Just("csv".to_string()),
            "[a-zA-Z]{1,6}".prop_filter("unknown extension", |e| {
                !matches!(
                    e.to_ascii_lowercase().as_str(),
                    "obj" | "ply" | "off" | "stl" | "dxf" | "vtk" | "vtu" | "vtp" | "msh" | "mesh" | "csv"
                )
            }),
        ],
    ) {
        let lower_stem = stem.to_ascii_lowercase();
        let is_plain_csv = ext.eq_ignore_ascii_case("csv");
        prop_assume!(!is_plain_csv || (!lower_stem.ends_with("_tr") && !lower_stem.ends_with("_pt")));
        let filename = format!("{stem}.{ext}");
        let err = wireframes_io::detect(Path::new(&filename)).unwrap_err();
        match err {
            Error::Unsupported(msg) => {
                if is_plain_csv {
                    prop_assert!(
                        msg.contains("_tr.csv") && msg.contains("_pt.csv"),
                        "plain csv error missing pair hint: {msg}"
                    );
                } else {
                    for expected in [
                        ".obj", ".ply", ".off", ".stl", ".dxf", ".vtk", ".vtu", ".vtp", ".msh",
                        ".mesh", "_tr.csv", "_pt.csv",
                    ] {
                        prop_assert!(
                            msg.contains(expected),
                            "unknown extension error missing {expected}: {msg}"
                        );
                    }
                }
            }
            other => prop_assert!(false, "expected Error::Unsupported, got {other:?}"),
        }
    }

    /// Commit `a8cc4e8`: Non-finite coordinates in ASCII/binary VTK and ASCII/binary VTU
    /// return `Error::Format` with line (ASCII VTK) or byte offset (binary VTK/VTU), never `InvalidInput`.
    #[test]
    fn non_finite_vtk_and_vtu_points_report_location(
        m in simple_tri_mesh(),
        v_pick in any::<usize>(),
        c_idx in 0usize..3,
        bad_kind in 0usize..3,
    ) {
        let vi = v_pick % m.n_vertices();
        let flat = vi * 3 + c_idx;
        let (bad_val, bad_tok) = bad_f64(bad_kind);
        let needle_pts = format!("POINTS {} double\n", m.n_vertices());
        let expected_point = format!("point {vi} coordinate {c_idx} is not finite");

        // 1. ASCII VTK
        let ascii_vtk = vtk::write(&cad_common::mesh_data(m.clone()), &cad_common::ascii()).unwrap();
        let text = String::from_utf8(ascii_vtk).unwrap();
        let header_end = text.find(&needle_pts).unwrap() + needle_pts.len();
        let after_header = &text[header_end..];
        let mut rebuilt = text[..header_end].to_string();
        let n_coord_lines = (m.n_vertices() * 3).div_ceil(9);
        let mut lines_iter = after_header.lines();
        for row in 0..n_coord_lines {
            let line = lines_iter.next().unwrap();
            let mut toks: Vec<&str> = line.split_whitespace().collect();
            if flat / 9 == row {
                toks[flat % 9] = bad_tok;
            }
            rebuilt.push_str(&toks.join(" "));
            rebuilt.push('\n');
        }
        for rest in lines_iter {
            rebuilt.push_str(rest);
            rebuilt.push('\n');
        }
        let expected_line = 6 + (flat / 9) as u64;
        match vtk::read(rebuilt.as_bytes()).unwrap_err() {
            Error::Format { line, message, .. } => {
                prop_assert_eq!(line, Some(expected_line));
                prop_assert!(message.contains(&expected_point), "{message}");
            }
            other => prop_assert!(false, "ASCII VTK expected Format, got {other:?}"),
        }

        // 2. Binary VTK
        let mut bin_vtk = vtk::write(&cad_common::mesh_data(m.clone()), &WriteOptions::default()).unwrap();
        let bin_pts_start = find_bytes(&bin_vtk, needle_pts.as_bytes()).unwrap() + needle_pts.len();
        let bad_off = bin_pts_start + flat * 8;
        bin_vtk[bad_off..bad_off + 8].copy_from_slice(&bad_val.to_be_bytes());
        match vtk::read(&bin_vtk).unwrap_err() {
            Error::Format { line, message, .. } => {
                prop_assert!(line.is_none());
                prop_assert!(
                    message.contains(&expected_point)
                        && message.contains(&format!("at byte {bad_off}")),
                    "{message}"
                );
            }
            other => prop_assert!(false, "binary VTK expected Format, got {other:?}"),
        }

        // 3. Binary VTU (appended raw)
        let mut bin_vtu = vtu::write(&cad_common::mesh_data(m.clone()), &WriteOptions::default()).unwrap();
        let app_tag = find_bytes(&bin_vtu, b"<AppendedData").unwrap();
        let app_start = app_tag + find_bytes(&bin_vtu[app_tag..], b"_").unwrap() + 1;
        let coord_off = app_start + 8 + flat * 8;
        bin_vtu[coord_off..coord_off + 8].copy_from_slice(&bad_val.to_le_bytes());
        match vtu::read(&bin_vtu).unwrap_err() {
            Error::Format { line, message, .. } => {
                prop_assert!(line.is_none());
                prop_assert!(
                    message.contains(&expected_point)
                        && message.contains(&format!("at byte {app_start}")),
                    "{message}"
                );
            }
            other => prop_assert!(false, "binary VTU expected Format, got {other:?}"),
        }

        // 4. ASCII VTU
        let (ascii_vtu, data_at) = build_ascii_vtu_with_bad_point(&m, flat, bad_tok);
        match vtu::read(&ascii_vtu).unwrap_err() {
            Error::Format { line, message, .. } => {
                prop_assert!(line.is_none());
                prop_assert!(
                    message.contains(&expected_point)
                        && message.contains(&format!("at byte {data_at}")),
                    "{message}"
                );
            }
            other => prop_assert!(false, "ASCII VTU expected Format, got {other:?}"),
        }
    }

    /// Commits `6746f4c`, `02f6eba`: Datamine CSV drops trailing empty delimiter columns,
    /// keeps quoted numeric-looking strings as `Utf8`, prefers `TRIANGLE` over `TRISOL`
    /// even when `TRISOL` appears earlier, and round-trips cleanly.
    #[test]
    fn datamine_csv_trailing_delimiters_quoted_numeric_strings_and_trisol(
        m in simple_tri_mesh(),
        trailing in 1usize..4,
        codes in prop::collection::vec((0u32..1000, 3usize..7), 10),
        trisol_vals in prop::collection::vec(1i32..10_000, 10),
    ) {
        let nf = m.n_faces();
        let pad = ",".repeat(trailing);
        let mut pt = format!("XP,YP,ZP,PID{pad}\n");
        for (i, p) in m.vertices().iter().enumerate() {
            pt.push_str(&format!("{:?},{:?},{:?},{}{pad}\n", p[0], p[1], p[2], i + 1));
        }

        let mut expected_codes = Vec::with_capacity(nf);
        let mut expected_trisol = Vec::with_capacity(nf);
        let mut tr = format!("TRISOL,TRIANGLE,PID1,PID2,PID3,CODE{pad}\n");
        for (i, t) in m.triangles().iter().enumerate() {
            let (num, width) = codes[i];
            let code_str = format!("{num:0width$}");
            let trisol_v = trisol_vals[i];
            tr.push_str(&format!(
                "{trisol_v},{},{},{},{},\"{code_str}\"{pad}\n",
                i + 1,
                t[0] + 1,
                t[1] + 1,
                t[2] + 1,
            ));
            expected_codes.push(code_str);
            expected_trisol.push(f64::from(trisol_v));
        }

        let back = datamine_csv::read(pt.as_bytes(), tr.as_bytes())
            .unwrap()
            .mesh
            .unwrap();
        prop_assert_eq!(back.vertices(), m.vertices());
        prop_assert_eq!(back.triangles(), m.triangles());
        prop_assert_eq!(back.vertex_attributes().num_columns(), 0);
        prop_assert_eq!(back.face_attributes().names(), &["TRISOL", "CODE"]);
        prop_assert_eq!(
            &back.face_attributes().column("CODE").unwrap().data,
            &ColumnData::Utf8(expected_codes)
        );
        prop_assert_eq!(
            &back.face_attributes().column("TRISOL").unwrap().data,
            &ColumnData::Float64(expected_trisol)
        );

        let (pt2, tr2) = datamine_csv::write(&cad_common::mesh_data(back.clone()), &WriteOptions::default()).unwrap();
        let again = datamine_csv::read(&pt2, &tr2).unwrap().mesh.unwrap();
        prop_assert_eq!(again, back);
    }

    /// Commits `6746f4c`, `02f6eba`: Datamine CSV rejects `|i64| > 2^53` unless
    /// `skip_unsupported_columns` is set, and `wireframes_io::read` reports the exact
    /// faulting file path (`_pt.csv` vs `_tr.csv`) and 1-based line number on non-finite input.
    #[test]
    fn datamine_csv_i64_precision_guard_and_faulting_file_path(
        m in simple_tri_mesh(),
        big_val in prop_oneof![
            ((1i64 << 53) + 1)..=i64::MAX,
            i64::MIN..=(-(1i64 << 53) - 1),
        ],
        on_vertex in any::<bool>(),
        fault_in_pt in any::<bool>(),
        row_pick in any::<usize>(),
        col_pick in 0usize..3,
        bad_kind in 0usize..3,
    ) {
        // (a) i64 precision guard
        let guarded = if on_vertex {
            let mut vals = vec![0i64; m.n_vertices()];
            vals[0] = big_val;
            m.clone()
                .with_vertex_column("BIG_ID", Column::i64(vals))
                .unwrap()
        } else {
            let mut vals = vec![0i64; m.n_faces()];
            vals[0] = big_val;
            m.clone()
                .with_face_column("BIG_ID", Column::i64(vals))
                .unwrap()
        };
        prop_assert!(matches!(
            datamine_csv::write(&cad_common::mesh_data(guarded.clone()), &WriteOptions::default()),
            Err(Error::Unsupported(_))
        ));
        let skip_opts = WriteOptions {
            skip_unsupported_columns: true,
            ..WriteOptions::default()
        };
        let (pt_ok, tr_ok) = datamine_csv::write(&cad_common::mesh_data(guarded), &skip_opts).unwrap();
        let back_ok = datamine_csv::read(&pt_ok, &tr_ok).unwrap().mesh.unwrap();
        prop_assert_eq!(back_ok.vertex_attributes().num_columns(), 0);
        prop_assert_eq!(back_ok.face_attributes().num_columns(), 0);

        // (b) exact faulting file path and line number via wireframes_io::read(&tr_path)
        let (pt_bytes, tr_bytes) =
            datamine_csv::write(&cad_common::mesh_data(m.clone()), &WriteOptions::default()).unwrap();
        let mut pt_lines: Vec<String> = String::from_utf8(pt_bytes)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        let mut tr_lines: Vec<String> = String::from_utf8(tr_bytes)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();

        let (_, bad_tok) = bad_f64(bad_kind);
        let expected_line = if fault_in_pt {
            let r = row_pick % m.n_vertices();
            let mut fields: Vec<String> = pt_lines[r + 1].split(',').map(String::from).collect();
            fields[col_pick] = bad_tok.to_string();
            pt_lines[r + 1] = fields.join(",");
            (r + 2) as u64
        } else {
            let r = row_pick % m.n_faces();
            let mut fields: Vec<String> = tr_lines[r + 1].split(',').map(String::from).collect();
            // PID1, PID2, PID3 are at indices 1, 2, 3
            fields[1 + col_pick] = bad_tok.to_string();
            tr_lines[r + 1] = fields.join(",");
            (r + 2) as u64
        };

        let dir = TempDir::new("dm_fault");
        let pt_path = dir.path().join("ore_pt.csv");
        let tr_path = dir.path().join("ore_tr.csv");
        std::fs::write(&pt_path, pt_lines.join("\n") + "\n").unwrap();
        std::fs::write(&tr_path, tr_lines.join("\n") + "\n").unwrap();

        let expected_path = if fault_in_pt { &pt_path } else { &tr_path };
        match wireframes_io::read(&tr_path).unwrap_err() {
            Error::Format { path, line, .. } => {
                prop_assert_eq!(path.as_deref(), Some(expected_path.as_path()));
                prop_assert_eq!(line, Some(expected_line));
            }
            other => prop_assert!(false, "expected Error::Format, got {other:?}"),
        }
    }

    /// Commit `03e4c75`: DXF skips UTF-8 BOM and paper-space (`67=1`) entities with a warning
    /// naming the skipped count, and warns when reading smoothed `MESH` entities (`91 > 0`).
    #[test]
    fn dxf_model_space_bom_paperspace_skip_and_smoothing_warning(
        m in cad_common::canonical_mesh(3),
        with_bom in any::<bool>(),
        k_paper in 1usize..6,
        smooth_level in 1i64..5,
        n_smooth in 1usize..4,
    ) {
        prop_assume!(m.n_faces() > 0);
        let raw = dxf::write(&cad_common::mesh_data(m.clone()), &WriteOptions::default()).unwrap();
        let text = String::from_utf8(raw).unwrap();
        let mut paper_entities = String::new();
        for i in 0..k_paper {
            let o = 1e9 + i as f64 * 10.0;
            paper_entities.push_str(&format!(
                "  0\n3DFACE\n  8\nPAPER\n 67\n1\n\
                  10\n{o}\n 20\n0\n 30\n0\n\
                  11\n{}\n 21\n0\n 31\n0\n\
                  12\n{o}\n 22\n1\n 32\n0\n\
                  13\n{o}\n 23\n1\n 33\n0\n",
                o + 1.0
            ));
        }
        let injected = text.replace(
            "  0\nENDSEC\n  0\nEOF\n",
            &format!("{paper_entities}  0\nENDSEC\n  0\nEOF\n"),
        );
        let mut bytes = Vec::new();
        if with_bom {
            bytes.extend_from_slice(b"\xEF\xBB\xBF");
        }
        bytes.extend_from_slice(injected.as_bytes());

        let back = dxf::read(&bytes).unwrap();
        let bm = back.mesh.unwrap();
        prop_assert_eq!(bm.vertices(), m.vertices());
        prop_assert_eq!(bm.triangles(), m.triangles());
        prop_assert!(
            back.warnings
                .iter()
                .any(|w| w.contains(&format!("skipped {k_paper} paper space entities"))),
            "missing paper-space warning: {:?}",
            back.warnings
        );

        // Smoothed MESH entities emit level-0 cage warning
        let mut smooth_body = String::from("  0\nSECTION\n  2\nENTITIES\n");
        for i in 0..n_smooth {
            let x = i as f64 * 10.0;
            smooth_body.push_str(&format!(
                "  0\nMESH\n  8\nA\n 71\n2\n 72\n0\n 91\n{smooth_level}\n 92\n3\n\
                  10\n{x}\n 20\n0\n 30\n0\n\
                  10\n{}\n 20\n0\n 30\n0\n\
                  10\n{x}\n 20\n1\n 30\n0\n\
                  93\n4\n 90\n3\n 90\n0\n 90\n1\n 90\n2\n",
                x + 1.0
            ));
        }
        smooth_body.push_str("  0\nENDSEC\n  0\nEOF\n");
        let mut smooth_bytes = Vec::new();
        if with_bom {
            smooth_bytes.extend_from_slice(b"\xEF\xBB\xBF");
        }
        smooth_bytes.extend_from_slice(smooth_body.as_bytes());
        let smooth_back = dxf::read(&smooth_bytes).unwrap();
        prop_assert_eq!(smooth_back.mesh.unwrap().n_faces(), n_smooth);
        prop_assert!(
            smooth_back
                .warnings
                .iter()
                .any(|w| w.contains(&format!("level-0 cage of {n_smooth} MESH"))),
            "missing smoothing warning: {:?}",
            smooth_back.warnings
        );
    }

    /// Commits `062a1b4`, `03e4c75`: DXF truncation without `0/EOF`, missing `3DFACE` corner
    /// group, and non-finite coordinates all return `Error::Format` with a 1-based line number.
    #[test]
    fn dxf_truncation_missing_corner_and_non_finite_report_line(
        m in cad_common::canonical_mesh(3),
        mutation in 0usize..3,
        face_pick in any::<usize>(),
        group_pick in 0usize..9,
        bad_kind in 0usize..3,
    ) {
        prop_assume!(m.n_faces() > 0);
        let raw = dxf::write(&cad_common::mesh_data(m.clone()), &WriteOptions::default()).unwrap();
        let text = String::from_utf8(raw).unwrap();
        let mut pairs = parse_dxf_pairs(&text);
        let target_face = face_pick % m.n_faces();
        const REQUIRED_CODES: [&str; 9] = ["10", "20", "30", "11", "21", "31", "12", "22", "32"];
        let target_code = REQUIRED_CODES[group_pick];

        let mutated = match mutation {
            0 => {
                // Strip trailing 0/EOF (and optionally ENDSEC)
                pairs.pop();
                join_dxf_pairs(&pairs)
            }
            1 => {
                // Delete one required corner group from target_face
                let mut seen_faces = 0usize;
                let mut in_target = false;
                let mut remove_at = None;
                for (idx, (c, v)) in pairs.iter().enumerate() {
                    if c.trim() == "0" {
                        if v.trim() == "3DFACE" {
                            in_target = seen_faces == target_face;
                            seen_faces += 1;
                        } else {
                            in_target = false;
                        }
                    } else if in_target && c.trim() == target_code {
                        remove_at = Some(idx);
                        break;
                    }
                }
                pairs.remove(remove_at.expect("corner group present"));
                join_dxf_pairs(&pairs)
            }
            _ => {
                // Replace one coordinate value with nan/inf/-inf
                let (_, bad_tok) = bad_f64(bad_kind);
                let mut seen_faces = 0usize;
                let mut in_target = false;
                for (c, v) in &mut pairs {
                    if c.trim() == "0" {
                        if v.trim() == "3DFACE" {
                            in_target = seen_faces == target_face;
                            seen_faces += 1;
                        } else {
                            in_target = false;
                        }
                    } else if in_target && c.trim() == target_code {
                        *v = bad_tok.to_string();
                        break;
                    }
                }
                join_dxf_pairs(&pairs)
            }
        };

        match dxf::read(&mutated).unwrap_err() {
            Error::Format { line: Some(l), .. } => prop_assert!(l >= 1),
            other => prop_assert!(false, "expected Error::Format with line, got {other:?}"),
        }
    }

    /// Commit `b1ddeaf`: ASCII STL missing `endsolid` reports a line-numbered format error;
    /// binary STL starting with `"solid ..."` plus trailing padding bytes reads as binary with
    /// exact triangle count and a warning naming the trailing byte count.
    #[test]
    fn stl_ascii_requires_endsolid_and_solid_headed_padded_binary_reads(
        m in plain_support::stl_mesh(12),
        pad in prop::collection::vec(any::<u8>(), 1..=64),
    ) {
        // (a) ASCII STL missing endsolid
        let ascii_bytes = stl::write(&plain_support::mesh_data(m.clone()), &plain_support::ascii()).unwrap();
        let ascii_text = String::from_utf8(ascii_bytes).unwrap();
        let cut = ascii_text.rfind("endsolid").expect("endsolid present");
        match stl::read(&ascii_text.as_bytes()[..cut]).unwrap_err() {
            Error::Format {
                line: Some(l),
                message,
                ..
            } => {
                prop_assert!(l >= 1);
                prop_assert!(message.contains("endsolid"), "{message}");
            }
            other => prop_assert!(false, "expected Error::Format with line, got {other:?}"),
        }

        // (b) Binary STL with "solid ..." header + trailing padding bytes
        let mut bin_bytes = stl::write(&plain_support::mesh_data(m.clone()), &plain_support::binary()).unwrap();
        let mut header = [b' '; 80];
        let label = b"solid exported binary mesh";
        header[..label.len()].copy_from_slice(label);
        bin_bytes[..80].copy_from_slice(&header);
        bin_bytes.extend_from_slice(&pad);

        let back = stl::read(&bin_bytes).unwrap();
        prop_assert_eq!(back.mesh.unwrap().n_faces(), m.n_faces());
        prop_assert_eq!(
            back.warnings,
            vec![format!(
                "binary stl declares {} triangles; ignored {} trailing bytes",
                m.n_faces(),
                pad.len()
            )]
        );
    }

    /// Commit `59e66bc`: `stl::f32_rounding` matches brute-force moved vertex count and
    /// exact worst coordinate delta across mixed exact f32 dyadics and UTM f64 coordinates.
    #[test]
    fn stl_f32_rounding_counts_moved_vertices_and_exact_worst_delta(
        verts in prop::collection::vec(
            prop_oneof![
                (-100i32..100, -100i32..100, -100i32..100).prop_map(|(x, y, z)| {
                    [f64::from(x) / 8.0, f64::from(y) / 8.0, f64::from(z) / 8.0]
                }),
                [
                    500_000.0f64..800_000.0,
                    5_000_000.0f64..8_000_000.0,
                    -500.0f64..3000.0,
                ],
            ],
            3..20,
        ),
    ) {
        let m = Mesh::new(verts.clone(), vec![[0, 1, 2]]).unwrap();
        let mut expected_moved = 0usize;
        let mut expected_worst = 0.0f64;
        for p in &verts {
            let d = p
                .iter()
                .map(|&x| (x - (x as f32 as f64)).abs())
                .fold(0.0f64, f64::max);
            if d != 0.0 {
                expected_moved += 1;
                expected_worst = expected_worst.max(d);
            }
        }
        prop_assert_eq!(stl::f32_rounding(&m), (expected_moved, expected_worst));
    }

    /// Commit `f1cc225`: Binary PLY non-finite coordinate errors report the exact byte offset
    /// measured from the beginning of the file.
    #[test]
    fn binary_ply_non_finite_offset_matches_file_byte_position(
        (m, _) in plain_support::polygon_mesh(10, 6),
        v_pick in any::<usize>(),
        c_idx in 0usize..3,
        with_attr in any::<bool>(),
        bad_kind in 0usize..3,
    ) {
        let nv = m.n_vertices();
        let m = if with_attr {
            m.with_vertex_column("grade", Column::f64(vec![1.5; nv])).unwrap()
        } else {
            m
        };
        let mut bytes = ply::write(&plain_support::mesh_data(m), &plain_support::binary()).unwrap();
        let header_marker = b"end_header\n";
        let body_start = find_bytes(&bytes, header_marker).unwrap() + header_marker.len();
        let stride = if with_attr { 32 } else { 24 };
        let vi = v_pick % nv;
        let off = body_start + vi * stride + c_idx * 8;
        let (bad_val, _) = bad_f64(bad_kind);
        bytes[off..off + 8].copy_from_slice(&bad_val.to_le_bytes());

        match ply::read(&bytes).unwrap_err() {
            Error::Format { message, .. } => {
                prop_assert!(
                    message.contains(&format!("at byte {off}")),
                    "expected byte offset {off}, got: {message}"
                );
            }
            other => prop_assert!(false, "expected Error::Format, got {other:?}"),
        }
    }

    /// Commit `4284d69`: Truncated OFF files report the exact EOF line number, and VTU/VTP
    /// files missing `</VTKFile>` or truncated inside `DataArray`/appended data return `Error::Format`.
    #[test]
    fn truncated_off_and_vtu_report_line_or_byte_location(
        (m, _) in plain_support::polygon_mesh(10, 6),
        keep_pick in any::<usize>(),
        vtp in any::<bool>(),
        use_zlib in any::<bool>(),
        cut_frac in 0.0f64..0.99,
    ) {
        prop_assume!(m.n_faces() > 0);
        // (a) OFF truncated at a random line before the final face
        let off_bytes = off::write(&plain_support::mesh_data(m.clone()), &plain_support::ascii()).unwrap();
        let off_lines: Vec<&str> = std::str::from_utf8(&off_bytes).unwrap().lines().collect();
        let keep = 1 + (keep_pick % (off_lines.len() - 1));
        let truncated_off = off_lines[..keep].join("\n") + "\n";
        match off::read(truncated_off.as_bytes()).unwrap_err() {
            Error::Format { line, .. } => prop_assert_eq!(line, Some(keep as u64)),
            other => prop_assert!(false, "OFF expected Error::Format, got {other:?}"),
        }

        // (b) VTU/VTP with </VTKFile> stripped
        let opts = WriteOptions {
            zlib: use_zlib,
            ..WriteOptions::default()
        };
        let xml_bytes = if vtp {
            vtu::write_vtp(&plain_support::mesh_data(m.clone()), &opts).unwrap()
        } else {
            vtu::write(&plain_support::mesh_data(m.clone()), &opts).unwrap()
        };
        let end_tag = find_bytes(&xml_bytes, b"</VTKFile>").unwrap();
        match vtu::read(&xml_bytes[..end_tag]).unwrap_err() {
            Error::Format { message, .. } => {
                prop_assert!(
                    message.contains("</VTKFile>") && message.contains("at byte "),
                    "{message}"
                );
            }
            other => prop_assert!(false, "VTU/VTP missing </VTKFile> expected Format, got {other:?}"),
        }

        // (c) VTU/VTP truncated inside appended array payload
        let app_tag = find_bytes(&xml_bytes, b"<AppendedData").unwrap();
        let app_start = app_tag + find_bytes(&xml_bytes[app_tag..], b"_").unwrap() + 1;
        let app_end = find_bytes(&xml_bytes, b"</AppendedData>").unwrap();
        if app_end > app_start {
            let cut = app_start + ((app_end - app_start) as f64 * cut_frac) as usize;
            match vtu::read(&xml_bytes[..cut]).unwrap_err() {
                Error::Format { message, .. } => {
                    prop_assert!(message.contains("at byte "), "{message}");
                }
                other => prop_assert!(false, "truncated VTU/VTP expected Format, got {other:?}"),
            }
        }

        // (d) ASCII VTU truncated inside <DataArray>
        let (ascii_vtu, _) = build_ascii_vtu_with_bad_point(&m, usize::MAX, "0");
        let da_start = find_bytes(&ascii_vtu, b"<DataArray").unwrap();
        let da_close = da_start + find_bytes(&ascii_vtu[da_start..], b"</DataArray>").unwrap();
        let mid = da_start + (da_close - da_start) / 2;
        prop_assert!(
            matches!(vtu::read(&ascii_vtu[..mid]), Err(Error::Format { .. })),
            "truncated ASCII VTU inside DataArray should return Error::Format"
        );
    }

    /// Commit `82f6d5a`: `UnstructuredGrid::surface` fans surface cells (types 5–9), applies
    /// pixel `[0,1,3,2]` winding and strip alternating winding, skips volume cells (10, 12),
    /// maps `point_data` & `cell_data`, and rejects malformed grids.
    #[test]
    fn unstructured_grid_surface_fans_cells_skips_volumes_and_maps_data(
        n_pts in 8usize..14,
        specs in prop::collection::vec(
            (prop::sample::select(vec![5u8, 6, 7, 8, 9, 10, 12]), 3usize..7, any::<i64>()),
            1..12,
        ),
        seed in any::<u64>(),
    ) {
        let points: Vec<[f64; 3]> = (0..n_pts)
            .map(|i| [i as f64, (i * i) as f64, (i % 3) as f64])
            .collect();
        let point_data = Table::new(n_pts)
            .with_column("grade", Column::f64((0..n_pts).map(|i| i as f64 * 0.25).collect()))
            .unwrap();

        let mut cell_types = Vec::with_capacity(specs.len());
        let mut offsets = vec![0i64];
        let mut connectivity = Vec::new();
        let mut cell_ids = Vec::with_capacity(specs.len());
        let mut expected_tris: Vec<[u32; 3]> = Vec::new();
        let mut expected_cell_ids: Vec<i64> = Vec::new();

        for (c, &(ty, extra_len, cid)) in specs.iter().enumerate() {
            let count = match ty {
                5 => 3,
                6 | 7 => extra_len,
                8..=10 => 4,
                12 => 8,
                _ => unreachable!(),
            };
            let base_pt = (seed as usize) % n_pts;
            let ids: Vec<u32> = (0..count)
                .map(|k| ((base_pt + c * 5 + k) % n_pts) as u32)
                .collect();
            cell_types.push(ty);
            connectivity.extend(ids.iter().map(|&i| i64::from(i)));
            offsets.push(connectivity.len() as i64);
            cell_ids.push(cid);

            match ty {
                5 | 7 | 9 => {
                    for k in 1..ids.len() - 1 {
                        expected_tris.push([ids[0], ids[k], ids[k + 1]]);
                        expected_cell_ids.push(cid);
                    }
                }
                6 => {
                    for k in 0..ids.len() - 2 {
                        let tri = if k % 2 == 0 {
                            [ids[k], ids[k + 1], ids[k + 2]]
                        } else {
                            [ids[k + 1], ids[k], ids[k + 2]]
                        };
                        expected_tris.push(tri);
                        expected_cell_ids.push(cid);
                    }
                }
                8 => {
                    expected_tris.push([ids[0], ids[1], ids[3]]);
                    expected_tris.push([ids[0], ids[3], ids[2]]);
                    expected_cell_ids.push(cid);
                    expected_cell_ids.push(cid);
                }
                10 | 12 => {}
                _ => unreachable!(),
            }
        }

        let grid = UnstructuredGrid {
            points: points.clone(),
            cell_types,
            offsets,
            connectivity,
            faces: None,
            point_data: point_data.clone(),
            cell_data: Table::new(specs.len())
                .with_column("cid", Column::i64(cell_ids))
                .unwrap(),
        };

        prop_assert_eq!(grid.n_cells(), specs.len());
        let surf = grid.surface().unwrap();
        prop_assert_eq!(surf.vertices(), &points[..]);
        prop_assert_eq!(surf.vertex_attributes(), &point_data);
        prop_assert_eq!(surf.triangles(), &expected_tris[..]);
        prop_assert_eq!(
            &surf.face_attributes().column("cid").unwrap().data,
            &ColumnData::Int64(expected_cell_ids)
        );

        // Malformed grids are rejected
        let mut bad_offsets = grid.clone();
        bad_offsets.offsets.pop();
        prop_assert!(matches!(bad_offsets.surface(), Err(Error::InvalidInput(_))));

        let short_cell = UnstructuredGrid {
            points: points.clone(),
            cell_types: vec![8],
            offsets: vec![0, 3],
            connectivity: vec![0, 1, 2],
            faces: None,
            point_data: point_data.clone(),
            cell_data: Table::new(1),
        };
        prop_assert!(matches!(short_cell.surface(), Err(Error::InvalidInput(_))));

        let neg_id = UnstructuredGrid {
            points,
            cell_types: vec![5],
            offsets: vec![0, 3],
            connectivity: vec![0, -1, 2],
            faces: None,
            point_data,
            cell_data: Table::new(1),
        };
        prop_assert!(matches!(neg_id.surface(), Err(Error::InvalidInput(_))));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Commit `928fd0e`: CAD formats (DXF, VTK, VTU/VTP, Datamine CSV) round-trip
    /// attributed/canonical meshes cleanly and never panic on random truncations or byte flips.
    #[test]
    fn cad_formats_roundtrip_canonical_and_never_panic_on_corruption(
        attr_m in cad_common::attributed_mesh(),
        canon_m in cad_common::canonical_mesh(4),
        cuts in prop::collection::vec(any::<usize>(), 12),
        flips in prop::collection::vec((any::<usize>(), any::<u8>()), 12),
    ) {
        prop_assume!(canon_m.n_faces() > 0);
        prop_assume!(canon_m.vertices().iter().flatten().all(|&x| x != -1.0e30));

        // VTK ASCII + binary
        for opts in [cad_common::ascii(), WriteOptions::default()] {
            let bytes = vtk::write(&cad_common::mesh_data(attr_m.clone()), &opts).unwrap();
            let back = vtk::read(&bytes).unwrap();
            prop_assert_eq!(back.mesh, Some(attr_m.clone()));
            random_corruptions(&bytes, &cuts, &flips, |b| {
                let _ = vtk::read(b);
            });
        }

        // VTU + VTP (raw + zlib)
        for opts in [WriteOptions::default(), cad_common::zlib()] {
            let vtu_bytes = vtu::write(&cad_common::mesh_data(attr_m.clone()), &opts).unwrap();
            prop_assert_eq!(vtu::read(&vtu_bytes).unwrap().mesh, Some(attr_m.clone()));
            random_corruptions(&vtu_bytes, &cuts, &flips, |b| {
                let _ = vtu::read(b);
            });

            let vtp_bytes = vtu::write_vtp(&cad_common::mesh_data(attr_m.clone()), &opts).unwrap();
            prop_assert_eq!(vtu::read(&vtp_bytes).unwrap().mesh, Some(attr_m.clone()));
            random_corruptions(&vtp_bytes, &cuts, &flips, |b| {
                let _ = vtu::read(b);
            });
        }

        // DXF Face3d + Polyface
        for entity in [DxfEntity::Face3d, DxfEntity::Polyface] {
            let opts = WriteOptions {
                dxf_entity: entity,
                ..WriteOptions::default()
            };
            let dxf_bytes = dxf::write(&cad_common::mesh_data(canon_m.clone()), &opts).unwrap();
            let back = dxf::read(&dxf_bytes).unwrap().mesh.unwrap();
            prop_assert_eq!(back.vertices(), canon_m.vertices());
            prop_assert_eq!(back.triangles(), canon_m.triangles());
            random_corruptions(&dxf_bytes, &cuts, &flips, |b| {
                let _ = dxf::read(b);
            });
        }

        // Datamine CSV
        let tri_only = Mesh::new(canon_m.vertices().to_vec(), canon_m.triangles().to_vec()).unwrap();
        let (pt, tr) = datamine_csv::write(&cad_common::mesh_data(tri_only.clone()), &WriteOptions::default()).unwrap();
        prop_assert_eq!(datamine_csv::read(&pt, &tr).unwrap().mesh, Some(tri_only));
        random_corruptions(&pt, &cuts, &flips, |b| {
            let _ = datamine_csv::read(b, &tr);
        });
        random_corruptions(&tr, &cuts, &flips, |b| {
            let _ = datamine_csv::read(&pt, b);
        });
    }
}
