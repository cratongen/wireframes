//! Medit ASCII `.mesh` (the INRIA libMeshb keywords).

use std::io::Write;

use wireframes_core::{Column, ColumnData, Error, Mesh, Result, Table};

use crate::common::polygon_groups;
use crate::obj::{Polygons, parse_coord, parse_i64, push_f64};
use crate::{Data, WriteOptions};

struct Tokens<'a> {
    b: &'a [u8],
    at: usize,
    line: u64,
}

impl<'a> Tokens<'a> {
    /// The next token, skipping whitespace and `#` comments.
    fn next(&mut self) -> Option<&'a [u8]> {
        loop {
            match self.b.get(self.at)? {
                b'\n' => self.line += 1,
                b'#' => {
                    while self.b.get(self.at).is_some_and(|&c| c != b'\n') {
                        self.at += 1;
                    }
                    continue;
                }
                c if c.is_ascii_whitespace() => {}
                _ => break,
            }
            self.at += 1;
        }
        let start = self.at;
        while self
            .b
            .get(self.at)
            .is_some_and(|&c| !c.is_ascii_whitespace() && c != b'#')
        {
            self.at += 1;
        }
        Some(&self.b[start..self.at])
    }

    fn need(&mut self, what: &str) -> Result<&'a [u8]> {
        self.next()
            .ok_or_else(|| Error::format_at(self.line, format!("file ends before {what}")))
    }

    fn int(&mut self, what: &str) -> Result<i64> {
        let t = self.need(what)?;
        parse_i64(t, self.line)
    }

    fn count(&mut self, keyword: &str) -> Result<usize> {
        let n = self.int(&format!("the {keyword} count"))?;
        usize::try_from(n)
            .map_err(|_| Error::format_at(self.line, format!("{keyword} count {n} is negative")))
    }

    fn peek_is_number(&self) -> bool {
        let mut probe = Tokens { ..*self };
        probe.next().is_some_and(|t| !is_keyword(t))
    }
}

fn is_keyword(t: &[u8]) -> bool {
    t.first().is_some_and(u8::is_ascii_alphabetic)
}

/// Node count and corner count of the surface element keywords.
fn surface(keyword: &str) -> Option<(usize, usize)> {
    match keyword {
        "triangles" => Some((3, 3)),
        "trianglesp2" => Some((6, 3)),
        "quadrilaterals" => Some((4, 4)),
        "quadrilateralsq2" => Some((9, 4)),
        _ => None,
    }
}

const SKIPPED_ELEMENTS: [&str; 8] = [
    "edges",
    "edgesp2",
    "tetrahedra",
    "tetrahedrap2",
    "hexahedra",
    "hexahedraq2",
    "prisms",
    "pyramids",
];

/// Reads `Vertices`, `Triangles` and `Quadrilaterals` (and the corners of
/// `TrianglesP2` and `QuadrilateralsQ2`). References are the int64 vertex and
/// face columns `ref`, present when some reference is not 0. Other element
/// keywords are counted in `warnings`; any other keyword is skipped.
pub fn read(bytes: &[u8]) -> Result<Data> {
    let mut t = Tokens {
        b: bytes,
        at: 0,
        line: 1,
    };
    let first = t.next().ok_or_else(|| Error::format("empty medit file"))?;
    if !first.eq_ignore_ascii_case(b"MeshVersionFormatted") {
        return Err(Error::format_at(
            t.line,
            format!(
                "a medit file starts with MeshVersionFormatted, found {:?}",
                String::from_utf8_lossy(&first[..first.len().min(40)])
            ),
        ));
    }
    let version = t.int("the format version")?;
    if !(1..=4).contains(&version) {
        return Err(Error::Unsupported(format!(
            "medit version {version} is not read; versions 1 to 4 are"
        )));
    }
    let mut dim = 3;
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut vertex_ref: Vec<i64> = Vec::new();
    let mut polys = Polygons::default();
    let mut face_ref: Vec<i64> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut corners = Vec::with_capacity(4);
    while let Some(tok) = t.next() {
        if !is_keyword(tok) {
            return Err(Error::format_at(
                t.line,
                format!(
                    "expected a keyword, found {:?}",
                    String::from_utf8_lossy(tok)
                ),
            ));
        }
        let keyword = String::from_utf8_lossy(tok).to_ascii_lowercase();
        match keyword.as_str() {
            "end" => break,
            "dimension" => {
                dim = t.int("the dimension")?;
                if dim != 2 && dim != 3 {
                    return Err(Error::Unsupported(format!(
                        "medit dimension {dim} is not read; 2 and 3 are"
                    )));
                }
            }
            "vertices" => {
                let n = t.count("Vertices")?;
                verts.reserve(n.min(bytes.len() / 8));
                for _ in 0..n {
                    let mut p = [0.0; 3];
                    for x in p.iter_mut().take(dim as usize) {
                        let tok = t.need("a vertex coordinate")?;
                        *x = parse_coord(tok, t.line)?;
                    }
                    verts.push(p);
                    vertex_ref.push(t.int("a vertex reference")?);
                }
            }
            k if surface(k).is_some() => {
                let (nodes, keep) = surface(k).expect("matched");
                let n = t.count(&keyword)?;
                for _ in 0..n {
                    corners.clear();
                    for k in 0..nodes {
                        let i = t.int("a vertex index")?;
                        if i < 1 || i as u64 > verts.len() as u64 {
                            return Err(Error::format_at(
                                t.line,
                                format!(
                                    "vertex index {i} is out of range for {} vertices",
                                    verts.len()
                                ),
                            ));
                        }
                        if k < keep {
                            corners.push(i as u32 - 1);
                        }
                    }
                    let r = t.int("an element reference")?;
                    face_ref.extend(std::iter::repeat_n(r, polys.push(&corners)));
                }
            }
            k => {
                let n = if t.peek_is_number() {
                    t.count(&keyword)?
                } else {
                    0
                };
                while t.peek_is_number() {
                    t.next();
                }
                if SKIPPED_ELEMENTS.contains(&k) && n > 0 {
                    skipped.push(format!("{n} {}", String::from_utf8_lossy(tok)));
                }
            }
        }
    }
    let mut data = Data::default();
    if !skipped.is_empty() {
        data.warnings.push(format!(
            "skipped {}; the mesh holds triangles and quadrilaterals",
            skipped.join(", ")
        ));
    }
    let (tris, polygon) = polys.finish();
    let mut ft = Table::new(tris.len());
    if face_ref.iter().any(|&r| r != 0) {
        ft = ft.with_column("ref", Column::i64(face_ref))?;
    }
    if let Some(c) = polygon {
        ft = ft.with_column("polygon", c)?;
    }
    let mut vt = Table::new(verts.len());
    if vertex_ref.iter().any(|&r| r != 0) {
        vt = vt.with_column("ref", Column::i64(vertex_ref))?;
    }
    data.mesh = Some(Mesh::new(verts, tris)?.with_attributes(vt, ft)?);
    Ok(data)
}

/// The column `ref` of `t` as 32-bit references; columns other than
/// `ref` and `allowed` are refused or skipped.
fn refs(t: &Table, kind: &str, allowed: &[&str], opts: &WriteOptions) -> Result<Option<Vec<i64>>> {
    let mut out = None;
    for (name, c) in t.names().iter().zip(t.columns()) {
        if allowed.contains(&name.as_str()) {
            continue;
        }
        let usable = match &c.data {
            ColumnData::Int64(v) if name == "ref" && c.null_count() == 0 => {
                v.iter().all(|&r| i32::try_from(r).is_ok()).then_some(v)
            }
            _ => None,
        };
        match usable {
            Some(v) => out = Some(v.clone()),
            None if opts.skip_unsupported_columns => {}
            None => {
                return Err(Error::Unsupported(format!(
                    "medit stores only an int64 {kind} column \"ref\" without nulls within \
                     32 bits, not {kind} column {name:?} ({}); set skip_unsupported_columns \
                     to drop it",
                    c.type_name()
                )));
            }
        }
    }
    Ok(out)
}

/// `MeshVersionFormatted 2` (double precision), dimension 3. Polygons of
/// four corners are `Quadrilaterals`, longer ones their triangles; every
/// `Triangles` entry comes before every `Quadrilaterals` entry. The int64
/// vertex and face columns `ref` are the references, else 0.
pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    if data.polylines.is_some() || data.points.is_some() || data.grid.is_some() {
        return Err(Error::Unsupported(
            "medit stores only a mesh, not polylines, points or a grid".into(),
        ));
    }
    let empty = Mesh::empty();
    let m = data.mesh.as_ref().unwrap_or(&empty);
    let vertex_ref = refs(m.vertex_attributes(), "vertex", &[], opts)?;
    let face_ref = refs(m.face_attributes(), "face", &["polygon"], opts)?;
    let tris = m.triangles();
    let (mut triangles, mut quads): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    for g in polygon_groups(m)? {
        if g.len() == 2 {
            quads.push(g.start);
        } else {
            triangles.extend(g);
        }
    }
    let r = |f: usize| face_ref.as_ref().map_or(0, |v| v[f]);
    let mut out = Vec::with_capacity(m.n_vertices() * 48 + tris.len() * 24 + 64);
    write!(
        out,
        "MeshVersionFormatted 2\n\nDimension 3\n\nVertices\n{}\n",
        m.n_vertices()
    )?;
    for (i, p) in m.vertices().iter().enumerate() {
        for &x in p {
            push_f64(&mut out, x)?;
            out.push(b' ');
        }
        writeln!(out, "{}", vertex_ref.as_ref().map_or(0, |v| v[i]))?;
    }
    if !triangles.is_empty() {
        write!(out, "\nTriangles\n{}\n", triangles.len())?;
        for &f in &triangles {
            let [a, b, c] = tris[f];
            writeln!(out, "{} {} {} {}", a + 1, b + 1, c + 1, r(f))?;
        }
    }
    if !quads.is_empty() {
        write!(out, "\nQuadrilaterals\n{}\n", quads.len())?;
        for &f in &quads {
            let ([a, b, c], d) = (tris[f], tris[f + 1][2]);
            writeln!(out, "{} {} {} {} {}", a + 1, b + 1, c + 1, d + 1, r(f))?;
        }
    }
    out.extend_from_slice(b"\nEnd\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(m: Mesh) -> Data {
        Data {
            mesh: Some(m),
            ..Data::default()
        }
    }

    #[test]
    fn round_trip_keeps_references_and_quadrilaterals() {
        let m = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.1],
                [1.0, 1.0, 1e-9],
                [0.0, 1.0, 0.0],
                [2.0, 0.5, -3.25],
            ],
            vec![[1, 4, 2], [0, 1, 2], [0, 2, 3]],
        )
        .unwrap()
        .with_face_column("ref", Column::i64(vec![3, 7, 7]))
        .unwrap()
        .with_face_column("polygon", Column::i64(vec![0, 1, 1]))
        .unwrap()
        .with_vertex_column("ref", Column::i64(vec![0, 1, 0, -2, 0]))
        .unwrap();
        let bytes = write(&data(m.clone()), &WriteOptions::default()).unwrap();
        let back = read(&bytes).unwrap();
        assert!(back.warnings.is_empty());
        assert_eq!(back.mesh.unwrap(), m);
    }

    #[test]
    fn two_dimensional_files_comments_and_skipped_keywords() {
        let text = "# from a mesher\nMeshVersionFormatted 1\nDimension\n2\n\
            Vertices\n4\n0 0 1\n1 0 1\n1 1 2\n0 1 2\n\
            Edges 2\n1 2 5\n2 3 5\nCorners 2 1 3\nTriangles 1\n1 2 3 0\n\
            Quadrilaterals 1 # one\n1 2 3 4 9\nTetrahedra\n1\n1 2 3 4 0\nEnd\n";
        let d = read(text.as_bytes()).unwrap();
        assert_eq!(
            d.warnings,
            ["skipped 2 Edges, 1 Tetrahedra; the mesh holds triangles and quadrilaterals"]
        );
        let m = d.mesh.unwrap();
        assert_eq!(m.vertices()[2], [1.0, 1.0, 0.0]);
        assert_eq!(m.triangles(), &[[0, 1, 2], [0, 1, 2], [0, 2, 3]]);
        let ft = m.face_attributes();
        assert_eq!(
            ft.column("ref").unwrap().data,
            ColumnData::Int64(vec![0, 9, 9])
        );
        assert_eq!(
            ft.column("polygon").unwrap().data,
            ColumnData::Int64(vec![0, 1, 1])
        );
        let vr = &m.vertex_attributes().column("ref").unwrap().data;
        assert_eq!(*vr, ColumnData::Int64(vec![1, 1, 2, 2]));
    }

    #[test]
    fn other_columns_are_refused_unless_skipped() {
        let m = Mesh::new(
            vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap()
        .with_face_column("grade", Column::f64(vec![1.0]))
        .unwrap();
        let e = write(&data(m.clone()), &WriteOptions::default()).unwrap_err();
        assert!(
            matches!(e, Error::Unsupported(ref s) if s.contains("grade")),
            "{e}"
        );
        let skip = WriteOptions {
            skip_unsupported_columns: true,
            ..WriteOptions::default()
        };
        let back = read(&write(&data(m.clone()), &skip).unwrap()).unwrap();
        assert_eq!(back.mesh.unwrap().face_attributes().num_columns(), 0);
        let wide = m
            .with_face_column("ref", Column::i64(vec![1 << 40]))
            .unwrap();
        assert!(write(&data(wide), &skip).is_ok());
    }

    #[test]
    fn damaged_files_name_their_line() {
        let e = read(b"Vertices 0\n").unwrap_err().to_string();
        assert!(e.contains("starts with MeshVersionFormatted"), "{e}");
        let e = read(b"MeshVersionFormatted 9\n").unwrap_err();
        assert!(matches!(e, Error::Unsupported(_)), "{e}");
        let text = "MeshVersionFormatted 2\nDimension 3\nVertices\n2\n0 0 0 0\n1 0 0 0\nTriangles\n1\n1 2 3 0\n";
        let e = read(text.as_bytes()).unwrap_err().to_string();
        assert_eq!(e, "line 9: vertex index 3 is out of range for 2 vertices");
        let e = read(b"MeshVersionFormatted 2\nDimension 3\nVertices\n2\n0 0 0 0\n1 0")
            .unwrap_err()
            .to_string();
        assert_eq!(e, "line 6: file ends before a vertex coordinate");
        let e = read(b"MeshVersionFormatted 2\nVertices\n1\n0 nan 0 0\n").unwrap_err();
        assert!(matches!(e, Error::Format { line: Some(4), .. }), "{e}");
    }

    #[test]
    fn an_empty_mesh_round_trips() {
        let back = read(&write(&data(Mesh::empty()), &WriteOptions::default()).unwrap()).unwrap();
        assert_eq!(back.mesh.unwrap(), Mesh::empty());
    }
}
