//! Medit ASCII `.mesh` (the INRIA libMeshb keywords).

use wireframes_core::{Column, ColumnData, Error, Mesh, Result, Table};

use crate::common::{
    PolygonFan, SKIP_HINT, Scanner, fmt_at, has_polygon_column, lossy, mesh_only_ref,
    par_format_into, parse_coord_lazy, parse_i64_lazy, polygon_groups, push_i64, push_u32,
    push_usize, push_xyz, unsup,
};
use crate::{Data, DataRef, WriteOptions};

struct Tokens<'a>(Scanner<'a>);

impl<'a> Tokens<'a> {
    #[inline]
    fn next(&mut self) -> Option<&'a [u8]> {
        self.0.next_token_skip_hash()
    }

    #[inline]
    fn need(&mut self, what: &str) -> Result<&'a [u8]> {
        self.next()
            .ok_or_else(|| fmt_at!(self.0.line(), "file ends before {what}"))
    }

    #[inline]
    fn int(&mut self, what: &str) -> Result<i64> {
        let t = self.need(what)?;
        parse_i64_lazy(t, || self.0.line())
    }

    #[inline]
    fn count(&mut self, keyword: &str) -> Result<usize> {
        let n = self.int(&format!("the {keyword} count"))?;
        usize::try_from(n).map_err(|_| fmt_at!(self.0.line(), "{keyword} count {n} is negative"))
    }
}

#[inline]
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
    let mut t = Tokens(Scanner::new(bytes));
    let first = t.next().ok_or_else(|| Error::format("empty medit file"))?;
    if !first.eq_ignore_ascii_case(b"MeshVersionFormatted") {
        return Err(fmt_at!(
            t.0.line(),
            "a medit file starts with MeshVersionFormatted, found {:?}",
            lossy(&first[..first.len().min(40)])
        ));
    }
    let version = t.int("the format version")?;
    if !(1..=4).contains(&version) {
        return Err(unsup!(
            "medit version {version} is not read; versions 1 to 4 are"
        ));
    }
    let (mut dim, mut verts) = (3, Vec::new());
    let mut vertex_ref: Option<Vec<i64>> = None;
    let mut polys = PolygonFan::default();
    let mut face_ref: Option<Vec<i64>> = None;
    let mut skipped = Vec::new();
    let mut pending: Option<&[u8]> = None;

    while let Some(tok) = pending.take().or_else(|| t.next()) {
        if !is_keyword(tok) {
            return Err(fmt_at!(
                t.0.line(),
                "expected a keyword, found {:?}",
                lossy(tok)
            ));
        }
        let keyword = lossy(tok).to_ascii_lowercase();
        match keyword.as_str() {
            "end" => break,
            "dimension" => {
                dim = t.int("the dimension")?;
                if dim != 2 && dim != 3 {
                    return Err(unsup!("medit dimension {dim} is not read; 2 and 3 are"));
                }
            }
            "vertices" => {
                let n = t.count("Vertices")?;
                let cap = n.min(bytes.len() / 8);
                verts.reserve(cap);
                if let Some(vr) = &mut vertex_ref {
                    vr.reserve(cap);
                }
                for _ in 0..n {
                    let mut p = [0.0; 3];
                    for x in p.iter_mut().take(dim as usize) {
                        let tok = t.need("a vertex coordinate")?;
                        *x = parse_coord_lazy(tok, || t.0.line())?;
                    }
                    verts.push(p);
                    let r = t.int("a vertex reference")?;
                    if let Some(vr) = &mut vertex_ref {
                        vr.push(r);
                    } else if r != 0 {
                        let mut vr = vec![0i64; verts.len() - 1];
                        vr.reserve(n.saturating_sub(verts.len()).min(bytes.len() / 8));
                        vr.push(r);
                        vertex_ref = Some(vr);
                    }
                }
            }
            k => {
                if let Some((nodes, keep)) = surface(k) {
                    let n = t.count(&keyword)?;
                    let cap = n.min(bytes.len() / 8);
                    polys.tris.reserve(cap);
                    if let Some(fr) = &mut face_ref {
                        fr.reserve(cap);
                    }
                    let nv = verts.len() as u64;
                    let mut corners = [0u32; 4];
                    for _ in 0..n {
                        for idx in 0..nodes {
                            let i = t.int("a vertex index")?;
                            if i < 1 || i as u64 > nv {
                                return Err(fmt_at!(
                                    t.0.line(),
                                    "vertex index {i} is out of range for {} vertices",
                                    verts.len()
                                ));
                            }
                            if idx < keep {
                                corners[idx] = i as u32 - 1;
                            }
                        }
                        let r = t.int("an element reference")?;
                        let added = polys.push(&corners[..keep], 0);
                        if let Some(fr) = &mut face_ref {
                            fr.extend(std::iter::repeat_n(r, added));
                        } else if r != 0 && added > 0 {
                            let prev = polys.tris.len() - added;
                            let mut fr = vec![0i64; prev];
                            fr.reserve(cap);
                            fr.extend(std::iter::repeat_n(r, added));
                            face_ref = Some(fr);
                        }
                    }
                } else {
                    // Single-pass skip of unknown section tokens until next keyword.
                    let mut n = 0usize;
                    if let Some(first_val) = t.next() {
                        if is_keyword(first_val) {
                            pending = Some(first_val);
                        } else {
                            let parsed = parse_i64_lazy(first_val, || t.0.line())?;
                            n = usize::try_from(parsed).map_err(|_| {
                                fmt_at!(t.0.line(), "{keyword} count {parsed} is negative")
                            })?;
                            while let Some(next_tok) = t.next() {
                                if is_keyword(next_tok) {
                                    pending = Some(next_tok);
                                    break;
                                }
                            }
                        }
                    }
                    if SKIPPED_ELEMENTS.contains(&k) && n > 0 {
                        skipped.push(format!("{n} {}", lossy(tok)));
                    }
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
    let mut ft = Table::new(polys.tris.len());
    if let Some(fr) = face_ref {
        ft = ft.with_column("ref", Column::i64(fr))?;
    }
    let mut vt = Table::new(verts.len());
    if let Some(vr) = vertex_ref {
        vt = vt.with_column("ref", Column::i64(vr))?;
    }
    data.mesh = Some(polys.into_mesh(verts, vt, ft)?);
    Ok(data)
}

/// Borrowed `ref` column of `t` as 32-bit references; columns other than
/// `ref` and `allowed` are refused or skipped.
fn refs<'a>(
    t: &'a Table,
    kind: &str,
    allowed: &[&str],
    opts: &WriteOptions,
) -> Result<Option<&'a [i64]>> {
    let mut out = None;
    for (name, c) in t.names().iter().zip(t.columns()) {
        if allowed.contains(&name.as_str()) {
            continue;
        }
        match &c.data {
            ColumnData::Int64(v)
                if name == "ref"
                    && c.null_count() == 0
                    && v.iter().all(|&r| i32::try_from(r).is_ok()) =>
            {
                out = Some(v.as_slice());
            }
            _ if opts.skip_unsupported_columns => {}
            _ => {
                return Err(unsup!(
                    "medit stores only an int64 {kind} column \"ref\" without nulls within \
                     32 bits, not {kind} column {name:?} ({}){SKIP_HINT}",
                    c.type_name()
                ));
            }
        }
    }
    Ok(out)
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    write_ref(data.as_ref(), opts)
}

/// `MeshVersionFormatted 2` (double precision), dimension 3. Polygons of
/// four corners are `Quadrilaterals`, longer ones their triangles; every
/// `Triangles` entry comes before every `Quadrilaterals` entry. The int64
/// vertex and face columns `ref` are the references, else 0.
pub(crate) fn write_ref(data: DataRef<'_>, opts: &WriteOptions) -> Result<Vec<u8>> {
    let m = mesh_only_ref(data, "medit")?;
    let m: &Mesh = &m;
    let vertex_ref = refs(m.vertex_attributes(), "vertex", &[], opts)?;
    let face_ref = refs(m.face_attributes(), "face", &["polygon"], opts)?;
    let verts = m.vertices();
    let tris = m.triangles();
    let has_poly = has_polygon_column(m)?;

    let mut out = Vec::with_capacity(verts.len() * 48 + tris.len() * 24 + 64);
    out.extend_from_slice(b"MeshVersionFormatted 2\n\nDimension 3\n\nVertices\n");
    push_usize(&mut out, verts.len());
    out.push(b'\n');
    par_format_into(&mut out, verts.len(), 2048, 48, |buf, range| {
        for i in range {
            push_xyz(buf, &verts[i]);
            buf.push(b' ');
            push_i64(buf, vertex_ref.map_or(0, |v| v[i]));
            buf.push(b'\n');
        }
    });

    if !has_poly {
        if !tris.is_empty() {
            out.extend_from_slice(b"\nTriangles\n");
            push_usize(&mut out, tris.len());
            out.push(b'\n');
            par_format_into(&mut out, tris.len(), 4096, 24, |buf, range| {
                for f in range {
                    let [a, b, c] = tris[f];
                    push_u32(buf, a + 1);
                    buf.push(b' ');
                    push_u32(buf, b + 1);
                    buf.push(b' ');
                    push_u32(buf, c + 1);
                    buf.push(b' ');
                    push_i64(buf, face_ref.map_or(0, |v| v[f]));
                    buf.push(b'\n');
                }
            });
        }
        out.extend_from_slice(b"\nEnd\n");
        return Ok(out);
    }

    let (mut triangles, mut quads) = (Vec::new(), Vec::new());
    for g in polygon_groups(m)? {
        if g.len() == 2 {
            quads.push(g.start);
        } else {
            triangles.extend(g);
        }
    }
    if !triangles.is_empty() {
        out.extend_from_slice(b"\nTriangles\n");
        push_usize(&mut out, triangles.len());
        out.push(b'\n');
        par_format_into(&mut out, triangles.len(), 4096, 24, |buf, range| {
            for &f in &triangles[range] {
                let [a, b, c] = tris[f];
                push_u32(buf, a + 1);
                buf.push(b' ');
                push_u32(buf, b + 1);
                buf.push(b' ');
                push_u32(buf, c + 1);
                buf.push(b' ');
                push_i64(buf, face_ref.map_or(0, |v| v[f]));
                buf.push(b'\n');
            }
        });
    }
    if !quads.is_empty() {
        out.extend_from_slice(b"\nQuadrilaterals\n");
        push_usize(&mut out, quads.len());
        out.push(b'\n');
        par_format_into(&mut out, quads.len(), 4096, 30, |buf, range| {
            for &f in &quads[range] {
                let ([a, b, c], d) = (tris[f], tris[f + 1][2]);
                push_u32(buf, a + 1);
                buf.push(b' ');
                push_u32(buf, b + 1);
                buf.push(b' ');
                push_u32(buf, c + 1);
                buf.push(b' ');
                push_u32(buf, d + 1);
                buf.push(b' ');
                push_i64(buf, face_ref.map_or(0, |v| v[f]));
                buf.push(b'\n');
            }
        });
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
