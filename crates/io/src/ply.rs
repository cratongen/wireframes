use std::io::Write;

use wireframes_core::{Column, ColumnData, Error, Mesh, Result, Table};

use crate::common::{
    F64_EXACT_INT, FromBytes, Num, PolygonFan, SKIP_HINT, Scanner, Ty, as_str, fits_exact_f64,
    fmt_at, fmt_err, is_valid_ply_name, lossy, mesh_only, parse_int_lenient, polygon_corners,
    polygon_groups, push_xyz, tokens, unsup, unsupported_column, valid_mask,
};
use crate::{Data, WriteOptions};

fn ply_ty(t: &[u8], line: u64) -> Result<Ty> {
    Ok(match t {
        b"char" | b"int8" => Ty::I8,
        b"uchar" | b"uint8" => Ty::U8,
        b"short" | b"int16" => Ty::I16,
        b"ushort" | b"uint16" => Ty::U16,
        b"int" | b"int32" => Ty::I32,
        b"uint" | b"uint32" => Ty::U32,
        b"float" | b"float32" => Ty::F32,
        b"double" | b"float64" => Ty::F64,
        b"int64" | b"uint64" | b"long" | b"ulong" => {
            return Err(unsup!("ply property type {} is not supported", as_str(t)));
        }
        _ => return Err(fmt_at!(line, "unknown ply type {:?}", lossy(t))),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Scalar(Ty),
    List(Ty, Ty),
}

struct Element {
    name: String,
    count: usize,
    props: Vec<(String, Kind)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Enc {
    Ascii,
    Le,
    Be,
}

struct Body<'a> {
    s: Scanner<'a>,
    enc: Enc,
}

impl<'a> Body<'a> {
    fn err(&self, msg: impl Into<String>) -> Error {
        match self.enc {
            Enc::Ascii => Error::format_at(self.s.line, msg),
            _ => fmt_err!("{} (at byte {})", msg.into(), self.s.pos),
        }
    }

    fn token(&mut self) -> Result<&'a [u8]> {
        self.s
            .next_token()
            .ok_or_else(|| self.err("unexpected end of data"))
    }

    fn num(&mut self, t: Ty) -> Result<Num> {
        if self.enc == Enc::Ascii {
            let tok = self.token()?;
            let s = as_str(tok);
            return if t.is_float() {
                s.parse::<f64>()
                    .map(Num::F)
                    .map_err(|_| self.err(format!("expected a number, found {:?}", lossy(tok))))
            } else {
                parse_int_lenient(s)
                    .map(Num::I)
                    .ok_or_else(|| self.err(format!("expected an integer, found {:?}", lossy(tok))))
            };
        }
        t.read_one(&mut self.s, self.enc == Enc::Be)
            .ok_or_else(|| self.err("unexpected end of data"))
    }

    fn int(&mut self, t: Ty) -> Result<i64> {
        match self.num(t)? {
            Num::I(i) => Ok(i),
            Num::F(_) => unreachable!("header admits only integer types here"),
        }
    }

    fn count(&mut self, t: Ty, item: Ty) -> Result<usize> {
        let n = self.int(t)?;
        let n = usize::try_from(n).map_err(|_| self.err(format!("list length {n} is negative")))?;
        if self.enc != Enc::Ascii && n.saturating_mul(item.size()) > self.s.b.len() - self.s.pos {
            return Err(self.err(format!("list of {n} items runs past the end of data")));
        }
        Ok(n)
    }

    fn skip(&mut self, kind: Kind) -> Result<()> {
        match kind {
            Kind::Scalar(t) => {
                self.num(t)?;
            }
            Kind::List(c, t) => {
                let n = self.count(c, t)?;
                if self.enc == Enc::Ascii {
                    for _ in 0..n {
                        self.token()?;
                    }
                } else {
                    self.s.pos += n * t.size();
                }
            }
        }
        Ok(())
    }
}

struct Header {
    enc: Enc,
    elements: Vec<Element>,
    body: usize,
    lines: u64,
}

fn header(r: &[u8]) -> Result<Header> {
    let (mut pos, mut no, mut enc) = (0, 0u64, None);
    let mut elements: Vec<Element> = Vec::new();
    loop {
        let Some(len) = r[pos..].iter().position(|&b| b == b'\n') else {
            return Err(Error::format("ply header has no end_header line"));
        };
        let line = &r[pos..pos + len];
        pos += len + 1;
        no += 1;
        let mut t = tokens(line);
        let kw = t.next().unwrap_or_default();
        if no == 1 {
            if kw != b"ply" {
                return Err(Error::format_at(
                    1,
                    "not a ply file: first line must be \"ply\"",
                ));
            }
            continue;
        }
        match kw {
            b"format" => {
                enc = Some(match t.next().unwrap_or_default() {
                    b"ascii" => Enc::Ascii,
                    b"binary_little_endian" => Enc::Le,
                    b"binary_big_endian" => Enc::Be,
                    f => return Err(fmt_at!(no, "unknown ply format {:?}", lossy(f))),
                });
            }
            b"element" => {
                let name = t
                    .next()
                    .ok_or_else(|| Error::format_at(no, "element needs a name"))?;
                let count = t
                    .next()
                    .and_then(|c| as_str(c).parse::<usize>().ok())
                    .ok_or_else(|| Error::format_at(no, "element needs a non-negative count"))?;
                elements.push(Element {
                    name: lossy(name).into_owned(),
                    count,
                    props: Vec::new(),
                });
            }
            b"property" => {
                let el = elements
                    .last_mut()
                    .ok_or_else(|| Error::format_at(no, "property before any element"))?;
                let first = t
                    .next()
                    .ok_or_else(|| Error::format_at(no, "property needs a type"))?;
                let kind = if first == b"list" {
                    let c = ply_ty(t.next().unwrap_or_default(), no)?;
                    let i = ply_ty(t.next().unwrap_or_default(), no)?;
                    if c.is_float() {
                        return Err(Error::format_at(no, "list count type must be an integer"));
                    }
                    Kind::List(c, i)
                } else {
                    Kind::Scalar(ply_ty(first, no)?)
                };
                let name = t
                    .next()
                    .ok_or_else(|| Error::format_at(no, "property needs a name"))?;
                el.props.push((lossy(name).into_owned(), kind));
            }
            b"end_header" => break,
            b"comment" | b"obj_info" | b"" => {}
            _ => return Err(fmt_at!(no, "unknown ply header line {:?}", lossy(kw))),
        }
    }
    let enc = enc.ok_or_else(|| Error::format("ply header has no format line"))?;
    Ok(Header {
        enc,
        elements,
        body: pos,
        lines: no,
    })
}

enum Buf {
    F(Vec<f64>),
    I(Vec<i64>),
}

impl Buf {
    fn new(t: Ty) -> Buf {
        if t.is_float() {
            Buf::F(Vec::new())
        } else {
            Buf::I(Vec::new())
        }
    }

    fn push(&mut self, v: Num, times: usize) {
        match (self, v) {
            (Buf::F(b), v) => b.extend(std::iter::repeat_n(v.f64(), times)),
            (Buf::I(b), Num::I(i)) => b.extend(std::iter::repeat_n(i, times)),
            (Buf::I(_), Num::F(_)) => unreachable!("integer property decoded as float"),
        }
    }

    fn column(self) -> Result<Column> {
        match self {
            Buf::I(v) => Ok(Column::i64(v)),
            Buf::F(v) => {
                let valid = v.iter().map(|x| !x.is_nan()).collect();
                Column::f64(v).with_valid(valid)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Target {
    Coord(usize),
    Attr(usize),
    Indices,
    Skip,
}

fn table(rows: usize, bufs: Vec<(String, Buf)>) -> Result<Table> {
    bufs.into_iter().try_fold(Table::new(rows), |t, (name, b)| {
        t.with_column(&name, b.column()?)
    })
}

pub fn read(r: &[u8]) -> Result<Data> {
    let h = header(r)?;
    let mut b = Body {
        s: Scanner::at(r, h.body, h.lines + 1),
        enc: h.enc,
    };
    let mut data = Data::default();
    let mut verts: Option<Vec<[f64; 3]>> = None;
    let (mut vbufs, mut fbufs) = (Vec::new(), Vec::new());
    let mut polys = PolygonFan::default();
    let (mut face_rows, mut n_face_tris) = (Vec::new(), 0usize);
    let (mut saw_strips, mut saw_face) = (false, false);
    let (mut corners, mut rec, mut skipped_lists) = (Vec::new(), Vec::new(), Vec::new());

    for el in &h.elements {
        let role = match el.name.as_str() {
            "vertex" => 0,
            "face" => 1,
            "tristrips" => 2,
            _ => 3,
        };
        if (role == 0 && verts.is_some()) || (role == 1 && saw_face) {
            return Err(fmt_err!("duplicate ply element {:?}", el.name));
        }
        let mut targets = Vec::with_capacity(el.props.len());
        let (mut have_indices, mut coords) = (false, [false; 3]);
        for (name, kind) in &el.props {
            let t = match (role, *kind) {
                (0, Kind::Scalar(_)) if matches!(name.as_str(), "x" | "y" | "z") => {
                    let a = (name.as_bytes()[0] - b'x') as usize;
                    coords[a] = true;
                    Target::Coord(a)
                }
                (0 | 1, Kind::Scalar(t)) => {
                    let bufs = if role == 0 { &mut vbufs } else { &mut fbufs };
                    bufs.push((name.clone(), Buf::new(t)));
                    Target::Attr(bufs.len() - 1)
                }
                (1 | 2, Kind::List(_, t))
                    if !have_indices
                        && matches!(name.as_str(), "vertex_indices" | "vertex_index") =>
                {
                    if t.is_float() {
                        return Err(fmt_err!("ply {} {} must hold integers", el.name, name));
                    }
                    have_indices = true;
                    Target::Indices
                }
                (0 | 1, Kind::List(..)) => {
                    skipped_lists.push(format!("{}.{name}", el.name));
                    Target::Skip
                }
                _ => Target::Skip,
            };
            targets.push(t);
        }
        if role == 0
            && let Some(a) = coords.iter().position(|c| !c)
        {
            return Err(fmt_err!(
                "ply vertex element lacks property {}",
                ["x", "y", "z"][a]
            ));
        }
        if (role == 1 || role == 2) && !have_indices {
            return Err(fmt_err!(
                "ply {} element lacks a vertex_indices list",
                el.name
            ));
        }
        saw_face |= role == 1;
        if el.props.is_empty() {
            continue;
        }
        let mut vs = Vec::with_capacity(if role == 0 {
            el.count.min(b.s.b.len())
        } else {
            0
        });
        for _ in 0..el.count {
            let mut p = [0.0; 3];
            corners.clear();
            rec.clear();
            for ((_, kind), t) in el.props.iter().zip(&targets) {
                match (*t, *kind) {
                    (Target::Coord(a), Kind::Scalar(ty)) => {
                        let at = b.s.pos;
                        let x = b.num(ty)?.f64();
                        if !x.is_finite() {
                            if b.enc != Enc::Ascii {
                                b.s.pos = at;
                            }
                            return Err(b.err(format!("vertex coordinate {x} is not finite")));
                        }
                        p[a] = x;
                    }
                    (Target::Attr(i), Kind::Scalar(ty)) => {
                        let v = b.num(ty)?;
                        if role == 0 {
                            vbufs[i].1.push(v, 1);
                        } else {
                            rec.push(v);
                        }
                    }
                    (Target::Indices, Kind::List(c, ty)) => {
                        for _ in 0..b.count(c, ty)? {
                            let i = b.int(ty)?;
                            if role == 2 && i == -1 {
                                corners.push(u32::MAX);
                            } else if i < 0 || i >= u32::MAX as i64 {
                                return Err(b.err(format!("vertex index {i} is out of range")));
                            } else {
                                corners.push(i as u32);
                            }
                        }
                    }
                    (_, kind) => b.skip(kind)?,
                }
            }
            match role {
                0 => vs.push(p),
                1 => {
                    let n = polys.push(&corners, 0);
                    let start = n_face_tris as u32;
                    face_rows.extend((start..start + n as u32).map(Some));
                    n_face_tris += n;
                    for ((_, buf), &v) in fbufs.iter_mut().zip(&rec) {
                        buf.push(v, n);
                    }
                }
                2 => {
                    saw_strips = true;
                    for strip in corners.split(|&i| i == u32::MAX) {
                        let added = polys.strip(strip, 0, true);
                        face_rows.extend(std::iter::repeat_n(None, added));
                    }
                }
                _ => {}
            }
        }
        if role == 0 {
            verts = Some(vs);
        }
    }

    if !skipped_lists.is_empty() {
        data.warnings.push(format!(
            "skipped list properties {}",
            skipped_lists.join(", ")
        ));
    }
    polys.warn_skipped(&mut data.warnings);
    let Some(verts) = verts else {
        if !polys.tris.is_empty() {
            return Err(Error::format("ply has faces but no vertex element"));
        }
        return Ok(data);
    };
    let n = verts.len();
    if let Some(&i) = polys.tris.iter().flatten().find(|&&i| i as usize >= n) {
        return Err(fmt_err!("face index {i} is out of range for {n} vertices"));
    }
    let (tris, polygon) = polys.finish();
    let vt = table(n, vbufs)?;
    let mut ft = table(n_face_tris, fbufs)?;
    if saw_strips {
        ft = ft.take_or_null(&face_rows);
    }
    let mut mesh = Mesh::new(verts, tris)?.with_attributes(vt, ft)?;
    match mesh.face_attributes().column("polygon") {
        Some(c) => {
            if let Some(ids) = integral(c) {
                mesh = mesh.with_face_column("polygon", ids)?;
            }
        }
        None => {
            if let Some(c) = polygon {
                mesh = mesh.with_face_column("polygon", c)?;
            }
        }
    }
    data.mesh = Some(mesh);
    Ok(data)
}

/// A float column whose valid values are all integers that `f64` holds exactly,
/// as Int64; the writer stores an Int64 `polygon` column with nulls as double.
fn integral(c: &Column) -> Option<Column> {
    let ColumnData::Float64(v) = &c.data else {
        return None;
    };
    let ok = (0..v.len())
        .all(|i| !c.is_valid(i) || (v[i].fract() == 0.0 && v[i].abs() <= F64_EXACT_INT as f64));
    if !ok {
        return None;
    }
    let ids = v
        .iter()
        .map(|&x| if x.is_nan() { 0 } else { x as i64 })
        .collect();
    Column::i64(ids).with_valid(valid_mask(c)).ok()
}

enum Out<'a> {
    Double(&'a Column),
    Int(&'a [i64]),
    UChar(&'a Column),
}

impl Out<'_> {
    fn ty(&self) -> &'static str {
        match self {
            Out::Double(_) => "double",
            Out::Int(_) => "int",
            Out::UChar(_) => "uchar",
        }
    }

    fn write(&self, out: &mut Vec<u8>, row: usize, ascii: bool) -> Result<()> {
        match self {
            Out::Double(c) => {
                let x = if !c.is_valid(row) {
                    f64::NAN
                } else {
                    match &c.data {
                        ColumnData::Float64(v) => v[row],
                        ColumnData::Int64(v) => v[row] as f64,
                        _ => unreachable!("planned as double"),
                    }
                };
                if ascii {
                    write!(out, "{x:?}")?;
                } else {
                    x.push_le(out);
                }
            }
            Out::Int(v) => {
                let x = v[row] as i32;
                if ascii {
                    write!(out, "{x}")?;
                } else {
                    x.push_le(out);
                }
            }
            Out::UChar(c) => {
                let ColumnData::Bool(v) = &c.data else {
                    unreachable!("planned as uchar")
                };
                let x = u8::from(c.is_valid(row) && v[row]);
                if ascii {
                    write!(out, "{x}")?;
                } else {
                    out.push(x);
                }
            }
        }
        Ok(())
    }
}

fn plan<'a>(
    t: &'a Table,
    reserved: &[&str],
    kind: &str,
    opts: &WriteOptions,
) -> Result<Vec<(&'a str, Out<'a>)>> {
    let mut out = Vec::new();
    for (name, c) in t.names().iter().zip(t.columns()) {
        if !is_valid_ply_name(name, reserved) {
            unsupported_column("ply", kind, name, SKIP_HINT, opts)?;
            continue;
        }
        let o = match &c.data {
            ColumnData::Float64(_) => Out::Double(c),
            ColumnData::Int64(v)
                if c.valid.is_none() && v.iter().all(|&x| i32::try_from(x).is_ok()) =>
            {
                Out::Int(v)
            }
            ColumnData::Int64(v) if fits_exact_f64(c, v) => Out::Double(c),
            ColumnData::Int64(_) => {
                unsupported_column(
                    "ply",
                    kind,
                    name,
                    &format!(
                        ": it has nulls or values outside int32, and values beyond 2^53 do not fit a double exactly{SKIP_HINT}"
                    ),
                    opts,
                )?;
                continue;
            }
            ColumnData::Bool(_) => Out::UChar(c),
            ColumnData::Utf8(_) => {
                unsupported_column("ply", kind, name, SKIP_HINT, opts)?;
                continue;
            }
        };
        out.push((name.as_str(), o));
    }
    Ok(out)
}

/// The reader numbers polygons 0, 1, ... and records them only when some polygon
/// has more than 3 corners; a `polygon` column of exactly that form is left out
/// of the file, any other is written as a face property the reader keeps.
pub(crate) fn regenerated_by_reader(m: &Mesh, groups: &[std::ops::Range<usize>]) -> bool {
    let Some(c) = m.face_attributes().column("polygon") else {
        return false;
    };
    let ColumnData::Int64(v) = &c.data else {
        return false;
    };
    c.valid.is_none()
        && m.face_attributes()
            .names()
            .last()
            .is_some_and(|n| n == "polygon")
        && groups.iter().any(|g| g.len() > 1)
        && groups
            .iter()
            .enumerate()
            .all(|(k, g)| v[g.clone()].iter().all(|&id| id == k as i64))
}

fn write_row_attrs(
    out: &mut Vec<u8>,
    cols: &[(&str, Out<'_>)],
    row: usize,
    ascii: bool,
) -> Result<()> {
    for (_, o) in cols {
        if ascii {
            out.push(b' ');
        }
        o.write(out, row, ascii)?;
    }
    if ascii {
        out.push(b'\n');
    }
    Ok(())
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    let m = mesh_only(data, "ply")?;
    if m.n_vertices() > i32::MAX as usize {
        return Err(unsup!(
            "ply indices are int; {} vertices exceed {}",
            m.n_vertices(),
            i32::MAX
        ));
    }
    let vcols = plan(m.vertex_attributes(), &["x", "y", "z"], "vertex", opts)?;
    let groups = polygon_groups(&m)?;
    let mut fcols = plan(
        m.face_attributes(),
        &["vertex_indices", "vertex_index"],
        "face",
        opts,
    )?;
    if regenerated_by_reader(&m, &groups) {
        fcols.retain(|(name, _)| *name != "polygon");
    }
    let (tris, wide, ascii) = (
        m.triangles(),
        groups.iter().any(|g| g.len() + 2 > 255),
        opts.ascii,
    );

    let mut out =
        Vec::with_capacity(256 + m.n_vertices() * (24 + 8 * vcols.len()) + groups.len() * 16);
    writeln!(
        out,
        "ply\nformat {} 1.0\ncomment wireframes\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z",
        if ascii {
            "ascii"
        } else {
            "binary_little_endian"
        },
        m.n_vertices()
    )?;
    for (name, o) in &vcols {
        writeln!(out, "property {} {name}", o.ty())?;
    }
    writeln!(
        out,
        "element face {}\nproperty list {} int vertex_indices",
        groups.len(),
        if wide { "int" } else { "uchar" }
    )?;
    for (name, o) in &fcols {
        writeln!(out, "property {} {name}", o.ty())?;
    }
    out.extend_from_slice(b"end_header\n");

    for (i, p) in m.vertices().iter().enumerate() {
        if ascii {
            push_xyz(&mut out, p)?;
        } else {
            p.iter().for_each(|&x| x.push_le(&mut out));
        }
        write_row_attrs(&mut out, &vcols, i, ascii)?;
    }
    let mut corners = Vec::new();
    for g in &groups {
        polygon_corners(tris, g, &mut corners);
        let n = corners.len();
        if ascii {
            write!(out, "{n}")?;
            for &i in &corners {
                write!(out, " {i}")?;
            }
        } else {
            if wide {
                (n as i32).push_le(&mut out);
            } else {
                out.push(n as u8);
            }
            corners.iter().for_each(|&i| (i as i32).push_le(&mut out));
        }
        write_row_attrs(&mut out, &fcols, g.start, ascii)?;
    }
    Ok(out)
}
