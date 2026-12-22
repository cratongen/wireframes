use std::io::Write;

use rayon::prelude::*;
use wireframes_core::{Column, ColumnData, Error, Mesh, Result, Table};

use crate::common::{
    F64_EXACT_INT, FromBytes, Num, PolygonFan, SKIP_HINT, Scanner, Ty, all_finite_f32,
    all_finite_f64, as_str, fits_exact_f64, fmt_at, fmt_err, has_polygon_column, is_valid_ply_name,
    lossy, mesh_only_ref, par_format_into, parse_f64_bytes, parse_int_lenient_bytes,
    parse_usize_bytes, polygon_corners, polygon_groups, push_f64, push_i64, push_u32, push_usize,
    push_xyz, tokens, unsup, unsupported_column, valid_mask,
};
use crate::{Data, DataRef, WriteOptions};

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
            Enc::Ascii => Error::format_at(self.s.line(), msg),
            _ => fmt_err!("{} (at byte {})", msg.into(), self.s.pos),
        }
    }

    #[inline]
    fn token(&mut self) -> Result<&'a [u8]> {
        self.s
            .next_token()
            .ok_or_else(|| self.err("unexpected end of data"))
    }

    #[inline]
    fn num(&mut self, t: Ty) -> Result<Num> {
        if self.enc == Enc::Ascii {
            let tok = self.token()?;
            return if t.is_float() {
                parse_f64_bytes(tok)
                    .map(Num::F)
                    .ok_or_else(|| self.err(format!("expected a number, found {:?}", lossy(tok))))
            } else {
                parse_int_lenient_bytes(tok)
                    .map(Num::I)
                    .ok_or_else(|| self.err(format!("expected an integer, found {:?}", lossy(tok))))
            };
        }
        t.read_one(&mut self.s, self.enc == Enc::Be)
            .ok_or_else(|| self.err("unexpected end of data"))
    }

    #[inline]
    fn int(&mut self, t: Ty) -> Result<i64> {
        match self.num(t)? {
            Num::I(i) => Ok(i),
            Num::F(_) => unreachable!("header admits only integer types here"),
        }
    }

    #[inline]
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
        let Some(len) = crate::common::find_byte(&r[pos..], b'\n') else {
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
                    .and_then(parse_usize_bytes)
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
    fn with_capacity(t: Ty, cap: usize) -> Buf {
        if t.is_float() {
            Buf::F(Vec::with_capacity(cap))
        } else {
            Buf::I(Vec::with_capacity(cap))
        }
    }

    #[inline]
    fn push(&mut self, v: Num, times: usize) {
        match (self, v) {
            (Buf::F(b), v) => {
                if times == 1 {
                    b.push(v.f64());
                } else {
                    b.extend(std::iter::repeat_n(v.f64(), times));
                }
            }
            (Buf::I(b), Num::I(i)) => {
                if times == 1 {
                    b.push(i);
                } else {
                    b.extend(std::iter::repeat_n(i, times));
                }
            }
            (Buf::I(_), Num::F(_)) => unreachable!("integer property decoded as float"),
        }
    }

    fn column(self) -> Result<Column> {
        match self {
            Buf::I(v) => Ok(Column::i64(v)),
            Buf::F(v) => {
                let has_nan = v.iter().any(|x| x.is_nan());
                if !has_nan {
                    Ok(Column::f64(v))
                } else {
                    let valid = v.iter().map(|x| !x.is_nan()).collect();
                    Column::f64(v).with_valid(valid)
                }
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

fn try_read_le_vertices_f64(b: &mut Body<'_>, count: usize) -> Result<Option<Vec<[f64; 3]>>> {
    let Some(need) = count.checked_mul(24) else {
        return Ok(None);
    };
    let start = b.s.pos;
    if b.s.b.len() - start < need {
        return Ok(None);
    }
    let slice = &b.s.b[start..start + need];
    let mut vs = vec![[0.0f64; 3]; count];
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `[f64; 3]` has layout identical to `[u8; 24]` with no padding on LE.
        unsafe {
            std::ptr::copy_nonoverlapping(slice.as_ptr(), vs.as_mut_ptr().cast::<u8>(), need);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (dst, c) in vs.iter_mut().zip(slice.chunks_exact(24)) {
            dst[0] = f64::from_le_bytes(c[0..8].try_into().unwrap());
            dst[1] = f64::from_le_bytes(c[8..16].try_into().unwrap());
            dst[2] = f64::from_le_bytes(c[16..24].try_into().unwrap());
        }
    }
    let flat: &[f64] = unsafe { std::slice::from_raw_parts(vs.as_ptr().cast::<f64>(), count * 3) };
    if !all_finite_f64(flat) {
        let k = flat.iter().position(|x| !x.is_finite()).unwrap();
        b.s.pos = start + k * 8;
        return Err(b.err(format!("vertex coordinate {} is not finite", flat[k])));
    }
    b.s.pos = start + need;
    Ok(Some(vs))
}

fn try_read_le_vertices_f32(b: &mut Body<'_>, count: usize) -> Result<Option<Vec<[f64; 3]>>> {
    let Some(need) = count.checked_mul(12) else {
        return Ok(None);
    };
    let start = b.s.pos;
    if b.s.b.len() - start < need {
        return Ok(None);
    }
    let slice = &b.s.b[start..start + need];
    let mut f32s = vec![0.0f32; count * 3];
    #[cfg(target_endian = "little")]
    {
        unsafe {
            std::ptr::copy_nonoverlapping(slice.as_ptr(), f32s.as_mut_ptr().cast::<u8>(), need);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (dst, c) in f32s.iter_mut().zip(slice.chunks_exact(4)) {
            *dst = f32::from_le_bytes(c.try_into().unwrap());
        }
    }
    if !all_finite_f32(&f32s) {
        let k = f32s.iter().position(|x| !x.is_finite()).unwrap();
        b.s.pos = start + k * 4;
        return Err(b.err(format!("vertex coordinate {} is not finite", f32s[k])));
    }
    let mut vs = Vec::with_capacity(count);
    for c in f32s.chunks_exact(3) {
        vs.push([c[0] as f64, c[1] as f64, c[2] as f64]);
    }
    b.s.pos = start + need;
    Ok(Some(vs))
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
    let (mut corners, mut rec, mut skipped_lists) = (Vec::with_capacity(4), Vec::new(), Vec::new());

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
        let est_cap = el.count.min(b.s.b.len().saturating_sub(b.s.pos));
        for (name, kind) in &el.props {
            let t = match (role, *kind) {
                (0, Kind::Scalar(_)) if matches!(name.as_str(), "x" | "y" | "z") => {
                    let a = (name.as_bytes()[0] - b'x') as usize;
                    coords[a] = true;
                    Target::Coord(a)
                }
                (0 | 1, Kind::Scalar(t)) => {
                    let bufs = if role == 0 { &mut vbufs } else { &mut fbufs };
                    bufs.push((name.clone(), Buf::with_capacity(t, est_cap)));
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

        // Fast path: binary little-endian standard `(x, y, z)` vertices with no extra attrs.
        if role == 0 && b.enc == Enc::Le && el.props.len() == 3 {
            let p = &el.props;
            if p[0].0 == "x" && p[1].0 == "y" && p[2].0 == "z" {
                match (p[0].1, p[1].1, p[2].1) {
                    (Kind::Scalar(Ty::F64), Kind::Scalar(Ty::F64), Kind::Scalar(Ty::F64)) => {
                        if let Some(vs) = try_read_le_vertices_f64(&mut b, el.count)? {
                            verts = Some(vs);
                            continue;
                        }
                    }
                    (Kind::Scalar(Ty::F32), Kind::Scalar(Ty::F32), Kind::Scalar(Ty::F32)) => {
                        if let Some(vs) = try_read_le_vertices_f32(&mut b, el.count)? {
                            verts = Some(vs);
                            continue;
                        }
                    }
                    _ => {}
                }
            }
        }

        // Fast path: binary little-endian `list uchar int/uint` triangle faces with no extra attrs.
        let mut start_idx = 0usize;
        if role == 1
            && b.enc == Enc::Le
            && fbufs.is_empty()
            && !saw_strips
            && el.props.len() == 1
            && let Kind::List(Ty::U8, item_ty @ (Ty::I32 | Ty::U32)) = el.props[0].1
        {
            let bytes = b.s.b;
            let mut pos = b.s.pos;
            let rem = bytes.len() - pos;
            polys.tris.reserve(el.count.min(rem / 13));
            let is_signed = item_ty == Ty::I32;
            while start_idx < el.count && pos + 13 <= bytes.len() && bytes[pos] == 3 {
                let a = u32::from_le_bytes(bytes[pos + 1..pos + 5].try_into().unwrap());
                let b_i = u32::from_le_bytes(bytes[pos + 5..pos + 9].try_into().unwrap());
                let c = u32::from_le_bytes(bytes[pos + 9..pos + 13].try_into().unwrap());
                if is_signed {
                    if ((a | b_i | c) & 0x8000_0000) != 0 {
                        break;
                    }
                } else if a == u32::MAX || b_i == u32::MAX || c == u32::MAX {
                    break;
                }
                polys.push_tri([a, b_i, c], 0);
                n_face_tris += 1;
                pos += 13;
                start_idx += 1;
            }
            b.s.pos = pos;
            if start_idx == el.count {
                continue;
            }
        }

        if role == 1 {
            polys
                .tris
                .reserve((el.count - start_idx).min(b.s.b.len().saturating_sub(b.s.pos) / 6));
        }

        let mut vs = Vec::with_capacity(if role == 0 { est_cap } else { 0 });
        for _ in start_idx..el.count {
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
                    if saw_strips {
                        let start = n_face_tris as u32;
                        face_rows.extend((start..start + n as u32).map(Some));
                    }
                    n_face_tris += n;
                    for ((_, buf), &v) in fbufs.iter_mut().zip(&rec) {
                        buf.push(v, n);
                    }
                }
                2 => {
                    if !saw_strips {
                        saw_strips = true;
                        face_rows.reserve(n_face_tris);
                        face_rows.extend((0..n_face_tris as u32).map(Some));
                    }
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

    #[inline]
    fn write_ascii(&self, out: &mut Vec<u8>, row: usize) {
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
                push_f64(out, x);
            }
            Out::Int(v) => push_i64(out, v[row] as i32 as i64),
            Out::UChar(c) => {
                let ColumnData::Bool(v) = &c.data else {
                    unreachable!("planned as uchar")
                };
                out.push(b'0' + u8::from(c.is_valid(row) && v[row]));
            }
        }
    }

    #[inline]
    fn write_bin(&self, out: &mut Vec<u8>, row: usize) {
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
                x.push_le(out);
            }
            Out::Int(v) => (v[row] as i32).push_le(out),
            Out::UChar(c) => {
                let ColumnData::Bool(v) = &c.data else {
                    unreachable!("planned as uchar")
                };
                out.push(u8::from(c.is_valid(row) && v[row]));
            }
        }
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

#[inline]
fn write_row_attrs_ascii(out: &mut Vec<u8>, cols: &[(&str, Out<'_>)], row: usize) {
    for (_, o) in cols {
        out.push(b' ');
        o.write_ascii(out, row);
    }
    out.push(b'\n');
}

#[inline]
fn write_row_attrs_bin(out: &mut Vec<u8>, cols: &[(&str, Out<'_>)], row: usize) {
    for (_, o) in cols {
        o.write_bin(out, row);
    }
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    write_ref(data.as_ref(), opts)
}

pub(crate) fn write_ref(data: DataRef<'_>, opts: &WriteOptions) -> Result<Vec<u8>> {
    let m = mesh_only_ref(data, "ply")?;
    if m.n_vertices() > i32::MAX as usize {
        return Err(unsup!(
            "ply indices are int; {} vertices exceed {}",
            m.n_vertices(),
            i32::MAX
        ));
    }
    let vcols = plan(m.vertex_attributes(), &["x", "y", "z"], "vertex", opts)?;
    let has_poly = has_polygon_column(&m)?;
    let groups = if has_poly {
        Some(polygon_groups(&m)?)
    } else {
        None
    };
    let mut fcols = plan(
        m.face_attributes(),
        &["vertex_indices", "vertex_index"],
        "face",
        opts,
    )?;
    if let Some(ref gs) = groups
        && regenerated_by_reader(&m, gs)
    {
        fcols.retain(|(name, _)| *name != "polygon");
    }
    let verts = m.vertices();
    let tris = m.triangles();
    let n_faces_out = groups.as_ref().map_or(tris.len(), Vec::len);
    let wide = groups
        .as_ref()
        .is_some_and(|gs| gs.iter().any(|g| g.len() + 2 > 255));
    let ascii = opts.ascii;

    let est_size = if ascii {
        256 + verts.len() * (44 + 12 * vcols.len()) + n_faces_out * (24 + 12 * fcols.len())
    } else {
        256 + verts.len() * (24 + 8 * vcols.len()) + n_faces_out * (13 + 8 * fcols.len())
    };
    let mut out = Vec::with_capacity(est_size);
    writeln!(
        out,
        "ply\nformat {} 1.0\ncomment wireframes\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z",
        if ascii {
            "ascii"
        } else {
            "binary_little_endian"
        },
        verts.len()
    )?;
    for (name, o) in &vcols {
        writeln!(out, "property {} {name}", o.ty())?;
    }
    writeln!(
        out,
        "element face {}\nproperty list {} int vertex_indices",
        n_faces_out,
        if wide { "int" } else { "uchar" }
    )?;
    for (name, o) in &fcols {
        writeln!(out, "property {} {name}", o.ty())?;
    }
    out.extend_from_slice(b"end_header\n");

    if !ascii {
        // Binary vertices
        if vcols.is_empty() {
            #[cfg(target_endian = "little")]
            {
                let nbytes = verts.len() * 24;
                let src =
                    unsafe { std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), nbytes) };
                out.extend_from_slice(src);
            }
            #[cfg(not(target_endian = "little"))]
            {
                for p in verts {
                    p[0].push_le(&mut out);
                    p[1].push_le(&mut out);
                    p[2].push_le(&mut out);
                }
            }
        } else {
            for (i, p) in verts.iter().enumerate() {
                p[0].push_le(&mut out);
                p[1].push_le(&mut out);
                p[2].push_le(&mut out);
                write_row_attrs_bin(&mut out, &vcols, i);
            }
        }

        // Binary faces
        if groups.is_none() && fcols.is_empty() {
            let start = out.len();
            let nbytes = tris.len() * 13;
            out.resize(start + nbytes, 0);
            let dst = &mut out[start..];
            const CHUNK: usize = 4096;
            if tris.len() >= CHUNK * 2 {
                dst.par_chunks_mut(CHUNK * 13)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        let s = ci * CHUNK;
                        let e = (s + CHUNK).min(tris.len());
                        for (slot, &[a, b, c]) in chunk.chunks_exact_mut(13).zip(&tris[s..e]) {
                            slot[0] = 3;
                            slot[1..5].copy_from_slice(&(a as i32).to_le_bytes());
                            slot[5..9].copy_from_slice(&(b as i32).to_le_bytes());
                            slot[9..13].copy_from_slice(&(c as i32).to_le_bytes());
                        }
                    });
            } else {
                for (slot, &[a, b, c]) in dst.chunks_exact_mut(13).zip(tris) {
                    slot[0] = 3;
                    slot[1..5].copy_from_slice(&(a as i32).to_le_bytes());
                    slot[5..9].copy_from_slice(&(b as i32).to_le_bytes());
                    slot[9..13].copy_from_slice(&(c as i32).to_le_bytes());
                }
            }
        } else if let Some(ref gs) = groups {
            let mut corners = Vec::with_capacity(4);
            for g in gs {
                polygon_corners(tris, g, &mut corners);
                let n = corners.len();
                if wide {
                    (n as i32).push_le(&mut out);
                } else {
                    out.push(n as u8);
                }
                for &i in &corners {
                    (i as i32).push_le(&mut out);
                }
                write_row_attrs_bin(&mut out, &fcols, g.start);
            }
        } else {
            for (f, &[a, b, c]) in tris.iter().enumerate() {
                out.push(3);
                (a as i32).push_le(&mut out);
                (b as i32).push_le(&mut out);
                (c as i32).push_le(&mut out);
                write_row_attrs_bin(&mut out, &fcols, f);
            }
        }
        return Ok(out);
    }

    // ASCII vertices
    par_format_into(
        &mut out,
        verts.len(),
        2048,
        44 + 12 * vcols.len(),
        |buf, range| {
            for i in range {
                push_xyz(buf, &verts[i]);
                write_row_attrs_ascii(buf, &vcols, i);
            }
        },
    );

    // ASCII faces
    if let Some(ref gs) = groups {
        let mut corners = Vec::with_capacity(4);
        for g in gs {
            polygon_corners(tris, g, &mut corners);
            push_usize(&mut out, corners.len());
            for &i in &corners {
                out.push(b' ');
                push_u32(&mut out, i);
            }
            write_row_attrs_ascii(&mut out, &fcols, g.start);
        }
    } else {
        par_format_into(
            &mut out,
            tris.len(),
            4096,
            24 + 12 * fcols.len(),
            |buf, range| {
                for f in range {
                    let [a, b, c] = tris[f];
                    buf.extend_from_slice(b"3 ");
                    push_u32(buf, a);
                    buf.push(b' ');
                    push_u32(buf, b);
                    buf.push(b' ');
                    push_u32(buf, c);
                    write_row_attrs_ascii(buf, &fcols, f);
                }
            },
        );
    }
    Ok(out)
}
