//! VTK XML: `.vtu` unstructured grids and `.vtp` poly data.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::io::{Read, Write as _};

use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use rayon::prelude::*;
use wireframes_core::{Error, Mesh, Result, Table};

use crate::common::{
    FromBytes, Scanner, Ty, find, find_byte, fmt_err, has_polygon_column, lossy, unsup,
};
use crate::vtk::{
    Array, ArrayRef, Cells, PolyData, Values, ValuesRef, concat_tables, data_to_poly_ref,
    flatten_ref, grid_problem, grid_to_data, mesh_polys_and_table, parse_cell_types, poly_to_data,
    to_points, unflatten,
};
use crate::{Data, DataRef, UnstructuredGrid, WriteOptions};

#[derive(Clone)]
struct Tag {
    name: String,
    attrs: Vec<(String, String)>,
    close: bool,
    empty: bool,
    start: usize,
    after: usize,
}

impl Tag {
    fn attr(&self, k: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(n, _)| n == k)
            .map(|(_, v)| v.as_str())
    }

    fn count(&self, k: &str) -> Result<usize> {
        match self.attr(k) {
            None => Ok(0),
            Some(v) => v
                .trim()
                .parse()
                .map_err(|_| fmt_err!("{} {k}={v:?} is not a count", self.name)),
        }
    }
}

fn replace_all(s: &str, pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .fold(s.to_string(), |acc, &(a, b)| acc.replace(a, b))
}

fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    replace_all(
        s,
        &[
            ("&lt;", "<"),
            ("&gt;", ">"),
            ("&quot;", "\""),
            ("&apos;", "'"),
            ("&amp;", "&"),
        ],
    )
}

fn escape(s: &str) -> Cow<'_, str> {
    if !s.bytes().any(|b| matches!(b, b'&' | b'<' | b'>' | b'"')) {
        return Cow::Borrowed(s);
    }
    Cow::Owned(replace_all(
        s,
        &[
            ("&", "&amp;"),
            ("<", "&lt;"),
            (">", "&gt;"),
            ("\"", "&quot;"),
        ],
    ))
}

/// One tag starting at `b[start] == b'<'`.
fn scan_tag(b: &[u8], start: usize) -> Result<Tag> {
    let bad = |m: &str| fmt_err!("malformed xml tag at byte {start}: {m}");
    let close = b.get(start + 1) == Some(&b'/');
    let mut s = Scanner::at(b, start + 1 + close as usize, 1);
    let take_ident = |s: &mut Scanner<'_>, stop: &[u8]| {
        let a = s.pos;
        while s.pos < b.len() && !b[s.pos].is_ascii_whitespace() && !stop.contains(&b[s.pos]) {
            s.pos += 1;
        }
        lossy(&b[a..s.pos]).into_owned()
    };
    let name = take_ident(&mut s, b">/");
    let (mut attrs, mut empty) = (Vec::new(), false);
    loop {
        s.skip_ws();
        match b.get(s.pos) {
            None => return Err(bad("unterminated")),
            Some(b'>') => {
                s.pos += 1;
                break;
            }
            Some(b'/') => {
                if b.get(s.pos + 1) != Some(&b'>') {
                    return Err(bad("stray '/'"));
                }
                empty = true;
                s.pos += 2;
                break;
            }
            _ => {}
        }
        let key = take_ident(&mut s, b"=>");
        s.skip_ws();
        if b.get(s.pos) != Some(&b'=') {
            return Err(bad("attribute without value"));
        }
        s.pos += 1;
        s.skip_ws();
        let q = *b.get(s.pos).ok_or_else(|| bad("unterminated"))?;
        if q != b'"' && q != b'\'' {
            return Err(bad("unquoted attribute"));
        }
        let vs = s.pos + 1;
        let ve = vs + find_byte(&b[vs..], q).ok_or_else(|| bad("unterminated attribute"))?;
        attrs.push((key, unescape(&lossy(&b[vs..ve]))));
        s.pos = ve + 1;
    }
    Ok(Tag {
        name,
        attrs,
        close,
        empty,
        start,
        after: s.pos,
    })
}

fn scan(b: &[u8]) -> Result<Vec<Tag>> {
    let mut tags = Vec::new();
    let mut i = 0;
    while let Some(off) = find_byte(&b[i..], b'<') {
        let start = i + off;
        let rest = &b[start..];
        let end_marker: Option<&[u8]> = if rest.starts_with(b"<?") {
            Some(b"?>")
        } else if rest.starts_with(b"<!--") {
            Some(b"-->")
        } else if rest.starts_with(b"<!") {
            Some(b">")
        } else {
            None
        };
        if let Some(end) = end_marker {
            i = find(rest, end)
                .map(|e| start + e + end.len())
                .ok_or_else(|| Error::format("unterminated xml declaration or comment"))?;
        } else {
            let t = scan_tag(b, start)?;
            i = t.after;
            tags.push(t);
        }
    }
    Ok(tags)
}

const B64_PAD: u8 = 64;
const B64_WS: u8 = 65;
const B64_BAD: u8 = 255;

const B64_LUT: [u8; 256] = {
    let mut t = [B64_BAD; 256];
    let mut i = 0usize;
    while i < 26 {
        t[(b'A' as usize) + i] = i as u8;
        t[(b'a' as usize) + i] = (i + 26) as u8;
        i += 1;
    }
    let mut d = 0usize;
    while d < 10 {
        t[(b'0' as usize) + d] = (d + 52) as u8;
        d += 1;
    }
    t[b'+' as usize] = 62;
    t[b'/' as usize] = 63;
    t[b'=' as usize] = B64_PAD;
    t[b' ' as usize] = B64_WS;
    t[b'\t' as usize] = B64_WS;
    t[b'\n' as usize] = B64_WS;
    t[b'\r' as usize] = B64_WS;
    t[0x0C] = B64_WS;
    t
};

/// Single-pass 256-byte LUT base64 decoder; handles concatenated separately-padded
/// chunks without allocating a whitespace-stripped copy.
fn b64_decode(text: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut g_val = [0u8; 4];
    let mut g_raw = [0u8; 4];
    let mut k = 0usize;
    for &c in text {
        let v = B64_LUT[c as usize];
        if v == B64_WS {
            continue;
        }
        g_val[k] = v;
        g_raw[k] = c;
        k += 1;
        if k == 4 {
            k = 0;
            let or_all = g_val[0] | g_val[1] | g_val[2] | g_val[3];
            if or_all < 64 {
                let n = ((g_val[0] as u32) << 18)
                    | ((g_val[1] as u32) << 12)
                    | ((g_val[2] as u32) << 6)
                    | (g_val[3] as u32);
                out.push((n >> 16) as u8);
                out.push((n >> 8) as u8);
                out.push(n as u8);
            } else {
                let (mut n, mut pad) = (0u32, 0usize);
                for i in 0..4 {
                    let v = match g_val[i] {
                        B64_PAD if i >= 2 => {
                            pad += 1;
                            0
                        }
                        _ if pad > 0 => return Err(Error::format("bad base64 padding")),
                        x if x < 64 => x as u32,
                        _ => return Err(fmt_err!("bad base64 byte {:#x}", g_raw[i])),
                    };
                    n = (n << 6) | v;
                }
                out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
            }
        }
    }
    if k != 0 {
        return Err(Error::format("base64 data length is not a multiple of 4"));
    }
    Ok(out)
}

struct Ctx<'a> {
    big: bool,
    header: usize,
    zlib: bool,
    appended: Option<(&'a [u8], bool)>,
    /// File byte offset of the first appended data byte, after the `_`.
    app_start: usize,
    offsets: Vec<usize>,
}

impl Ctx<'_> {
    fn header(&self, b: &[u8], i: usize) -> Result<u64> {
        let s = i
            .checked_mul(self.header)
            .and_then(|a| b.get(a..a + self.header))
            .ok_or_else(|| Error::format("binary array header ends early"))?;
        Ok(if self.header == 4 {
            u32::from_endian(s, self.big) as u64
        } else {
            u64::from_endian(s, self.big)
        })
    }

    /// The array bytes after its size header, zero-copy when uncompressed and
    /// parallel-decompressed when multi-block zlib.
    fn payload<'b>(&self, b: &'b [u8]) -> Result<Cow<'b, [u8]>> {
        let short = || Error::format("binary array data ends early");
        let size = |x: u64| usize::try_from(x).map_err(|_| short());
        if !self.zlib {
            let n = size(self.header(b, 0)?)?;
            let end = self.header.checked_add(n).ok_or_else(short)?;
            return b.get(self.header..end).map(Cow::Borrowed).ok_or_else(short);
        }
        let nb = size(self.header(b, 0)?)?;
        if nb == 0 {
            return Ok(Cow::Owned(Vec::new()));
        }
        let (bs, lbs) = (self.header(b, 1)?, self.header(b, 2)?);
        let mut pos = nb
            .checked_add(3)
            .and_then(|n| n.checked_mul(self.header))
            .filter(|&n| n <= b.len())
            .ok_or_else(short)?;
        let mut blocks = Vec::with_capacity(nb);
        for k in 0..nb {
            let cs = size(self.header(b, 3 + k)?)?;
            let end = pos.checked_add(cs).ok_or_else(short)?;
            let block = b.get(pos..end).ok_or_else(short)?;
            pos = end;
            let expect = if k == nb - 1 && lbs != 0 { lbs } else { bs };
            blocks.push((k, block, expect));
        }
        let decompress_one = |(k, block, expect): (usize, &[u8], u64)| -> Result<Vec<u8>> {
            let mut d = Vec::with_capacity((expect as usize).min(1 << 22));
            ZlibDecoder::new(block)
                .take(expect.saturating_add(1))
                .read_to_end(&mut d)
                .map_err(|e| fmt_err!("bad zlib block: {e}"))?;
            if d.len() as u64 != expect {
                return Err(fmt_err!(
                    "zlib block {k} holds {} bytes, header says {expect}",
                    d.len()
                ));
            }
            Ok(d)
        };
        if nb == 1 {
            return decompress_one(blocks[0]).map(Cow::Owned);
        }
        let parts: Vec<Vec<u8>> = blocks
            .into_par_iter()
            .map(decompress_one)
            .collect::<Result<Vec<_>>>()?;
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for p in parts {
            out.extend_from_slice(&p);
        }
        Ok(Cow::Owned(out))
    }
}

fn xml_ty(name: &str) -> Result<Ty> {
    Ok(match name {
        "Int8" | "Char" => Ty::I8,
        "UInt8" => Ty::U8,
        "Int16" => Ty::I16,
        "UInt16" => Ty::U16,
        "Int32" => Ty::I32,
        "UInt32" => Ty::U32,
        "Int64" => Ty::I64,
        "UInt64" => Ty::U64,
        "Float32" => Ty::F32,
        "Float64" => Ty::F64,
        other => return Err(fmt_err!("unknown DataArray type {other:?}")),
    })
}

fn decode_array(t: &Tag, content: &[u8], ctx: &Ctx, coords: bool) -> Result<Array> {
    let name = t.attr("Name").unwrap_or("").to_string();
    let ncomp = if t.attr("NumberOfComponents").is_some() {
        t.count("NumberOfComponents")?
    } else {
        1
    };
    let ty = xml_ty(t.attr("type").unwrap_or(""))?;
    let format = t.attr("format").unwrap_or("ascii");
    let at = match format {
        "appended" => ctx.app_start.saturating_add(t.count("offset")?),
        _ => t.after,
    };
    let what = |e: Error| match e {
        Error::Format { message, .. } => {
            fmt_err!("array {name:?} with data at byte {at}: {message}")
        }
        e => e,
    };
    let values = match format {
        "ascii" => {
            if std::str::from_utf8(content).is_err() {
                return Err(Error::format("non-text ascii array"));
            }
            Values::parse_ascii_bytes(ty, content).map_err(what)?
        }
        "binary" => {
            let bytes = b64_decode(content).map_err(what)?;
            let payload = ctx.payload(&bytes).map_err(what)?;
            Values::decode(ty, &payload, ctx.big).map_err(what)?
        }
        "appended" => {
            let off = t.count("offset")?;
            let (app, raw) = ctx
                .appended
                .ok_or_else(|| what(Error::format("appended array without AppendedData")))?;
            let rest = app.get(off..).ok_or_else(|| {
                what(fmt_err!(
                    "appended offset {off} is past the data, which ends at byte {}",
                    ctx.app_start + app.len()
                ))
            })?;
            if raw {
                let payload = ctx.payload(rest).map_err(what)?;
                Values::decode(ty, &payload, ctx.big).map_err(what)?
            } else {
                let end = ctx
                    .offsets
                    .iter()
                    .find(|&&o| o > off)
                    .map_or(app.len(), |&o| o);
                let b64 = b64_decode(&app[off..end]).map_err(what)?;
                let payload = ctx.payload(&b64).map_err(what)?;
                Values::decode(ty, &payload, ctx.big).map_err(what)?
            }
        }
        other => return Err(fmt_err!("unknown DataArray format {other:?}")),
    };
    if coords && let Some(k) = values.first_non_finite() {
        return Err(what(fmt_err!(
            "point {} coordinate {} is not finite",
            k / 3,
            k % 3
        )));
    }
    Ok(Array {
        name,
        ncomp,
        values,
    })
}

struct Piece {
    tag: Tag,
    arrays: Vec<(String, Array)>,
}

impl Piece {
    fn section(&mut self, sec: &str) -> Vec<Array> {
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.arrays)
            .into_iter()
            .partition(|(s, _)| s == sec);
        self.arrays = rest;
        mine.into_iter().map(|(_, a)| a).collect()
    }

    fn take(&mut self, sec: &str, name: &str) -> Option<Values> {
        let i = self
            .arrays
            .iter()
            .position(|(s, a)| s == sec && a.name.eq_ignore_ascii_case(name))?;
        Some(self.arrays.remove(i).1.values)
    }

    fn points(&mut self) -> Result<Vec<[f64; 3]>> {
        let n = self.tag.count("NumberOfPoints")?;
        let Some(a) = self.section("Points").into_iter().next() else {
            return if n == 0 {
                Ok(Vec::new())
            } else {
                Err(Error::format("piece has points but no Points array"))
            };
        };
        if a.ncomp != 3 || n.checked_mul(3) != Some(a.values.len()) {
            return Err(fmt_err!(
                "Points array has {} values for {n} points",
                a.values.len()
            ));
        }
        Ok(to_points(a.values.into_f64()))
    }

    fn cells(&mut self, sec: &str, n: usize) -> Result<Cells> {
        match (self.take(sec, "connectivity"), self.take(sec, "offsets")) {
            (Some(c), Some(e)) => Ok(full_offsets(
                e.into_i64("offsets")?,
                Some(n),
                c.into_i64("connectivity")?,
            )),
            (None, None) if n == 0 => Ok(Cells::new()),
            _ => Err(fmt_err!("{sec} needs connectivity and offsets")),
        }
    }

    fn data(&mut self, rows_points: usize, rows_cells: usize) -> Result<(Table, Table)> {
        Ok((
            unflatten(self.section("PointData"), rows_points, "point")?,
            unflatten(self.section("CellData"), rows_cells, "cell")?,
        ))
    }
}

/// VTK XML offsets are end offsets; files from VTK 9.4 may carry a leading 0.
fn full_offsets(o: Vec<i64>, count: Option<usize>, conn: Vec<i64>) -> Cells {
    let full = match count {
        Some(n) => o.len().checked_sub(1) == Some(n),
        None => o.first() == Some(&0),
    };
    if full {
        Cells { offsets: o, conn }
    } else {
        Cells::from_ends(o, conn)
    }
}

fn polyhedra(p: &mut Piece, n: usize) -> Result<Option<(Vec<i64>, Vec<i64>)>> {
    if let (Some(f), Some(o)) = (p.take("Cells", "faces"), p.take("Cells", "faceoffsets")) {
        return Ok(Some((o.into_i64("faceoffsets")?, f.into_i64("faces")?)));
    }
    let (Some(fc), Some(fo), Some(pf), Some(po)) = (
        p.take("Cells", "face_connectivity"),
        p.take("Cells", "face_offsets"),
        p.take("Cells", "polyhedron_to_faces"),
        p.take("Cells", "polyhedron_offsets"),
    ) else {
        return Ok(None);
    };
    let faces = full_offsets(
        fo.into_i64("face_offsets")?,
        None,
        fc.into_i64("face_connectivity")?,
    );
    let cells = full_offsets(
        po.into_i64("polyhedron_offsets")?,
        Some(n),
        pf.into_i64("polyhedron_to_faces")?,
    );
    fn range(c: &Cells, i: i64) -> Result<&[i64]> {
        let bad = || Error::format("polyhedron face arrays are inconsistent");
        let i = usize::try_from(i).map_err(|_| bad())?;
        let a = usize::try_from(*c.offsets.get(i).ok_or_else(bad)?).map_err(|_| bad())?;
        let b = usize::try_from(*c.offsets.get(i + 1).ok_or_else(bad)?).map_err(|_| bad())?;
        c.conn.get(a..b).ok_or_else(bad)
    }
    let (mut stream, mut offsets) = (Vec::new(), Vec::with_capacity(n));
    for c in 0..n {
        let fs = range(&cells, c as i64)?;
        if fs.is_empty() {
            offsets.push(-1);
        } else {
            stream.push(fs.len() as i64);
            for &f in fs {
                let ids = range(&faces, f)?;
                stream.push(ids.len() as i64);
                stream.extend_from_slice(ids);
            }
            offsets.push(stream.len() as i64);
        }
    }
    Ok(Some((offsets, stream)))
}

fn grid_piece(mut p: Piece) -> Result<UnstructuredGrid> {
    let nc = p.tag.count("NumberOfCells")?;
    let points = p.points()?;
    let cells = p.cells("Cells", nc)?;
    let types = match p.take("Cells", "types") {
        Some(t) => t.into_i64("types")?,
        None if nc == 0 => Vec::new(),
        None => return Err(Error::format("Cells has no types array")),
    };
    if types.len() != nc || cells.len() != nc {
        return Err(fmt_err!(
            "piece declares {nc} cells but has {} types and {} offsets",
            types.len(),
            cells.len()
        ));
    }
    let cell_types = parse_cell_types(&types)?;
    let faces = polyhedra(&mut p, nc)?;
    let (point_data, cell_data) = p.data(points.len(), nc)?;
    Ok(UnstructuredGrid {
        points,
        cell_types,
        offsets: cells.offsets,
        connectivity: cells.conn,
        faces,
        point_data,
        cell_data,
    })
}

/// Shifts the point ids inside a legacy polyhedron face stream.
fn shift_stream(s: &[i64], by: i64) -> Result<Vec<i64>> {
    let bad = || Error::format("polyhedron face stream is malformed");
    let mut out = s.to_vec();
    let mut i = 0;
    while i < s.len() {
        let nf = usize::try_from(s[i]).map_err(|_| bad())?;
        i += 1;
        for _ in 0..nf {
            let np = usize::try_from(*s.get(i).ok_or_else(bad)?).map_err(|_| bad())?;
            let end = (i + 1)
                .checked_add(np)
                .filter(|&e| e <= s.len())
                .ok_or_else(bad)?;
            out[i + 1..end].iter_mut().for_each(|v| *v += by);
            i = end;
        }
    }
    Ok(out)
}

fn merge_grids(mut gs: Vec<UnstructuredGrid>) -> Result<UnstructuredGrid> {
    if gs.len() == 1 {
        return Ok(gs.remove(0));
    }
    for g in &gs {
        if let Some(m) = grid_problem(g) {
            return Err(Error::format(m));
        }
    }
    let mut out = UnstructuredGrid {
        points: Vec::new(),
        cell_types: Vec::new(),
        offsets: vec![0],
        connectivity: Vec::new(),
        faces: gs
            .iter()
            .any(|g| g.faces.is_some())
            .then(|| (Vec::new(), Vec::new())),
        point_data: concat_tables(&gs.iter().map(|g| g.point_data.clone()).collect::<Vec<_>>())?,
        cell_data: concat_tables(&gs.iter().map(|g| g.cell_data.clone()).collect::<Vec<_>>())?,
    };
    for g in gs {
        let (base, cbase) = (out.points.len() as i64, out.connectivity.len() as i64);
        out.offsets.extend(g.offsets[1..].iter().map(|o| o + cbase));
        out.connectivity
            .extend(g.connectivity.iter().map(|i| i + base));
        if let Some((fo, fs)) = &mut out.faces {
            let sbase = fs.len() as i64;
            match &g.faces {
                Some((go, gstream)) => {
                    fo.extend(go.iter().map(|&o| if o < 0 { o } else { o + sbase }));
                    fs.extend(shift_stream(gstream, base)?);
                }
                None => fo.extend(std::iter::repeat_n(-1, g.cell_types.len())),
            }
        }
        out.cell_types.extend(g.cell_types);
        out.points.extend(g.points);
    }
    Ok(out)
}

const POLY_SECTIONS: [(&str, &str); 4] = [
    ("Verts", "NumberOfVerts"),
    ("Lines", "NumberOfLines"),
    ("Polys", "NumberOfPolys"),
    ("Strips", "NumberOfStrips"),
];

fn poly_piece(mut p: Piece) -> Result<PolyData> {
    let points = p.points()?;
    let mut secs = Vec::with_capacity(4);
    for (sec, key) in POLY_SECTIONS {
        let n = p.tag.count(key)?;
        let c = p.cells(sec, n)?;
        if c.len() != n {
            return Err(fmt_err!("{sec} declares {n} cells but has {}", c.len()));
        }
        secs.push(c);
    }
    let total = secs.iter().map(Cells::len).sum();
    let (point_data, cell_data) = p.data(points.len(), total)?;
    let [verts, lines, polys, strips]: [Cells; 4] = secs.try_into().ok().expect("four sections");
    Ok(PolyData {
        points,
        point_data,
        verts,
        lines,
        polys,
        strips,
        cell_data,
    })
}

fn merge_polys(mut ps: Vec<PolyData>) -> Result<PolyData> {
    if ps.len() == 1 {
        return Ok(ps.remove(0));
    }
    let mut points = Vec::new();
    let mut sections: [Cells; 4] = std::array::from_fn(|_| Cells::new());
    let mut tables: [Vec<Table>; 4] = Default::default();
    for p in &ps {
        let base = points.len() as i64;
        points.extend_from_slice(&p.points);
        let mut row = 0u32;
        for (s, c) in p.sections().into_iter().enumerate() {
            let n = c.len() as u32;
            if row + n > p.cell_data.rows() as u32 {
                return Err(Error::format("piece cell data is shorter than its cells"));
            }
            tables[s].push(p.cell_data.take(&(row..row + n).collect::<Vec<_>>()));
            row += n;
            sections[s].extend_shifted(c, base);
        }
    }
    let point_data = concat_tables(&ps.iter().map(|p| p.point_data.clone()).collect::<Vec<_>>())?;
    let per_section = tables
        .iter()
        .map(|t| concat_tables(t))
        .collect::<Result<Vec<_>>>()?;
    let cell_data = concat_tables(&per_section)?;
    let [verts, lines, polys, strips] = sections;
    Ok(PolyData {
        points,
        point_data,
        verts,
        lines,
        polys,
        strips,
        cell_data,
    })
}

pub fn read(r: &[u8]) -> Result<Data> {
    let app_at = find(r, b"<AppendedData");
    let head = &r[..app_at.unwrap_or(r.len())];
    let tags = scan(head)?;
    let file = tags
        .iter()
        .find(|t| t.name == "VTKFile" && !t.close)
        .ok_or_else(|| Error::format("not a vtk xml file: no VTKFile element"))?;
    let kind = file.attr("type").unwrap_or("").to_string();
    let big = match file.attr("byte_order") {
        None | Some("LittleEndian") => false,
        Some("BigEndian") => true,
        Some(o) => return Err(fmt_err!("unknown byte_order {o:?}")),
    };
    let header = match file.attr("header_type") {
        None | Some("UInt32") => 4,
        Some("UInt64") => 8,
        Some(o) => return Err(fmt_err!("unknown header_type {o:?}")),
    };
    let zlib = match file.attr("compressor") {
        None | Some("") => false,
        Some("vtkZLibDataCompressor") => true,
        Some(o) => return Err(unsup!("compressor {o} is not supported; only zlib is")),
    };
    let mut app_start = r.len();
    let appended = match app_at {
        None => None,
        Some(at) => {
            let t = scan_tag(r, at)?;
            let raw = match t.attr("encoding").unwrap_or("raw") {
                "raw" => true,
                "base64" => false,
                o => return Err(fmt_err!("unknown AppendedData encoding {o:?}")),
            };
            let j = t.after
                + r[t.after..]
                    .iter()
                    .position(|c| !c.is_ascii_whitespace())
                    .unwrap_or(r.len() - t.after);
            if r.get(j) != Some(&b'_') {
                return Err(Error::format("AppendedData does not start with '_'"));
            }
            app_start = j + 1;
            let mut data = &r[app_start..];
            if !raw {
                let end = data
                    .windows(b"</AppendedData".len())
                    .rposition(|w| w == b"</AppendedData")
                    .unwrap_or(data.len());
                data = &data[..end];
            }
            Some((data, raw))
        }
    };
    let mut offsets: Vec<usize> = tags
        .iter()
        .filter(|t| t.name == "DataArray" && t.attr("format") == Some("appended"))
        .filter_map(|t| t.attr("offset")?.trim().parse().ok())
        .collect();
    offsets.sort_unstable();
    offsets.dedup();
    let ctx = Ctx {
        big,
        header,
        zlib,
        appended,
        app_start,
        offsets,
    };
    let mut pieces: Vec<Piece> = Vec::new();
    let mut section: Option<String> = None;
    const SECTIONS: [&str; 9] = [
        "PointData",
        "CellData",
        "Points",
        "Cells",
        "Verts",
        "Lines",
        "Strips",
        "Polys",
        "FieldData",
    ];
    for (k, t) in tags.iter().enumerate() {
        if SECTIONS.contains(&t.name.as_str()) {
            section = (!t.close && !t.empty).then(|| t.name.clone());
            continue;
        }
        match (t.name.as_str(), t.close) {
            ("Piece", false) => pieces.push(Piece {
                tag: t.clone(),
                arrays: Vec::new(),
            }),
            ("DataArray", false) => {
                let Some(sec) = section.as_deref().filter(|s| *s != "FieldData") else {
                    continue;
                };
                let content = if t.empty {
                    &head[0..0]
                } else {
                    let next = tags
                        .get(k + 1)
                        .ok_or_else(|| fmt_err!("DataArray at byte {} is not closed", t.start))?;
                    &head[t.after..next.start]
                };
                let a = decode_array(t, content, &ctx, sec == "Points")?;
                let piece = pieces
                    .last_mut()
                    .ok_or_else(|| Error::format("DataArray outside a Piece"))?;
                piece.arrays.push((sec.to_string(), a));
            }
            _ => {}
        }
    }
    if !r.trim_ascii_end().ends_with(b"</VTKFile>") {
        return Err(fmt_err!(
            "file ends at byte {} without </VTKFile>; it is truncated",
            r.len()
        ));
    }
    match kind.as_str() {
        "UnstructuredGrid" => {
            let gs = pieces
                .into_iter()
                .map(grid_piece)
                .collect::<Result<Vec<_>>>()?;
            if gs.is_empty() {
                Ok(Data::default())
            } else {
                grid_to_data(merge_grids(gs)?)
            }
        }
        "PolyData" => {
            let ps = pieces
                .into_iter()
                .map(poly_piece)
                .collect::<Result<Vec<_>>>()?;
            if ps.is_empty() {
                Ok(Data::default())
            } else {
                poly_to_data(merge_polys(ps)?)
            }
        }
        other => Err(unsup!(
            "vtk xml type {other:?} is not supported; use UnstructuredGrid or PolyData"
        )),
    }
}

const ZLIB_BLOCK_SIZE: usize = 256 * 1024;

struct ZlibPayload {
    bs: u64,
    lbs: u64,
    blocks: Vec<Vec<u8>>,
}

impl ZlibPayload {
    fn byte_len(&self) -> usize {
        if self.blocks.is_empty() {
            3 * 8
        } else {
            (3 + self.blocks.len()) * 8 + self.blocks.iter().map(Vec::len).sum::<usize>()
        }
    }

    fn write_into(&self, out: &mut Vec<u8>) {
        if self.blocks.is_empty() {
            [0u64, 0, 0].iter().for_each(|h| h.push_le(out));
            return;
        }
        (self.blocks.len() as u64).push_le(out);
        self.bs.push_le(out);
        self.lbs.push_le(out);
        for b in &self.blocks {
            (b.len() as u64).push_le(out);
        }
        for b in &self.blocks {
            out.extend_from_slice(b);
        }
    }
}

fn compress_zlib_blocks(raw: &[u8]) -> Result<ZlibPayload> {
    if raw.is_empty() {
        return Ok(ZlibPayload {
            bs: 0,
            lbs: 0,
            blocks: Vec::new(),
        });
    }
    if raw.len() <= ZLIB_BLOCK_SIZE {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw)?;
        let c = enc.finish()?;
        let n = raw.len() as u64;
        return Ok(ZlibPayload {
            bs: n,
            lbs: n,
            blocks: vec![c],
        });
    }
    let chunks: Vec<&[u8]> = raw.chunks(ZLIB_BLOCK_SIZE).collect();
    let lbs = chunks.last().unwrap().len() as u64;
    let blocks: Vec<Vec<u8>> = chunks
        .into_par_iter()
        .map(|chunk| -> Result<Vec<u8>> {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(chunk)?;
            Ok(enc.finish()?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ZlibPayload {
        bs: ZLIB_BLOCK_SIZE as u64,
        lbs,
        blocks,
    })
}

enum AppendedItem<'a> {
    Raw(ValuesRef<'a>),
    Compressed(ZlibPayload),
}

impl AppendedItem<'_> {
    fn byte_len(&self) -> usize {
        match self {
            AppendedItem::Raw(v) => 8 + v.byte_len(),
            AppendedItem::Compressed(z) => z.byte_len(),
        }
    }

    fn write_into(&self, out: &mut Vec<u8>) {
        match self {
            AppendedItem::Raw(v) => {
                (v.byte_len() as u64).push_le(out);
                v.encode_into(false, out);
            }
            AppendedItem::Compressed(z) => z.write_into(out),
        }
    }
}

struct XmlPlan<'a> {
    body: String,
    items: Vec<AppendedItem<'a>>,
    offset: usize,
    zlib: bool,
}

impl<'a> XmlPlan<'a> {
    fn new(zlib: bool) -> Self {
        Self {
            body: String::with_capacity(512),
            items: Vec::with_capacity(16),
            offset: 0,
            zlib,
        }
    }

    fn array(&mut self, name: &str, ncomp: usize, v: ValuesRef<'a>) -> Result<()> {
        let ty = v.vtk_type_xml();
        let offset = self.offset;
        let item = if self.zlib {
            let mut raw = Vec::with_capacity(v.byte_len());
            v.encode_into(false, &mut raw);
            AppendedItem::Compressed(compress_zlib_blocks(&raw)?)
        } else {
            AppendedItem::Raw(v)
        };
        self.offset += item.byte_len();
        self.items.push(item);
        let _ = writeln!(
            self.body,
            "        <DataArray type=\"{ty}\" Name=\"{}\" NumberOfComponents=\"{ncomp}\" format=\"appended\" offset=\"{offset}\"/>",
            escape(name)
        );
        Ok(())
    }

    fn arrays(&mut self, tag: &str, arrays: Vec<ArrayRef<'a>>) -> Result<()> {
        if arrays.is_empty() {
            return Ok(());
        }
        self.section(tag, |w| {
            for a in arrays {
                w.array(&a.name, a.ncomp, a.values)?;
            }
            Ok(())
        })
    }

    fn section(&mut self, tag: &str, f: impl FnOnce(&mut XmlPlan<'a>) -> Result<()>) -> Result<()> {
        let _ = writeln!(self.body, "      <{tag}>");
        f(self)?;
        let _ = writeln!(self.body, "      </{tag}>");
        Ok(())
    }

    fn cell_conn(&mut self, conn: &'a [i64], offsets: &'a [i64]) -> Result<()> {
        self.array("connectivity", 1, ValuesRef::I64(conn))?;
        self.array("offsets", 1, ValuesRef::I64(&offsets[1..]))
    }

    fn finish(self, kind: &str, piece: &str) -> Vec<u8> {
        let compressor = if self.zlib {
            " compressor=\"vtkZLibDataCompressor\""
        } else {
            ""
        };
        let header = format!(
            "<?xml version=\"1.0\"?>\n<VTKFile type=\"{kind}\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\"{compressor}>\n  <{kind}>\n    <Piece {piece}>\n{}    </Piece>\n  </{kind}>\n  <AppendedData encoding=\"raw\">\n   _",
            self.body
        );
        let footer = b"\n  </AppendedData>\n</VTKFile>\n";
        let mut out = Vec::with_capacity(header.len() + self.offset + footer.len());
        out.extend_from_slice(header.as_bytes());
        for item in &self.items {
            item.write_into(&mut out);
        }
        out.extend_from_slice(footer);
        out
    }
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    write_ref(data.as_ref(), opts)
}

/// Writes `.vtu`: the grid, or the mesh as triangle and polygon cells.
pub(crate) fn write_ref(data: DataRef<'_>, opts: &WriteOptions) -> Result<Vec<u8>> {
    if data.polylines.is_some() || data.points.is_some() {
        return Err(Error::Unsupported(
            ".vtu holds a mesh or a grid; write polylines and points to .vtp".into(),
        ));
    }
    match (data.grid, data.mesh) {
        (Some(_), Some(_)) => Err(Error::Unsupported(
            ".vtu holds a mesh or a grid, not both".into(),
        )),
        (Some(g), None) => {
            if let Some(m) = grid_problem(g) {
                return Err(Error::invalid(m));
            }
            let pa = flatten_ref(&g.point_data, opts, "vtu")?;
            let ca = flatten_ref(&g.cell_data, opts, "vtu")?;
            let mut w = XmlPlan::new(opts.zlib);
            w.arrays("PointData", pa)?;
            w.arrays("CellData", ca)?;
            w.section("Points", |w| {
                w.array("Points", 3, ValuesRef::Points(&g.points))
            })?;
            w.section("Cells", |w| {
                w.cell_conn(&g.connectivity, &g.offsets)?;
                w.array("types", 1, ValuesRef::U8(&g.cell_types))?;
                if let Some((fo, fs)) = &g.faces {
                    w.array("faces", 1, ValuesRef::I64(fs))?;
                    w.array("faceoffsets", 1, ValuesRef::I64(fo))?;
                }
                Ok(())
            })?;
            let piece = format!(
                "NumberOfPoints=\"{}\" NumberOfCells=\"{}\"",
                g.points.len(),
                g.cell_types.len()
            );
            Ok(w.finish("UnstructuredGrid", &piece))
        }
        (None, mesh_opt) => {
            let empty_mesh;
            let m = match mesh_opt {
                Some(m) => m,
                None => {
                    empty_mesh = Mesh::empty();
                    &empty_mesh
                }
            };
            if !has_polygon_column(m)? {
                let pa = flatten_ref(m.vertex_attributes(), opts, "vtu")?;
                let ca = flatten_ref(m.face_attributes(), opts, "vtu")?;
                let verts = m.vertices();
                let tris = m.triangles();
                let mut w = XmlPlan::new(opts.zlib);
                w.arrays("PointData", pa)?;
                w.arrays("CellData", ca)?;
                w.section("Points", |w| w.array("Points", 3, ValuesRef::Points(verts)))?;
                w.section("Cells", |w| {
                    w.array("connectivity", 1, ValuesRef::TriConn(tris))?;
                    w.array(
                        "offsets",
                        1,
                        ValuesRef::TriOffsets {
                            n_tris: tris.len(),
                            leading_zero: false,
                        },
                    )?;
                    w.array(
                        "types",
                        1,
                        ValuesRef::ConstU8 {
                            val: 5,
                            len: tris.len(),
                        },
                    )
                })?;
                let piece = format!(
                    "NumberOfPoints=\"{}\" NumberOfCells=\"{}\"",
                    verts.len(),
                    tris.len()
                );
                return Ok(w.finish("UnstructuredGrid", &piece));
            }
            let (polys, cell_table) = mesh_polys_and_table(m)?;
            let cell_types: Vec<u8> = (0..polys.len())
                .map(|c| if polys.cell(c).len() == 3 { 5 } else { 7 })
                .collect();
            let pa = flatten_ref(m.vertex_attributes(), opts, "vtu")?;
            let ca = flatten_ref(&cell_table, opts, "vtu")?;
            let mut w = XmlPlan::new(opts.zlib);
            w.arrays("PointData", pa)?;
            w.arrays("CellData", ca)?;
            w.section("Points", |w| {
                w.array("Points", 3, ValuesRef::Points(m.vertices()))
            })?;
            w.section("Cells", |w| {
                w.cell_conn(&polys.conn, &polys.offsets)?;
                w.array("types", 1, ValuesRef::U8(&cell_types))
            })?;
            let piece = format!(
                "NumberOfPoints=\"{}\" NumberOfCells=\"{}\"",
                m.n_vertices(),
                polys.len()
            );
            Ok(w.finish("UnstructuredGrid", &piece))
        }
    }
}

pub fn write_vtp(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    write_vtp_ref(data.as_ref(), opts)
}

/// Writes `.vtp`: mesh as polys, polylines as lines, points as verts.
pub(crate) fn write_vtp_ref(data: DataRef<'_>, opts: &WriteOptions) -> Result<Vec<u8>> {
    if data.grid.is_some() {
        return Err(Error::Unsupported(
            ".vtp cannot hold an unstructured grid; write .vtu".into(),
        ));
    }
    if let Some(m) = data.mesh
        && data.polylines.is_none()
        && data.points.is_none()
    {
        if !has_polygon_column(m)? {
            let pa = flatten_ref(m.vertex_attributes(), opts, "vtp")?;
            let ca = flatten_ref(m.face_attributes(), opts, "vtp")?;
            let verts = m.vertices();
            let tris = m.triangles();
            let mut w = XmlPlan::new(opts.zlib);
            w.arrays("PointData", pa)?;
            w.arrays("CellData", ca)?;
            w.section("Points", |w| w.array("Points", 3, ValuesRef::Points(verts)))?;
            if !tris.is_empty() {
                w.section("Polys", |w| {
                    w.array("connectivity", 1, ValuesRef::TriConn(tris))?;
                    w.array(
                        "offsets",
                        1,
                        ValuesRef::TriOffsets {
                            n_tris: tris.len(),
                            leading_zero: false,
                        },
                    )
                })?;
            }
            let piece = format!(
                "NumberOfPoints=\"{}\" NumberOfVerts=\"0\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"{}\"",
                verts.len(),
                tris.len()
            );
            return Ok(w.finish("PolyData", &piece));
        }
        let (polys, cell_table) = mesh_polys_and_table(m)?;
        let pa = flatten_ref(m.vertex_attributes(), opts, "vtp")?;
        let ca = flatten_ref(&cell_table, opts, "vtp")?;
        let mut w = XmlPlan::new(opts.zlib);
        w.arrays("PointData", pa)?;
        w.arrays("CellData", ca)?;
        w.section("Points", |w| {
            w.array("Points", 3, ValuesRef::Points(m.vertices()))
        })?;
        if polys.len() > 0 {
            w.section("Polys", |w| w.cell_conn(&polys.conn, &polys.offsets))?;
        }
        let piece = format!(
            "NumberOfPoints=\"{}\" NumberOfVerts=\"0\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"{}\"",
            m.n_vertices(),
            polys.len()
        );
        return Ok(w.finish("PolyData", &piece));
    }

    let pd = data_to_poly_ref(data)?;
    let pa = flatten_ref(&pd.point_data, opts, "vtp")?;
    let ca = flatten_ref(&pd.cell_data, opts, "vtp")?;
    let mut w = XmlPlan::new(opts.zlib);
    w.arrays("PointData", pa)?;
    w.arrays("CellData", ca)?;
    w.section("Points", |w| {
        w.array("Points", 3, ValuesRef::Points(&pd.points))
    })?;
    for (tag, c) in [
        ("Verts", &pd.verts),
        ("Lines", &pd.lines),
        ("Polys", &pd.polys),
    ] {
        if c.len() > 0 {
            w.section(tag, |w| w.cell_conn(&c.conn, &c.offsets))?;
        }
    }
    let piece = format!(
        "NumberOfPoints=\"{}\" NumberOfVerts=\"{}\" NumberOfLines=\"{}\" NumberOfStrips=\"0\" NumberOfPolys=\"{}\"",
        pd.points.len(),
        pd.verts.len(),
        pd.lines.len(),
        pd.polys.len()
    );
    Ok(w.finish("PolyData", &piece))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle(zlib: bool) -> Vec<u8> {
        let m = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let data = Data {
            mesh: Some(m),
            ..Data::default()
        };
        let opts = WriteOptions {
            zlib,
            ..WriteOptions::default()
        };
        write(&data, &opts).unwrap()
    }

    #[test]
    fn a_truncated_appended_array_names_its_byte_offset() {
        for zlib in [false, true] {
            let full = triangle(zlib);
            let app = find(&full, b"<AppendedData").unwrap();
            let start = app + find(&full[app..], b"_").unwrap() + 1;
            for cut in [start, start + 3, full.len() - 30, full.len() - 1 - 30] {
                let e = read(&full[..cut]).unwrap_err().to_string();
                let at = e
                    .split("at byte ")
                    .nth(1)
                    .map(|r| r.split(|c: char| !c.is_ascii_digit()).next().unwrap_or(""))
                    .and_then(|n| n.parse::<usize>().ok());
                assert!(at.is_some_and(|a| a >= start && a <= full.len()), "{e}");
            }
        }
    }

    #[test]
    fn a_non_finite_point_names_its_array_byte_offset() {
        let mut b = triangle(false);
        let one = 1.0f64.to_le_bytes();
        let k = b.windows(8).position(|w| w == one).unwrap();
        b[k..k + 8].copy_from_slice(&f64::NAN.to_le_bytes());
        let e = read(&b).unwrap_err().to_string();
        assert!(
            e.contains("with data at byte") && e.ends_with("point 1 coordinate 0 is not finite"),
            "{e}"
        );
    }
}
