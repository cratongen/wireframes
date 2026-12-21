use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io::Write;
use std::ops::Range;

use wireframes_core::{Column, ColumnData, Mesh, Result, Table};

use crate::ply::regenerated_by_reader;
use crate::{Data, Format, WriteOptions};

pub(crate) const F64_EXACT_INT: i64 = 1 << 53;

macro_rules! fmt_err {
    ($($arg:tt)+) => { ::wireframes_core::Error::format(std::fmt::format(format_args!($($arg)+))) };
}
macro_rules! fmt_at {
    ($line:expr, $($arg:tt)+) => {
        ::wireframes_core::Error::format_at($line, std::fmt::format(format_args!($($arg)+)))
    };
}
macro_rules! unsup {
    ($($arg:tt)+) => {
        ::wireframes_core::Error::Unsupported(std::fmt::format(format_args!($($arg)+)))
    };
}
macro_rules! invalid {
    ($($arg:tt)+) => { ::wireframes_core::Error::invalid(std::fmt::format(format_args!($($arg)+))) };
}
pub(crate) use {fmt_at, fmt_err, invalid, unsup};

pub(crate) trait FromBytes: Sized {
    const SIZE: usize;
    fn from_endian(b: &[u8], big: bool) -> Self;
    fn push_endian(self, out: &mut Vec<u8>, big: bool);
    fn push_le(self, out: &mut Vec<u8>) {
        self.push_endian(out, false);
    }
}

macro_rules! impl_from_bytes {
    ($($t:ty),+) => {$(
        impl FromBytes for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            fn from_endian(b: &[u8], big: bool) -> Self {
                let a = b.try_into().expect("sized slice");
                if big { <$t>::from_be_bytes(a) } else { <$t>::from_le_bytes(a) }
            }
            fn push_endian(self, out: &mut Vec<u8>, big: bool) {
                let a = if big { self.to_be_bytes() } else { self.to_le_bytes() };
                out.extend_from_slice(&a);
            }
        }
    )+};
}
impl_from_bytes!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

pub(crate) fn decode_slice<T: FromBytes>(b: &[u8], big: bool) -> impl Iterator<Item = T> + '_ {
    b.chunks_exact(T::SIZE).map(move |c| T::from_endian(c, big))
}

#[derive(Clone, Copy)]
pub(crate) struct Scanner<'a> {
    pub b: &'a [u8],
    pub pos: usize,
    pub line: u64,
}

impl<'a> Scanner<'a> {
    pub(crate) fn new(b: &'a [u8]) -> Self {
        Self::at(b, 0, 1)
    }

    pub(crate) fn at(b: &'a [u8], pos: usize, line: u64) -> Self {
        Self { b, pos, line }
    }

    pub(crate) fn skip_ws(&mut self) {
        while let Some(&c) = self.b.get(self.pos)
            && c.is_ascii_whitespace()
        {
            self.line += u64::from(c == b'\n');
            self.pos += 1;
        }
    }

    fn take_while(&mut self, pred: impl Fn(u8) -> bool) -> &'a [u8] {
        let start = self.pos;
        while self.b.get(self.pos).is_some_and(|&c| pred(c)) {
            self.pos += 1;
        }
        &self.b[start..self.pos]
    }

    pub(crate) fn next_token(&mut self) -> Option<&'a [u8]> {
        self.skip_ws();
        let tok = self.take_while(|c| !c.is_ascii_whitespace());
        (!tok.is_empty()).then_some(tok)
    }

    /// The next token, skipping whitespace and `#` comments.
    pub(crate) fn next_token_skip_hash(&mut self) -> Option<&'a [u8]> {
        loop {
            self.skip_ws();
            if self.b.get(self.pos) == Some(&b'#') {
                self.take_while(|c| c != b'\n');
            } else {
                break;
            }
        }
        let tok = self.take_while(|c| !c.is_ascii_whitespace() && c != b'#');
        (!tok.is_empty()).then_some(tok)
    }

    /// Reads the next raw line (without `\r\n` or `\n`) and increments `self.line`.
    /// Callers tracking 1-based line numbers from line 1 should start at `line: 0`.
    pub(crate) fn raw_line(&mut self) -> Option<&'a [u8]> {
        let rest = self.b.get(self.pos..).filter(|r| !r.is_empty())?;
        let (line, adv) = match rest.iter().position(|&c| c == b'\n') {
            Some(i) => (&rest[..i], i + 1),
            None => (rest, rest.len()),
        };
        self.pos += adv;
        self.line += 1;
        Some(line.strip_suffix(b"\r").unwrap_or(line))
    }

    /// The next non-empty, `#`-comment-stripped, trimmed line with its line number.
    pub(crate) fn next_content_line(&mut self) -> Option<(u64, &'a [u8])> {
        while let Some(line) = self.raw_line() {
            let line = strip_comment(line).trim_ascii();
            if !line.is_empty() {
                return Some((self.line, line));
            }
        }
        None
    }

    pub(crate) fn rest_of_line(&mut self, consume_nl: bool) -> &'a [u8] {
        let line = self.take_while(|c| c != b'\n').trim_ascii();
        if consume_nl && self.pos < self.b.len() {
            self.pos += 1;
            self.line += 1;
        }
        line
    }

    pub(crate) fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.b.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    pub(crate) fn read_endian<T: FromBytes>(&mut self, big: bool) -> Option<T> {
        Some(T::from_endian(self.take(T::SIZE)?, big))
    }

    pub(crate) fn read_le<T: FromBytes>(&mut self) -> Option<T> {
        self.read_endian(false)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ty {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

#[derive(Clone, Copy)]
pub(crate) enum Num {
    I(i64),
    F(f64),
}

impl Num {
    pub(crate) fn f64(self) -> f64 {
        match self {
            Num::I(i) => i as f64,
            Num::F(x) => x,
        }
    }
}

impl Ty {
    pub(crate) fn size(self) -> usize {
        match self {
            Ty::I8 | Ty::U8 => 1,
            Ty::I16 | Ty::U16 => 2,
            Ty::I32 | Ty::U32 | Ty::F32 => 4,
            Ty::I64 | Ty::U64 | Ty::F64 => 8,
        }
    }

    pub(crate) fn is_float(self) -> bool {
        matches!(self, Ty::F32 | Ty::F64)
    }

    pub(crate) fn read_one(self, s: &mut Scanner<'_>, big: bool) -> Option<Num> {
        macro_rules! r {
            ($t:ty) => {
                s.read_endian::<$t>(big)?
            };
        }
        Some(match self {
            Ty::I8 => Num::I(r!(i8) as i64),
            Ty::U8 => Num::I(r!(u8) as i64),
            Ty::I16 => Num::I(r!(i16) as i64),
            Ty::U16 => Num::I(r!(u16) as i64),
            Ty::I32 => Num::I(r!(i32) as i64),
            Ty::U32 => Num::I(r!(u32) as i64),
            Ty::I64 => Num::I(r!(i64)),
            Ty::U64 => Num::I(i64::try_from(r!(u64)).ok()?),
            Ty::F32 => Num::F(r!(f32) as f64),
            Ty::F64 => Num::F(r!(f64)),
        })
    }
}

/// Exact weld: points with bitwise equal coordinates (after mapping `-0.0` to
/// `+0.0`) share one vertex, numbered and valued by first appearance.
#[derive(Default)]
pub(crate) struct Welder {
    ids: HashMap<[u64; 3], u32>,
    pub verts: Vec<[f64; 3]>,
}

impl Welder {
    pub(crate) fn insert(&mut self, p: [f64; 3]) -> u32 {
        let key = p.map(|x| if x == 0.0 { 0u64 } else { x.to_bits() });
        match self.ids.entry(key) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let id = self.verts.len() as u32;
                self.verts.push(p);
                *e.insert(id)
            }
        }
    }
}

/// Triangles fanned from polygons, with the source index of each triangle and
/// a `polygon` id column when some polygon had more than three corners.
#[derive(Default)]
pub(crate) struct PolygonFan {
    pub tris: Vec<[u32; 3]>,
    pub source: Vec<u32>,
    ids: Vec<i64>,
    next: i64,
    wide: bool,
    pub skipped: usize,
}

impl PolygonFan {
    /// Returns the number of triangles added; fewer than 3 corners increments
    /// `skipped` and adds none.
    pub(crate) fn push(&mut self, corners: &[u32], source: u32) -> usize {
        if corners.len() < 3 {
            self.skipped += 1;
            return 0;
        }
        self.wide |= corners.len() > 3;
        for k in 1..corners.len() - 1 {
            self.tris.push([corners[0], corners[k], corners[k + 1]]);
            self.source.push(source);
            self.ids.push(self.next);
        }
        self.next += 1;
        corners.len() - 2
    }

    pub(crate) fn strip(&mut self, ids: &[u32], source: u32, skip_degenerate: bool) -> usize {
        let before = self.tris.len();
        for k in 0..ids.len().saturating_sub(2) {
            let t = if k % 2 == 0 {
                [ids[k], ids[k + 1], ids[k + 2]]
            } else {
                [ids[k + 1], ids[k], ids[k + 2]]
            };
            if skip_degenerate && (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
                continue;
            }
            self.tris.push(t);
            self.source.push(source);
            self.ids.push(self.next);
            self.next += 1;
        }
        self.tris.len() - before
    }

    pub(crate) fn warn_skipped(&self, warnings: &mut Vec<String>) {
        if self.skipped > 0 {
            warnings.push(format!(
                "skipped {} faces with fewer than 3 corners",
                self.skipped
            ));
        }
    }

    pub(crate) fn finish(self) -> (Vec<[u32; 3]>, Option<Column>) {
        (self.tris, self.wide.then(|| Column::i64(self.ids)))
    }

    /// `face_table` has one row per triangle.
    pub(crate) fn into_mesh(
        self,
        vertices: Vec<[f64; 3]>,
        vertex_table: Table,
        mut face_table: Table,
    ) -> Result<Mesh> {
        let (tris, polygon) = self.finish();
        if let Some(c) = polygon {
            face_table = face_table.with_column("polygon", c)?;
        }
        Mesh::new(vertices, tris)?.with_attributes(vertex_table, face_table)
    }
}

/// Groups 2-triangle polygon fans into quads and leaves triangles and longer
/// fans as individual triangles: `(first_face, corners, n_corners)` with `n_corners` in `{3, 4}`.
pub(crate) fn tris_and_quads(m: &Mesh) -> Result<Vec<(usize, [u32; 4], u8)>> {
    let tris = m.triangles();
    let mut out = Vec::with_capacity(tris.len());
    for g in polygon_groups(m)? {
        if g.len() == 2 {
            let (a, b) = (tris[g.start], tris[g.start + 1]);
            out.push((g.start, [a[0], a[1], a[2], b[2]], 4));
        } else {
            out.extend(g.map(|f| (f, [tris[f][0], tris[f][1], tris[f][2], 0], 3)));
        }
    }
    Ok(out)
}

/// Vertices kept for a mesh when a file also carries polylines or points:
/// every vertex used by a face or not used by any non-mesh entity.
/// Returns `(keep, remap)` where `keep[new] = old` and `remap[old] = new` (or `u32::MAX`).
pub(crate) fn compact_mesh_vertices(
    n: usize,
    non_mesh: impl IntoIterator<Item = usize>,
    mesh: impl IntoIterator<Item = usize>,
) -> (Vec<u32>, Vec<u32>) {
    let mut in_mesh = vec![true; n];
    non_mesh.into_iter().for_each(|i| in_mesh[i] = false);
    mesh.into_iter().for_each(|i| in_mesh[i] = true);
    let (mut keep, mut remap) = (Vec::with_capacity(n), vec![u32::MAX; n]);
    for (i, &yes) in in_mesh.iter().enumerate() {
        if yes {
            remap[i] = keep.len() as u32;
            keep.push(i as u32);
        }
    }
    (keep, remap)
}

/// Strips a closing duplicate vertex from a polyline of at least 4 vertices,
/// returning `(slice, closed)`.
pub(crate) fn strip_ring<T: PartialEq>(ids: &[T]) -> (&[T], bool) {
    if ids.len() >= 4 && ids[0] == ids[ids.len() - 1] {
        (&ids[..ids.len() - 1], true)
    } else {
        (ids, false)
    }
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn unit_or_zero(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 && len.is_finite() {
        v.map(|x| x / len)
    } else {
        [0.0; 3]
    }
}

pub(crate) fn f64_to_i64(x: f64) -> Option<i64> {
    (x.fract() == 0.0 && x.abs() < 9.0e15).then_some(x as i64)
}

pub(crate) fn parse_int_lenient(s: &str) -> Option<i64> {
    s.parse::<i64>()
        .ok()
        .or_else(|| s.parse::<f64>().ok().and_then(f64_to_i64))
}

pub(crate) fn fits_exact_f64(col: &Column, v: &[i64]) -> bool {
    (0..v.len()).all(|i| !col.is_valid(i) || v[i].unsigned_abs() <= F64_EXACT_INT as u64)
}

pub(crate) fn valid_mask(col: &Column) -> Vec<bool> {
    (0..col.len()).map(|i| col.is_valid(i)).collect()
}

pub(crate) fn tokens(line: &[u8]) -> impl Iterator<Item = &[u8]> {
    line.split(u8::is_ascii_whitespace)
        .filter(|t| !t.is_empty())
}

pub(crate) fn strip_comment(line: &[u8]) -> &[u8] {
    line.iter()
        .position(|&b| b == b'#')
        .map_or(line, |i| &line[..i])
}

pub(crate) fn as_str(tok: &[u8]) -> &str {
    std::str::from_utf8(tok).unwrap_or("")
}

pub(crate) fn lossy(b: &[u8]) -> Cow<'_, str> {
    String::from_utf8_lossy(b)
}

pub(crate) fn parse_coord(tok: &[u8], line: u64) -> Result<f64> {
    let x: f64 = as_str(tok)
        .parse()
        .map_err(|_| fmt_at!(line, "expected a number, found {:?}", lossy(tok)))?;
    x.is_finite()
        .then_some(x)
        .ok_or_else(|| fmt_at!(line, "coordinate {x} is not finite"))
}

pub(crate) fn parse_i64(tok: &[u8], line: u64) -> Result<i64> {
    as_str(tok)
        .parse()
        .map_err(|_| fmt_at!(line, "expected an integer, found {:?}", lossy(tok)))
}

pub(crate) fn fmt_f64(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "inf".into() } else { "-inf".into() }
    } else {
        format!("{x:?}")
    }
}

pub(crate) fn push_xyz(out: &mut Vec<u8>, p: &[f64; 3]) -> Result<()> {
    write!(out, "{:?} {:?} {:?}", p[0], p[1], p[2])?;
    Ok(())
}

const CP1252_HIGH: [char; 32] = [
    '\u{20AC}', '\u{81}', '\u{201A}', '\u{192}', '\u{201E}', '\u{2026}', '\u{2020}', '\u{2021}',
    '\u{2C6}', '\u{2030}', '\u{160}', '\u{2039}', '\u{152}', '\u{8D}', '\u{17D}', '\u{8F}',
    '\u{90}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2022}', '\u{2013}', '\u{2014}',
    '\u{2DC}', '\u{2122}', '\u{161}', '\u{203A}', '\u{153}', '\u{9D}', '\u{17E}', '\u{178}',
];

/// UTF-8 when valid, else Windows-1252.
pub(crate) fn decode_text(b: &[u8]) -> String {
    match std::str::from_utf8(b) {
        Ok(s) => s.to_string(),
        Err(_) => b
            .iter()
            .map(|&c| {
                if (0x80..=0x9F).contains(&c) {
                    CP1252_HIGH[(c - 0x80) as usize]
                } else {
                    c as char
                }
            })
            .collect(),
    }
}

pub(crate) fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

pub(crate) fn mesh_only<'a>(data: &'a Data, format: &str) -> Result<Cow<'a, Mesh>> {
    if data.polylines.is_some() || data.points.is_some() || data.grid.is_some() {
        return Err(unsup!(
            "{format} stores only a mesh, not polylines, points or a grid"
        ));
    }
    Ok(data
        .mesh
        .as_ref()
        .map_or_else(|| Cow::Owned(Mesh::empty()), Cow::Borrowed))
}

pub(crate) const SKIP_HINT: &str = "; set skip_unsupported_columns to drop it";

pub(crate) fn unsupported_column(
    format: &str,
    kind: &str,
    name: &str,
    suffix: &str,
    opts: &WriteOptions,
) -> Result<()> {
    if opts.skip_unsupported_columns {
        Ok(())
    } else {
        Err(unsup!(
            "{format} cannot store {kind} column {name:?}{suffix}"
        ))
    }
}

pub(crate) fn check_allowed_columns(
    format: &str,
    kind: &str,
    t: &Table,
    allowed: &[&str],
    opts: &WriteOptions,
) -> Result<()> {
    let suffix = if format == "dxf" { "" } else { SKIP_HINT };
    t.names()
        .iter()
        .filter(|n| !allowed.contains(&n.as_str()))
        .try_for_each(|n| unsupported_column(format, kind, n, suffix, opts))
}

pub(crate) fn utf8_values<'a>(
    t: &'a Table,
    name: &str,
    format: &str,
) -> Result<Option<(&'a [String], &'a Column)>> {
    let Some(c) = t.column(name) else {
        return Ok(None);
    };
    match &c.data {
        ColumnData::Utf8(v) => Ok(Some((v, c))),
        _ => Err(unsup!(
            "{format} face column {name:?} must be utf8, found {}",
            c.type_name()
        )),
    }
}

pub(crate) fn int64_values<'a>(
    t: &'a Table,
    name: &str,
) -> Result<Option<(&'a [i64], &'a Column)>> {
    let Some(c) = t.column(name) else {
        return Ok(None);
    };
    match &c.data {
        ColumnData::Int64(v) => Ok(Some((v, c))),
        _ => Err(invalid!(
            "face column {name:?} must be int64, found {}",
            c.type_name()
        )),
    }
}

pub(crate) fn is_valid_ply_name(name: &str, reserved: &[&str]) -> bool {
    !name.is_empty()
        && !name
            .bytes()
            .any(|b| b.is_ascii_whitespace() || !b.is_ascii())
        && !reserved.contains(&name)
}

/// `mesh` in the canonical form a write then read through `format` returns
/// unchanged (spec section 4.3): columns the format cannot store are dropped,
/// polygons are renumbered or regrouped as the reader produces them, and for STL
/// vertices are rounded to `f32` (out of range values clamp to `f32::MAX`) and
/// exact-welded in first-use order. STL keeps both `solid` (stored by ASCII) and
/// `stl_attribute` (stored by binary); each mode round-trips the mesh without the
/// other column. Formats outside OBJ, PLY, OFF and STL go through their writer
/// (binary, skipping unsupported columns) and reader. Test helper; panics on a
/// mesh the format cannot write.
#[doc(hidden)]
pub fn canonicalize(mesh: &Mesh, format: Format) -> Mesh {
    let mut m = mesh.clone().with_crs(None).with_length_unit(None);
    if m.face_attributes()
        .column("polygon")
        .is_some_and(|c| !matches!(c.data, ColumnData::Int64(_)))
    {
        let (vt, ft) = (
            m.vertex_attributes().clone(),
            m.face_attributes().clone().without_column("polygon"),
        );
        m = m.with_attributes(vt, ft).expect("same row counts");
    }
    let groups = polygon_groups(&m).expect("polygon is int64");
    let firsts: Vec<u32> = groups
        .iter()
        .flat_map(|g| std::iter::repeat_n(g.start as u32, g.len()))
        .collect();
    let renumbered = || {
        groups.iter().any(|g| g.len() > 1).then(|| {
            Column::i64(
                groups
                    .iter()
                    .enumerate()
                    .flat_map(|(k, g)| std::iter::repeat_n(k as i64, g.len()))
                    .collect(),
            )
        })
    };
    let result = match format {
        Format::Obj | Format::Off => {
            let mut ft = Table::new(m.n_faces());
            if format == Format::Obj && m.n_faces() > 0 {
                let per_polygon = m.face_attributes().take(&firsts);
                for name in ["object", "group"] {
                    if let Some(c) = per_polygon
                        .column(name)
                        .filter(|c| matches!(c.data, ColumnData::Utf8(_)))
                    {
                        ft = ft.with_column(name, c.clone()).expect("same row counts");
                    }
                }
            }
            if let Some(c) = renumbered() {
                ft = ft.with_column("polygon", c).expect("same row counts");
            }
            let nv = m.n_vertices();
            m.with_attributes(Table::new(nv), ft)
        }
        Format::Ply => {
            let regen = regenerated_by_reader(&m, &groups);
            let vt = ply_table(m.vertex_attributes(), &["x", "y", "z"]);
            let mut ft =
                ply_table(m.face_attributes(), &["vertex_indices", "vertex_index"]).take(&firsts);
            if regen {
                ft = ft.without_column("polygon");
            }
            if (regen || ft.column("polygon").is_none())
                && let Some(c) = renumbered()
            {
                ft = ft
                    .without_column("polygon")
                    .with_column("polygon", c)
                    .expect("same row counts");
            }
            m.with_attributes(vt, ft)
        }
        Format::Stl => return stl_canonical(&m),
        _ => return round_trip(&m, format),
    };
    result.expect("same row counts")
}

fn ply_table(t: &Table, reserved: &[&str]) -> Table {
    let mut out = Table::new(t.rows());
    for (name, c) in t.names().iter().zip(t.columns()) {
        let valid = valid_mask(c);
        let col = match &c.data {
            _ if !is_valid_ply_name(name, reserved) => None,
            ColumnData::Float64(v) => {
                let mask = v
                    .iter()
                    .zip(&valid)
                    .map(|(x, &ok)| ok && !x.is_nan())
                    .collect();
                Column::f64(v.clone()).with_valid(mask).ok()
            }
            ColumnData::Int64(v)
                if c.valid.is_none() && v.iter().all(|&x| i32::try_from(x).is_ok()) =>
            {
                Some(Column::i64(v.clone()))
            }
            ColumnData::Int64(v) if fits_exact_f64(c, v) => {
                if name == "polygon" {
                    Some(c.clone())
                } else {
                    Column::f64(v.iter().map(|&x| x as f64).collect())
                        .with_valid(valid)
                        .ok()
                }
            }
            ColumnData::Bool(v) => Some(Column::i64(
                v.iter()
                    .zip(&valid)
                    .map(|(&b, &ok)| i64::from(ok && b))
                    .collect(),
            )),
            _ => None,
        };
        if let Some(col) = col {
            out = out.with_column(name, col).expect("same row count");
        }
    }
    out
}

fn stl_canonical(m: &Mesh) -> Mesh {
    let round = |x: f64| f64::from((x as f32).clamp(-f32::MAX, f32::MAX));
    let mut w = Welder::default();
    let tris = m
        .triangles()
        .iter()
        .map(|t| t.map(|i| w.insert(m.vertices()[i as usize].map(round))))
        .collect();
    let mut out = Mesh::new(w.verts, tris).expect("finite and in range");
    if out.n_faces() == 0 {
        return out;
    }
    let fa = m.face_attributes();
    if let Some(c) = fa
        .column("solid")
        .filter(|c| matches!(c.data, ColumnData::Utf8(_)))
    {
        out = out
            .with_face_column("solid", c.clone())
            .expect("one row per face");
    }
    if let Some(c) = fa.column("stl_attribute")
        && let ColumnData::Int64(v) = &c.data
    {
        let a: Vec<i64> = (0..v.len())
            .map(|i| if c.is_valid(i) { v[i] } else { 0 })
            .collect();
        if a.iter().all(|&x| u16::try_from(x).is_ok()) && a.iter().any(|&x| x != 0) {
            out = out
                .with_face_column("stl_attribute", Column::i64(a))
                .expect("one row per face");
        }
    }
    out
}

fn round_trip(m: &Mesh, format: Format) -> Mesh {
    let data = Data {
        mesh: Some(m.clone()),
        ..Data::default()
    };
    let opts = WriteOptions {
        skip_unsupported_columns: true,
        ..WriteOptions::default()
    };
    let back = match format {
        Format::DatamineCsv => crate::datamine_csv::write(&data, &opts)
            .and_then(|(pt, tr)| crate::datamine_csv::read(&pt, &tr)),
        _ => format
            .write_bytes(&data, &opts)
            .and_then(|b| format.read_bytes(&b)),
    };
    match back {
        Ok(d) => d.mesh.unwrap_or_else(Mesh::empty),
        Err(e) => panic!("canonicalize: {format:?} cannot write this mesh: {e}"),
    }
}

/// Face ranges that came from one polygon: consecutive faces with the same valid
/// `polygon` id that continue the fan of the first one.
pub(crate) fn polygon_groups(mesh: &Mesh) -> Result<Vec<Range<usize>>> {
    let (tris, ids) = (
        mesh.triangles(),
        int64_values(mesh.face_attributes(), "polygon")?,
    );
    let (mut out, mut i) = (Vec::with_capacity(tris.len()), 0);
    while i < tris.len() {
        let mut j = i + 1;
        if let Some((v, c)) = ids
            && c.is_valid(i)
        {
            while j < tris.len()
                && c.is_valid(j)
                && v[j] == v[i]
                && tris[j][0] == tris[i][0]
                && tris[j][1] == tris[j - 1][2]
            {
                j += 1;
            }
        }
        out.push(i..j);
        i = j;
    }
    Ok(out)
}

pub(crate) fn polygon_corners(tris: &[[u32; 3]], g: &Range<usize>, out: &mut Vec<u32>) {
    out.clear();
    out.extend_from_slice(&tris[g.start]);
    out.extend(tris[g.start + 1..g.end].iter().map(|t| t[2]));
}

/// Faces regrouped into the polygons a reader fanned, with the face attributes
/// of each polygon's first triangle; the `polygon` column is consumed.
pub(crate) fn polygons(mesh: &Mesh) -> Result<(Vec<Vec<u32>>, Table)> {
    let groups = polygon_groups(mesh)?;
    let polys = groups
        .iter()
        .map(|g| {
            let mut p = Vec::new();
            polygon_corners(mesh.triangles(), g, &mut p);
            p
        })
        .collect();
    let first: Vec<u32> = groups.iter().map(|g| g.start as u32).collect();
    Ok((
        polys,
        mesh.face_attributes()
            .clone()
            .without_column("polygon")
            .take(&first),
    ))
}

const NULL_NAME: &[u8] = b"%null";
const EMPTY_NAME: &[u8] = b"%empty";

pub(crate) fn percent_decode(raw: &[u8]) -> String {
    let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    let (mut out, mut i) = (Vec::with_capacity(raw.len()), 0);
    while i < raw.len() {
        if raw[i] == b'%'
            && let (Some(h), Some(l)) = (
                raw.get(i + 1).copied().and_then(hex),
                raw.get(i + 2).copied().and_then(hex),
            )
        {
            out.push(h << 4 | l);
            i += 3;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    lossy(&out).into_owned()
}

/// Inverse of `encode_name`; `None` is a null name.
pub(crate) fn decode_name(raw: &[u8]) -> Option<String> {
    match raw {
        NULL_NAME => None,
        EMPTY_NAME => Some(String::new()),
        _ => Some(percent_decode(raw)),
    }
}

/// Writes a name that reads back exactly from a line whose outer whitespace is
/// trimmed: `%`, `#`, control bytes, a trailing `\`, outer spaces and, with
/// `single_spaces`, every space next to another space are written as `%XX`.
pub(crate) fn encode_name(name: Option<&str>, single_spaces: bool, out: &mut Vec<u8>) {
    let Some(name) = name else {
        out.extend_from_slice(NULL_NAME);
        return;
    };
    if name.is_empty() {
        out.extend_from_slice(EMPTY_NAME);
        return;
    }
    let b = name.as_bytes();
    let last = b.len() - 1;
    for (i, &c) in b.iter().enumerate() {
        let raw = match c {
            b'%' | b'#' | 0..=0x1f | 0x7f => false,
            b' ' => i > 0 && i < last && !(single_spaces && (b[i - 1] == b' ' || b[i + 1] == b' ')),
            b'\\' => i < last,
            _ => true,
        };
        if raw {
            out.push(c);
        } else {
            let _ = write!(out, "%{c:02X}");
        }
    }
}
