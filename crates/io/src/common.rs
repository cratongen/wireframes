use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Write;
use std::ops::Range;

use rayon::prelude::*;
use wireframes_core::{Column, ColumnData, Mesh, Result, Table};

use crate::ply::regenerated_by_reader;
use crate::{DataRef, Format, WriteOptions};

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

const FX_K: u64 = 0x517cc1b727220a95;

#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline(always)]
    fn add_to_hash(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let v = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_to_hash(v);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let v = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add_to_hash(v);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let v = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            self.add_to_hash(v);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(b as u64);
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(i as u64);
    }

    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(i as u64);
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub(crate) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(crate) type FxHashSet<K> = HashSet<K, FxBuildHasher>;

#[inline]
pub(crate) fn fx_map_with_capacity<K, V>(cap: usize) -> FxHashMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, FxBuildHasher::default())
}

#[inline]
pub(crate) fn fx_set_with_capacity<K>(cap: usize) -> FxHashSet<K> {
    HashSet::with_capacity_and_hasher(cap, FxBuildHasher::default())
}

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
            #[inline(always)]
            fn from_endian(b: &[u8], big: bool) -> Self {
                let a = b.try_into().expect("sized slice");
                if big { <$t>::from_be_bytes(a) } else { <$t>::from_le_bytes(a) }
            }
            #[inline(always)]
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

#[inline]
pub(crate) fn count_newlines(b: &[u8]) -> u64 {
    const NL: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const EVEN_MASK: u64 = 0x00FF_00FF_00FF_00FF;
    const EVEN_MUL: u64 = 0x0001_0001_0001_0001;
    #[inline(always)]
    fn hsum(acc: u64) -> u64 {
        let even = (acc & EVEN_MASK).wrapping_mul(EVEN_MUL) >> 48;
        let odd = ((acc >> 8) & EVEN_MASK).wrapping_mul(EVEN_MUL) >> 48;
        even + odd
    }
    let mut total = 0u64;
    let mut chunks = b.chunks_exact(8);
    let mut acc = 0u64;
    let mut n = 0u32;
    for c in chunks.by_ref() {
        let w = u64::from_ne_bytes(c.try_into().unwrap()) ^ NL;
        let eq = (w.wrapping_sub(LO) & !w & HI) >> 7;
        acc += eq;
        n += 1;
        if n == 255 {
            total += hsum(acc);
            acc = 0;
            n = 0;
        }
    }
    total += hsum(acc);
    for &c in chunks.remainder() {
        total += u64::from(c == b'\n');
    }
    total
}

#[inline]
pub(crate) fn find_byte(b: &[u8], needle: u8) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let pat = LO.wrapping_mul(needle as u64);
    let mut i = 0;
    let len = b.len();
    while i + 8 <= len {
        let w = u64::from_le_bytes(b[i..i + 8].try_into().unwrap()) ^ pat;
        let m = w.wrapping_sub(LO) & !w & HI;
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < len {
        if b[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
pub(crate) fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    let (&first, rest) = match n.split_first() {
        Some(x) => x,
        None => return Some(0),
    };
    if n.len() > h.len() {
        return None;
    }
    let last_start = h.len() - n.len();
    let mut pos = 0;
    while pos <= last_start {
        let off = find_byte(&h[pos..=last_start], first)?;
        let at = pos + off;
        if &h[at + 1..at + n.len()] == rest {
            return Some(at);
        }
        pos = at + 1;
    }
    None
}

#[derive(Clone, Copy)]
pub(crate) struct Scanner<'a> {
    pub b: &'a [u8],
    pub pos: usize,
    base_pos: usize,
    base_line: u64,
}

impl<'a> Scanner<'a> {
    #[inline]
    pub(crate) fn new(b: &'a [u8]) -> Self {
        Self::at(b, 0, 1)
    }

    #[inline]
    pub(crate) fn at(b: &'a [u8], pos: usize, line: u64) -> Self {
        Self {
            b,
            pos,
            base_pos: pos,
            base_line: line,
        }
    }

    #[inline]
    pub(crate) fn line(&self) -> u64 {
        self.base_line + count_newlines(&self.b[self.base_pos..self.pos])
    }

    #[inline]
    pub(crate) fn line_at(&self, pos: usize) -> u64 {
        if pos >= self.base_pos {
            self.base_line + count_newlines(&self.b[self.base_pos..pos])
        } else {
            self.base_line - count_newlines(&self.b[pos..self.base_pos])
        }
    }

    #[inline]
    pub(crate) fn sync_line(&mut self) -> u64 {
        if self.base_pos != self.pos {
            self.base_line += count_newlines(&self.b[self.base_pos..self.pos]);
            self.base_pos = self.pos;
        }
        self.base_line
    }

    #[inline]
    pub(crate) fn skip_ws(&mut self) {
        let b = self.b;
        let mut p = self.pos;
        while p < b.len() && b[p].is_ascii_whitespace() {
            p += 1;
        }
        self.pos = p;
    }

    #[inline]
    pub(crate) fn next_token(&mut self) -> Option<&'a [u8]> {
        let b = self.b;
        let mut p = self.pos;
        while p < b.len() && b[p].is_ascii_whitespace() {
            p += 1;
        }
        let start = p;
        while p < b.len() && !b[p].is_ascii_whitespace() {
            p += 1;
        }
        self.pos = p;
        (p > start).then_some(&b[start..p])
    }

    /// The next token, skipping whitespace and `#` comments.
    #[inline]
    pub(crate) fn next_token_skip_hash(&mut self) -> Option<&'a [u8]> {
        let b = self.b;
        let mut p = self.pos;
        loop {
            while p < b.len() && b[p].is_ascii_whitespace() {
                p += 1;
            }
            if p < b.len() && b[p] == b'#' {
                if let Some(off) = find_byte(&b[p..], b'\n') {
                    p += off + 1;
                } else {
                    p = b.len();
                    break;
                }
            } else {
                break;
            }
        }
        let start = p;
        while p < b.len() && !b[p].is_ascii_whitespace() && b[p] != b'#' {
            p += 1;
        }
        self.pos = p;
        (p > start).then_some(&b[start..p])
    }

    /// Reads the next raw line (without `\r\n` or `\n`) and advances line count.
    /// Callers tracking 1-based line numbers from line 1 should start at `line: 0`.
    #[inline]
    pub(crate) fn raw_line(&mut self) -> Option<&'a [u8]> {
        if self.pos >= self.b.len() {
            return None;
        }
        if self.base_pos != self.pos {
            self.base_line += count_newlines(&self.b[self.base_pos..self.pos]);
            self.base_pos = self.pos;
        }
        let rest = &self.b[self.pos..];
        let (line, adv) = match find_byte(rest, b'\n') {
            Some(i) => (&rest[..i], i + 1),
            None => (rest, rest.len()),
        };
        self.pos += adv;
        self.base_pos = self.pos;
        self.base_line += 1;
        Some(line.strip_suffix(b"\r").unwrap_or(line))
    }

    /// The next non-empty, `#`-comment-stripped, trimmed line with its line number.
    #[inline]
    pub(crate) fn next_content_line(&mut self) -> Option<(u64, &'a [u8])> {
        while let Some(line) = self.raw_line() {
            let line = strip_comment(line).trim_ascii();
            if !line.is_empty() {
                return Some((self.base_line, line));
            }
        }
        None
    }

    #[inline]
    pub(crate) fn rest_of_line(&mut self, consume_nl: bool) -> &'a [u8] {
        let rest = &self.b[self.pos..];
        let (line, adv) = match find_byte(rest, b'\n') {
            Some(i) => (&rest[..i], if consume_nl { i + 1 } else { i }),
            None => (rest, rest.len()),
        };
        self.pos += adv;
        line.trim_ascii()
    }

    #[inline]
    pub(crate) fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.b.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    #[inline]
    pub(crate) fn read_endian<T: FromBytes>(&mut self, big: bool) -> Option<T> {
        Some(T::from_endian(self.take(T::SIZE)?, big))
    }

    #[inline]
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
    #[inline(always)]
    pub(crate) fn f64(self) -> f64 {
        match self {
            Num::I(i) => i as f64,
            Num::F(x) => x,
        }
    }
}

impl Ty {
    #[inline]
    pub(crate) fn size(self) -> usize {
        match self {
            Ty::I8 | Ty::U8 => 1,
            Ty::I16 | Ty::U16 => 2,
            Ty::I32 | Ty::U32 | Ty::F32 => 4,
            Ty::I64 | Ty::U64 | Ty::F64 => 8,
        }
    }

    #[inline]
    pub(crate) fn is_float(self) -> bool {
        matches!(self, Ty::F32 | Ty::F64)
    }

    #[inline]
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

#[inline(always)]
pub(crate) fn canon_f64_bits(x: f64) -> u64 {
    let b = x.to_bits();
    if b == 0x8000_0000_0000_0000 { 0 } else { b }
}

#[inline(always)]
pub(crate) fn canon_f32_bits(x: f32) -> u32 {
    let b = x.to_bits();
    if b == 0x8000_0000 { 0 } else { b }
}

/// Exact weld: points with bitwise equal coordinates (after mapping `-0.0` to
/// `+0.0`) share one vertex, numbered and valued by first appearance.
#[derive(Default)]
pub(crate) struct Welder {
    ids: FxHashMap<[u64; 3], u32>,
    pub verts: Vec<[f64; 3]>,
}

impl Welder {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            ids: fx_map_with_capacity(n),
            verts: Vec::with_capacity(n),
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, p: [f64; 3]) -> u32 {
        let key = [
            canon_f64_bits(p[0]),
            canon_f64_bits(p[1]),
            canon_f64_bits(p[2]),
        ];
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

/// Exact weld for `f32` coordinates using 12-byte `[u32; 3]` keys.
#[derive(Default)]
pub(crate) struct Welder32 {
    ids: FxHashMap<[u32; 3], u32>,
    pub verts: Vec<[f64; 3]>,
}

impl Welder32 {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            ids: fx_map_with_capacity(n),
            verts: Vec::with_capacity(n),
        }
    }

    #[inline(always)]
    pub(crate) fn insert_f32_bits(&mut self, key: [u32; 3], raw: [u32; 3]) -> u32 {
        match self.ids.entry(key) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let id = self.verts.len() as u32;
                self.verts.push([
                    f32::from_bits(raw[0]) as f64,
                    f32::from_bits(raw[1]) as f64,
                    f32::from_bits(raw[2]) as f64,
                ]);
                *e.insert(id)
            }
        }
    }

    #[inline(always)]
    pub(crate) fn insert_f32(&mut self, p: [f32; 3]) -> u32 {
        let raw = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let key = [
            if raw[0] == 0x8000_0000 { 0 } else { raw[0] },
            if raw[1] == 0x8000_0000 { 0 } else { raw[1] },
            if raw[2] == 0x8000_0000 { 0 } else { raw[2] },
        ];
        self.insert_f32_bits(key, raw)
    }
}

/// Triangles fanned from polygons, with optional source index of each triangle
/// and a lazily allocated `polygon` id column when some polygon has >3 corners.
#[derive(Default)]
pub(crate) struct PolygonFan {
    pub tris: Vec<[u32; 3]>,
    pub source: Vec<u32>,
    track_source: bool,
    ids: Vec<i64>,
    next: i64,
    wide: bool,
    pub skipped: usize,
}

impl PolygonFan {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            tris: Vec::with_capacity(n),
            source: Vec::new(),
            track_source: false,
            ids: Vec::new(),
            next: 0,
            wide: false,
            skipped: 0,
        }
    }

    pub(crate) fn with_source(n: usize) -> Self {
        Self {
            tris: Vec::with_capacity(n),
            source: Vec::with_capacity(n),
            track_source: true,
            ids: Vec::new(),
            next: 0,
            wide: false,
            skipped: 0,
        }
    }

    #[inline]
    pub(crate) fn push_tri(&mut self, tri: [u32; 3], source: u32) {
        self.tris.push(tri);
        if self.track_source {
            self.source.push(source);
        }
        if self.wide {
            self.ids.push(self.next);
        }
        self.next += 1;
    }

    /// Returns the number of triangles added; fewer than 3 corners increments
    /// `skipped` and adds none.
    #[inline]
    pub(crate) fn push(&mut self, corners: &[u32], source: u32) -> usize {
        let len = corners.len();
        if len < 3 {
            self.skipped += 1;
            return 0;
        }
        if len == 3 {
            self.push_tri([corners[0], corners[1], corners[2]], source);
            return 1;
        }
        if !self.wide {
            self.wide = true;
            let prev = self.tris.len();
            self.ids.reserve(prev + len - 2);
            self.ids.extend(0..prev as i64);
        }
        for k in 1..len - 1 {
            self.tris.push([corners[0], corners[k], corners[k + 1]]);
            if self.track_source {
                self.source.push(source);
            }
            self.ids.push(self.next);
        }
        self.next += 1;
        len - 2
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
            self.push_tri(t, source);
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

/// Fast ASCII `u32` parser matching `str::parse::<u32>()`.
#[inline]
pub(crate) fn parse_u32_bytes(b: &[u8]) -> Option<u32> {
    let b = b.strip_prefix(b"+").unwrap_or(b);
    if b.is_empty() {
        return None;
    }
    if b.len() <= 9 {
        let mut acc = 0u32;
        for &c in b {
            let d = c.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            acc = acc * 10 + d as u32;
        }
        return Some(acc);
    }
    let mut acc = 0u32;
    for &c in b {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as u32)?;
    }
    Some(acc)
}

/// Fast ASCII `usize` parser matching `str::parse::<usize>()`.
#[inline]
pub(crate) fn parse_usize_bytes(b: &[u8]) -> Option<usize> {
    let b = b.strip_prefix(b"+").unwrap_or(b);
    if b.is_empty() {
        return None;
    }
    if b.len() <= 18 {
        let mut acc = 0u64;
        for &c in b {
            let d = c.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            acc = acc * 10 + d as u64;
        }
        return usize::try_from(acc).ok();
    }
    let mut acc = 0usize;
    for &c in b {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as usize)?;
    }
    Some(acc)
}

/// Fast ASCII `i64` parser matching `str::parse::<i64>()`.
#[inline]
pub(crate) fn parse_i64_bytes(b: &[u8]) -> Option<i64> {
    let (&first, rest) = b.split_first()?;
    let (neg, digits) = match first {
        b'-' => (true, rest),
        b'+' => (false, rest),
        _ => (false, b),
    };
    if digits.is_empty() {
        return None;
    }
    if digits.len() <= 18 {
        let mut acc = 0u64;
        for &c in digits {
            let d = c.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            acc = acc * 10 + d as u64;
        }
        return Some(if neg {
            acc.wrapping_neg() as i64
        } else {
            acc as i64
        });
    }
    let limit = if neg {
        (i64::MAX as u64) + 1
    } else {
        i64::MAX as u64
    };
    let mut acc = 0u64;
    for &c in digits {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as u64)?;
        if acc > limit {
            return None;
        }
    }
    Some(if neg {
        acc.wrapping_neg() as i64
    } else {
        acc as i64
    })
}

/// Exact powers of 10 representable with zero rounding error in IEEE-754 `f64`.
const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Fast exact ASCII `f64` parser, bit-identical to `str::parse::<f64>()`.
/// Uses single-rounding Clinger fast path when significant digits <= 15 and
/// decimal exponent is within `[-22, 22]`, falling back to `str::parse::<f64>`.
#[inline]
pub(crate) fn parse_f64_bytes(b: &[u8]) -> Option<f64> {
    if b.is_empty() {
        return None;
    }
    let mut i = 0;
    let neg = match b[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    if i >= b.len() {
        return None;
    }
    let mut mant: u64 = 0;
    let mut sig: usize = 0;
    let mut seen_digit = false;
    let mut exp: i32 = 0;

    while i < b.len() {
        let d = b[i].wrapping_sub(b'0');
        if d <= 9 {
            seen_digit = true;
            if mant != 0 || d != 0 {
                sig += 1;
                if sig > 15 {
                    return std::str::from_utf8(b).ok()?.parse::<f64>().ok();
                }
                mant = mant * 10 + d as u64;
            }
            i += 1;
        } else {
            break;
        }
    }

    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() {
            let d = b[i].wrapping_sub(b'0');
            if d <= 9 {
                seen_digit = true;
                exp = exp.saturating_sub(1);
                if mant != 0 || d != 0 {
                    sig += 1;
                    if sig > 15 {
                        return std::str::from_utf8(b).ok()?.parse::<f64>().ok();
                    }
                    mant = mant * 10 + d as u64;
                }
                i += 1;
            } else {
                break;
            }
        }
    }

    if !seen_digit {
        return std::str::from_utf8(b).ok()?.parse::<f64>().ok();
    }

    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i >= b.len() {
            return None;
        }
        let eneg = match b[i] {
            b'-' => {
                i += 1;
                true
            }
            b'+' => {
                i += 1;
                false
            }
            _ => false,
        };
        if i >= b.len() || !b[i].is_ascii_digit() {
            return None;
        }
        let mut e: i32 = 0;
        while i < b.len() {
            let d = b[i].wrapping_sub(b'0');
            if d <= 9 {
                if e < 10_000 {
                    e = e * 10 + d as i32;
                }
                i += 1;
            } else {
                return std::str::from_utf8(b).ok()?.parse::<f64>().ok();
            }
        }
        exp = if eneg {
            exp.saturating_sub(e)
        } else {
            exp.saturating_add(e)
        };
    }

    if i != b.len() {
        return std::str::from_utf8(b).ok()?.parse::<f64>().ok();
    }

    if mant == 0 {
        return Some(if neg { -0.0 } else { 0.0 });
    }

    if (-22..=22).contains(&exp) {
        let v = if exp >= 0 {
            (mant as f64) * POW10[exp as usize]
        } else {
            (mant as f64) / POW10[(-exp) as usize]
        };
        return Some(if neg { -v } else { v });
    }

    std::str::from_utf8(b).ok()?.parse::<f64>().ok()
}

#[inline]
pub(crate) fn parse_int_lenient_bytes(b: &[u8]) -> Option<i64> {
    parse_i64_bytes(b).or_else(|| parse_f64_bytes(b).and_then(f64_to_i64))
}

const DEC_DIGITS_LUT: &[u8; 200] = b"\
    0001020304050607080910111213141516171819\
    2021222324252627282930313233343536373839\
    4041424344454647484950515253545556575859\
    6061626364656667686970717273747576777879\
    8081828384858687888990919293949596979899";

#[inline]
pub(crate) fn push_u64(out: &mut Vec<u8>, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut pos = 20;
    while v >= 100 {
        let rem = (v % 100) as usize * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_LUT[rem];
        buf[pos + 1] = DEC_DIGITS_LUT[rem + 1];
    }
    if v >= 10 {
        let rem = v as usize * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_LUT[rem];
        buf[pos + 1] = DEC_DIGITS_LUT[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + v as u8;
    }
    out.extend_from_slice(&buf[pos..]);
}

#[inline]
pub(crate) fn push_u32(out: &mut Vec<u8>, v: u32) {
    push_u64(out, v as u64);
}

#[inline]
pub(crate) fn push_usize(out: &mut Vec<u8>, v: usize) {
    push_u64(out, v as u64);
}

#[inline]
pub(crate) fn push_i64(out: &mut Vec<u8>, v: i64) {
    if v < 0 {
        out.push(b'-');
        push_u64(out, v.unsigned_abs());
    } else {
        push_u64(out, v as u64);
    }
}

struct StackFmt {
    buf: [u8; 32],
    len: usize,
}

impl StackFmt {
    #[inline(always)]
    fn new() -> Self {
        Self {
            buf: [0u8; 32],
            len: 0,
        }
    }

    #[inline(always)]
    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl std::fmt::Write for StackFmt {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        let end = self.len + bytes.len();
        if end > self.buf.len() {
            return Err(std::fmt::Error);
        }
        self.buf[self.len..end].copy_from_slice(bytes);
        self.len = end;
        Ok(())
    }
}

/// Zero-alloc `f64` formatter matching `fmt_f64` (`nan`/`inf`/`-inf` for
/// non-finite, Rust `{x:?}` shortest round-trip for finite).
#[inline]
pub(crate) fn push_f64(out: &mut Vec<u8>, x: f64) {
    if x.is_finite() {
        if x == 0.0 {
            if x.is_sign_negative() {
                out.extend_from_slice(b"-0.0");
            } else {
                out.extend_from_slice(b"0.0");
            }
            return;
        }
        if x.fract() == 0.0 && x.abs() <= 1_000_000_000.0 {
            push_i64(out, x as i64);
            out.extend_from_slice(b".0");
            return;
        }
        let mut buf = StackFmt::new();
        let _ = std::fmt::Write::write_fmt(&mut buf, format_args!("{x:?}"));
        out.extend_from_slice(buf.as_bytes());
    } else if x.is_nan() {
        out.extend_from_slice(b"nan");
    } else if x > 0.0 {
        out.extend_from_slice(b"inf");
    } else {
        out.extend_from_slice(b"-inf");
    }
}

#[inline]
pub(crate) fn push_xyz(out: &mut Vec<u8>, p: &[f64; 3]) {
    push_f64(out, p[0]);
    out.push(b' ');
    push_f64(out, p[1]);
    out.push(b' ');
    push_f64(out, p[2]);
}

/// Deterministic parallel chunk formatter. Splits `0..total` into fixed chunks
/// of size `chunk_size` so output bytes are thread-count-independent.
pub(crate) fn par_format_into(
    out: &mut Vec<u8>,
    total: usize,
    chunk_size: usize,
    est_bytes_per_item: usize,
    f: impl Fn(&mut Vec<u8>, Range<usize>) + Sync,
) {
    if total < chunk_size * 2 {
        out.reserve(total.saturating_mul(est_bytes_per_item));
        f(out, 0..total);
        return;
    }
    let n_chunks = total.div_ceil(chunk_size);
    let chunks: Vec<Vec<u8>> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(total);
            let mut buf = Vec::with_capacity((end - start).saturating_mul(est_bytes_per_item));
            f(&mut buf, start..end);
            buf
        })
        .collect();
    let total_bytes: usize = chunks.iter().map(Vec::len).sum();
    out.reserve(total_bytes);
    for c in chunks {
        out.extend_from_slice(&c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn all_finite_f32_avx2(vals: &[f32]) -> bool {
    use std::arch::x86_64::*;
    let exp_mask = _mm256_set1_epi32(0x7F80_0000u32 as i32);
    let mut acc = _mm256_setzero_si256();
    let mut chunks = vals.chunks_exact(8);
    for c in chunks.by_ref() {
        let v = unsafe { _mm256_loadu_si256(c.as_ptr().cast()) };
        let masked = _mm256_and_si256(v, exp_mask);
        let nonfin = _mm256_cmpeq_epi32(masked, exp_mask);
        acc = _mm256_or_si256(acc, nonfin);
    }
    if _mm256_movemask_epi8(acc) != 0 {
        return false;
    }
    chunks.remainder().iter().all(|x| x.is_finite())
}

pub(crate) fn all_finite_f32(vals: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if vals.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { all_finite_f32_avx2(vals) };
    }
    vals.iter().all(|x| x.is_finite())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn all_finite_f64_avx2(vals: &[f64]) -> bool {
    use std::arch::x86_64::*;
    let exp_mask = _mm256_set1_epi64x(0x7FF0_0000_0000_0000u64 as i64);
    let mut acc = _mm256_setzero_si256();
    let mut chunks = vals.chunks_exact(4);
    for c in chunks.by_ref() {
        let v = unsafe { _mm256_loadu_si256(c.as_ptr().cast()) };
        let masked = _mm256_and_si256(v, exp_mask);
        let nonfin = _mm256_cmpeq_epi64(masked, exp_mask);
        acc = _mm256_or_si256(acc, nonfin);
    }
    if _mm256_movemask_epi8(acc) != 0 {
        return false;
    }
    chunks.remainder().iter().all(|x| x.is_finite())
}

pub(crate) fn all_finite_f64(vals: &[f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if vals.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { all_finite_f64_avx2(vals) };
    }
    vals.iter().all(|x| x.is_finite())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bswap_4_avx2(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let mask = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let mut i = 0;
    let n = src.len();
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(src.as_ptr().add(i).cast()) };
        let s = _mm256_shuffle_epi8(v, mask);
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), s) };
        i += 32;
    }
    while i + 4 <= n {
        dst[i] = src[i + 3];
        dst[i + 1] = src[i + 2];
        dst[i + 2] = src[i + 1];
        dst[i + 3] = src[i];
        i += 4;
    }
}

pub(crate) fn bswap_4_bytes(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(src.len() % 4, 0);
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe { bswap_4_avx2(src, dst) };
        return;
    }
    for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        d[0] = s[3];
        d[1] = s[2];
        d[2] = s[1];
        d[3] = s[0];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bswap_8_avx2(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let mask = _mm256_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13,
        12, 11, 10, 9, 8,
    );
    let mut i = 0;
    let n = src.len();
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(src.as_ptr().add(i).cast()) };
        let s = _mm256_shuffle_epi8(v, mask);
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), s) };
        i += 32;
    }
    while i + 8 <= n {
        for k in 0..8 {
            dst[i + k] = src[i + 7 - k];
        }
        i += 8;
    }
}

pub(crate) fn bswap_8_bytes(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(src.len() % 8, 0);
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe { bswap_8_avx2(src, dst) };
        return;
    }
    for (s, d) in src.chunks_exact(8).zip(dst.chunks_exact_mut(8)) {
        d[0] = s[7];
        d[1] = s[6];
        d[2] = s[5];
        d[3] = s[4];
        d[4] = s[3];
        d[5] = s[2];
        d[6] = s[1];
        d[7] = s[0];
    }
}

/// Checks if the mesh has a valid `polygon` column (erroring if present and not Int64).
pub(crate) fn has_polygon_column(mesh: &Mesh) -> Result<bool> {
    Ok(int64_values(mesh.face_attributes(), "polygon")?.is_some())
}

/// Groups 2-triangle polygon fans into quads and leaves triangles and longer
/// fans as individual triangles: `(first_face, corners, n_corners)` with `n_corners` in `{3, 4}`.
pub(crate) fn tris_and_quads(m: &Mesh) -> Result<Vec<(usize, [u32; 4], u8)>> {
    let tris = m.triangles();
    if !has_polygon_column(m)? {
        return Ok(tris
            .iter()
            .enumerate()
            .map(|(f, t)| (f, [t[0], t[1], t[2], 0], 3))
            .collect());
    }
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

#[inline]
pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn unit_or_zero(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 && len.is_finite() {
        v.map(|x| x / len)
    } else {
        [0.0; 3]
    }
}

#[inline]
pub(crate) fn f64_to_i64(x: f64) -> Option<i64> {
    (x.fract() == 0.0 && x.abs() < 9.0e15).then_some(x as i64)
}

pub(crate) fn fits_exact_f64(col: &Column, v: &[i64]) -> bool {
    (0..v.len()).all(|i| !col.is_valid(i) || v[i].unsigned_abs() <= F64_EXACT_INT as u64)
}

pub(crate) fn valid_mask(col: &Column) -> Vec<bool> {
    (0..col.len()).map(|i| col.is_valid(i)).collect()
}

#[inline]
pub(crate) fn tokens(line: &[u8]) -> impl Iterator<Item = &[u8]> {
    line.split(u8::is_ascii_whitespace)
        .filter(|t| !t.is_empty())
}

#[inline]
pub(crate) fn strip_comment(line: &[u8]) -> &[u8] {
    find_byte(line, b'#').map_or(line, |i| &line[..i])
}

#[inline]
pub(crate) fn as_str(tok: &[u8]) -> &str {
    std::str::from_utf8(tok).unwrap_or("")
}

#[inline]
pub(crate) fn lossy(b: &[u8]) -> Cow<'_, str> {
    String::from_utf8_lossy(b)
}

#[inline]
pub(crate) fn parse_coord(tok: &[u8], line: u64) -> Result<f64> {
    let x = parse_f64_bytes(tok)
        .ok_or_else(|| fmt_at!(line, "expected a number, found {:?}", lossy(tok)))?;
    x.is_finite()
        .then_some(x)
        .ok_or_else(|| fmt_at!(line, "coordinate {x} is not finite"))
}

#[inline]
pub(crate) fn parse_coord_lazy(tok: &[u8], line: impl FnOnce() -> u64) -> Result<f64> {
    match parse_f64_bytes(tok) {
        Some(x) if x.is_finite() => Ok(x),
        Some(x) => Err(fmt_at!(line(), "coordinate {x} is not finite")),
        None => Err(fmt_at!(line(), "expected a number, found {:?}", lossy(tok))),
    }
}

#[inline]
pub(crate) fn parse_i64(tok: &[u8], line: u64) -> Result<i64> {
    parse_i64_bytes(tok).ok_or_else(|| fmt_at!(line, "expected an integer, found {:?}", lossy(tok)))
}

#[inline]
pub(crate) fn parse_i64_lazy(tok: &[u8], line: impl FnOnce() -> u64) -> Result<i64> {
    parse_i64_bytes(tok)
        .ok_or_else(|| fmt_at!(line(), "expected an integer, found {:?}", lossy(tok)))
}

const CP1252_HIGH: [char; 32] = [
    '\u{20AC}', '\u{81}', '\u{201A}', '\u{192}', '\u{201E}', '\u{2026}', '\u{2020}', '\u{2021}',
    '\u{2C6}', '\u{2030}', '\u{160}', '\u{2039}', '\u{152}', '\u{8D}', '\u{17D}', '\u{8F}',
    '\u{90}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2022}', '\u{2013}', '\u{2014}',
    '\u{2DC}', '\u{2122}', '\u{161}', '\u{203A}', '\u{153}', '\u{9D}', '\u{17E}', '\u{178}',
];

/// UTF-8 when valid, else Windows-1252 (zero-copy when valid UTF-8).
pub(crate) fn decode_text_cow(b: &[u8]) -> Cow<'_, str> {
    match std::str::from_utf8(b) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(
            b.iter()
                .map(|&c| {
                    if (0x80..=0x9F).contains(&c) {
                        CP1252_HIGH[(c - 0x80) as usize]
                    } else {
                        c as char
                    }
                })
                .collect(),
        ),
    }
}

/// UTF-8 when valid, else Windows-1252.
#[cfg(test)]
pub(crate) fn decode_text(b: &[u8]) -> String {
    decode_text_cow(b).into_owned()
}

pub(crate) fn mesh_only_ref<'a>(data: DataRef<'a>, format: &str) -> Result<Cow<'a, Mesh>> {
    if data.polylines.is_some() || data.points.is_some() || data.grid.is_some() {
        return Err(unsup!(
            "{format} stores only a mesh, not polylines, points or a grid"
        ));
    }
    Ok(data
        .mesh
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
    let round = |x: f64| (x as f32).clamp(-f32::MAX, f32::MAX);
    let mut w = Welder32::with_capacity(m.n_vertices());
    let tris = m
        .triangles()
        .iter()
        .map(|t| t.map(|i| w.insert_f32(m.vertices()[i as usize].map(round))))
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
    let data = DataRef::from_mesh(m);
    let opts = WriteOptions {
        skip_unsupported_columns: true,
        ..WriteOptions::default()
    };
    let back = match format {
        Format::DatamineCsv => crate::datamine_csv::write_ref(data, &opts)
            .and_then(|(pt, tr)| crate::datamine_csv::read(&pt, &tr)),
        _ => format
            .write_ref(data, &opts)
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
    let tris = mesh.triangles();
    let Some((v, c)) = int64_values(mesh.face_attributes(), "polygon")? else {
        return Ok((0..tris.len()).map(|i| i..i + 1).collect());
    };
    let (mut out, mut i) = (Vec::with_capacity(tris.len()), 0);
    while i < tris.len() {
        let mut j = i + 1;
        if c.is_valid(i) {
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

#[inline]
pub(crate) fn polygon_corners(tris: &[[u32; 3]], g: &Range<usize>, out: &mut Vec<u32>) {
    out.clear();
    out.extend_from_slice(&tris[g.start]);
    out.extend(tris[g.start + 1..g.end].iter().map(|t| t[2]));
}

const NULL_NAME: &[u8] = b"%null";
const EMPTY_NAME: &[u8] = b"%empty";

pub(crate) fn percent_decode(raw: &[u8]) -> String {
    if find_byte(raw, b'%').is_none() {
        return lossy(raw).into_owned();
    }
    let hex = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Data, WriteOptions, datamine_csv, dxf, medit, msh, obj, off, ply, stl, vtk, vtu};

    #[test]
    fn fast_parsers_match_stdlib_on_edge_cases() {
        let f64_cases = [
            "0",
            "-0",
            "+0.0",
            "-0.0",
            "1",
            "-42",
            "0.5",
            ".5",
            "5.",
            "-0.000012345678901234",
            "123456789012345",
            "1234567890123456",
            "1.2345678901234567",
            "1e22",
            "1e-22",
            "1e23",
            "1e-23",
            "9.007199254740991e15",
            "1e-308",
            "5e-324",
            "1.7976931348623157e308",
            "0e99999",
            "-0.e5",
            "inf",
            "-inf",
            "nan",
            "NaN",
            "",
            ".",
            "+",
            "-",
            "1e",
            "1e+",
            "1.2.3",
            "abc",
        ];
        for s in f64_cases {
            let got = parse_f64_bytes(s.as_bytes());
            let want = s.parse::<f64>().ok();
            match (got, want) {
                (Some(a), Some(b)) if a.is_nan() && b.is_nan() => {}
                (Some(a), Some(b)) => assert_eq!(a.to_bits(), b.to_bits(), "input={s:?}"),
                (None, None) => {}
                _ => panic!("mismatch for {s:?}: got {got:?}, want {want:?}"),
            }
        }

        let i64_cases = [
            "0",
            "-0",
            "+42",
            "-42",
            "9223372036854775807",
            "-9223372036854775808",
            "9223372036854775808",
            "-9223372036854775809",
            "00000000000000000000123",
            "",
            "+",
            "-",
            "12a",
        ];
        for s in i64_cases {
            assert_eq!(
                parse_i64_bytes(s.as_bytes()),
                s.parse::<i64>().ok(),
                "{s:?}"
            );
        }

        let u32_cases = ["0", "+7", "4294967295", "4294967296", "", "-", "1a"];
        for s in u32_cases {
            assert_eq!(
                parse_u32_bytes(s.as_bytes()),
                s.parse::<u32>().ok(),
                "{s:?}"
            );
        }
    }

    #[test]
    fn fast_formatters_and_simd_helpers() {
        for x in [
            0.0,
            -0.0,
            1.0,
            -42.0,
            1e9,
            -1e9,
            1e10,
            std::f64::consts::PI,
            -1.2345678901234567e-12,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let mut buf = Vec::new();
            push_f64(&mut buf, x);
            let s = std::str::from_utf8(&buf).unwrap();
            let back: f64 = s.parse().unwrap();
            if x.is_nan() {
                assert!(back.is_nan());
            } else {
                assert_eq!(back.to_bits(), x.to_bits(), "x={x:?}, formatted={s:?}");
            }
        }

        let mut f32s: Vec<f32> = (0..100).map(|i| i as f32 * 0.25 - 10.0).collect();
        assert!(all_finite_f32(&f32s));
        f32s[73] = f32::INFINITY;
        assert!(!all_finite_f32(&f32s));

        let mut f64s: Vec<f64> = (0..100).map(|i| i as f64 * 0.25 - 10.0).collect();
        assert!(all_finite_f64(&f64s));
        f64s[67] = f64::NAN;
        assert!(!all_finite_f64(&f64s));

        let src4: Vec<u8> = (0..100u32).flat_map(|x| x.to_be_bytes()).collect();
        let mut dst4 = vec![0u8; src4.len()];
        bswap_4_bytes(&src4, &mut dst4);
        let want4: Vec<u8> = (0..100u32).flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(dst4, want4);

        let src8: Vec<u8> = (0..100u64).flat_map(|x| x.to_be_bytes()).collect();
        let mut dst8 = vec![0u8; src8.len()];
        bswap_8_bytes(&src8, &mut dst8);
        let want8: Vec<u8> = (0..100u64).flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(dst8, want8);

        let text = b"line1\nline2\n".repeat(300);
        assert_eq!(count_newlines(&text), 600);
        assert_eq!(count_newlines(&vec![b'\n'; 5003]), 5003);
        assert_eq!(
            find(b"0123456789abcdef<AppendedData>", b"<AppendedData"),
            Some(16)
        );
    }

    #[test]
    fn large_mesh_exercises_parallel_avx2_and_multiblock_zlib_deterministically() {
        let mesh = wireframes_core::fixtures::torus(100, 60);
        assert_eq!(mesh.n_faces(), 12_000);
        let data = Data {
            mesh: Some(mesh),
            ..Data::default()
        };

        let run = || {
            let bin = WriteOptions::default();
            let asc = WriteOptions {
                ascii: true,
                ..WriteOptions::default()
            };
            let z = WriteOptions {
                zlib: true,
                ..WriteOptions::default()
            };
            let outs = vec![
                stl::write(&data, &bin).unwrap(),
                stl::write(&data, &asc).unwrap(),
                obj::write(&data, &bin).unwrap(),
                off::write(&data, &bin).unwrap(),
                ply::write(&data, &bin).unwrap(),
                ply::write(&data, &asc).unwrap(),
                msh::write(&data, &bin).unwrap(),
                medit::write(&data, &bin).unwrap(),
                vtk::write(&data, &bin).unwrap(),
                vtu::write(&data, &bin).unwrap(),
                vtu::write(&data, &z).unwrap(),
                dxf::write(&data, &bin).unwrap(),
            ];
            let (pt, tr) = datamine_csv::write(&data, &bin).unwrap();
            assert_eq!(stl::read(&outs[0]).unwrap().mesh.unwrap().n_faces(), 12_000);
            assert_eq!(stl::read(&outs[1]).unwrap().mesh.unwrap().n_faces(), 12_000);
            assert_eq!(obj::read(&outs[2]).unwrap().mesh.unwrap().n_faces(), 12_000);
            assert_eq!(off::read(&outs[3]).unwrap().mesh.unwrap().n_faces(), 12_000);
            assert_eq!(ply::read(&outs[4]).unwrap().mesh.unwrap().n_faces(), 12_000);
            assert_eq!(ply::read(&outs[5]).unwrap().mesh.unwrap().n_faces(), 12_000);
            assert_eq!(msh::read(&outs[6]).unwrap().mesh.unwrap().n_faces(), 12_000);
            assert_eq!(
                medit::read(&outs[7]).unwrap().mesh.unwrap().n_faces(),
                12_000
            );
            assert_eq!(vtk::read(&outs[8]).unwrap().mesh.unwrap().n_faces(), 12_000);
            assert_eq!(vtu::read(&outs[9]).unwrap().mesh.unwrap().n_faces(), 12_000);
            assert_eq!(
                vtu::read(&outs[10]).unwrap().mesh.unwrap().n_faces(),
                12_000
            );
            assert_eq!(
                dxf::read(&outs[11]).unwrap().mesh.unwrap().n_faces(),
                12_000
            );
            assert_eq!(
                datamine_csv::read(&pt, &tr)
                    .unwrap()
                    .mesh
                    .unwrap()
                    .n_faces(),
                12_000
            );
            (outs, pt, tr)
        };

        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(run);
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(run);
        assert_eq!(one, four);
    }
}
