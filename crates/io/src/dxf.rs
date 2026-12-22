//! AutoCAD DXF: group-code reader for ASCII and binary files, hand-written
//! ASCII R2000 writer.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;

use wireframes_core::{Column, ColumnData, Error, PointSet, Polylines, Result, Table};

use crate::common::{
    FxHashMap, PolygonFan, Scanner, Welder, check_allowed_columns, cross, decode_text_cow, find,
    find_byte, fmt_at, fmt_err, fx_map_with_capacity, fx_set_with_capacity, has_polygon_column,
    invalid, par_format_into, parse_f64_bytes, parse_i64_bytes, parse_int_lenient_bytes, push_f64,
    push_i64, push_usize, tris_and_quads, unit_or_zero, unsup, unsupported_column,
};
use crate::{Data, DataRef, DxfEntity, WriteOptions};

/// AC1021 (AutoCAD 2007) and later store text as UTF-8; earlier versions use a code page.
fn utf8_only(b: &[u8]) -> bool {
    let Some(i) = find(b, b"$ACADVER") else {
        return false;
    };
    b[i + 8..b.len().min(i + 48)]
        .windows(6)
        .find(|w| w.starts_with(b"AC") && w[2..].iter().all(u8::is_ascii_digit))
        .is_some_and(|v| v >= &b"AC1021"[..])
}

fn dxf_text_cow(b: &[u8], utf8_only: bool) -> Result<Cow<'_, str>> {
    if !utf8_only {
        return Ok(decode_text_cow(b));
    }
    std::str::from_utf8(b)
        .map(Cow::Borrowed)
        .map_err(|_| Error::format("dxf from AC1021 on must be UTF-8, but the text is not"))
}

#[cfg(test)]
fn dxf_text(b: &[u8], utf8_only: bool) -> Result<String> {
    dxf_text_cow(b, utf8_only).map(Cow::into_owned)
}

/// Replaces AutoCAD `\U+XXXX` escapes in one left-to-right pass, so a decoded
/// backslash never starts another escape. Borrows when no `\` is present.
fn unescape_unicode_cow(s: &str) -> Cow<'_, str> {
    if find_byte(s.as_bytes(), b'\\').is_none() {
        return Cow::Borrowed(s);
    }
    let (mut out, mut rest) = (String::with_capacity(s.len()), s);
    while let Some(i) = find_byte(rest.as_bytes(), b'\\') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        if let Some(c) = tail
            .get(1..7)
            .filter(|t| {
                t.as_bytes()[..2].eq_ignore_ascii_case(b"u+")
                    && t[2..].bytes().all(|b| b.is_ascii_hexdigit())
            })
            .and_then(|t| u32::from_str_radix(&t[2..], 16).ok())
            .and_then(char::from_u32)
        {
            out.push(c);
            rest = &tail[7..];
        } else {
            out.push('\\');
            rest = &tail[1..];
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

#[cfg(test)]
fn unescape_unicode(s: &str) -> String {
    unescape_unicode_cow(s).into_owned()
}

/// The inverse of `unescape_unicode` for a layer name: backslashes, edge spaces
/// and anything outside printable ASCII become `\U+XXXX`, so the name survives
/// the reader's trimming and an R2000 code page.
fn escape_layer<'a>(l: &'a str, what: &str) -> Result<Cow<'a, str>> {
    if l.is_empty() || l.contains(['\n', '\r']) {
        return Err(invalid!("{what} layer {l:?} is not a valid dxf layer name"));
    }
    let b = l.as_bytes();
    let needs_escape = b[0] == b' '
        || b[b.len() - 1] == b' '
        || b.iter()
            .any(|&c| c == b'\\' || !(c.is_ascii_graphic() || c == b' '));
    if !needs_escape {
        return Ok(Cow::Borrowed(l));
    }
    let n = l.chars().count();
    let mut out = String::with_capacity(l.len() + 8);
    for (i, c) in l.chars().enumerate() {
        let edge = c == ' ' && (i == 0 || i + 1 == n);
        if c == '\\' || edge || !(c.is_ascii_graphic() || c == ' ') {
            if c as u32 > 0xFFFF {
                return Err(invalid!(
                    "{what} layer {l:?} has {c:?}, outside what dxf \\U+XXXX escapes can hold"
                ));
            }
            let _ = write!(out, "\\U+{:04X}", c as u32);
        } else {
            out.push(c);
        }
    }
    Ok(Cow::Owned(out))
}

fn fmt_f64_str(x: f64) -> String {
    let mut v = Vec::with_capacity(24);
    push_f64(&mut v, x);
    String::from_utf8(v).unwrap()
}

enum RawVal<'a> {
    Text(&'a str),
    Float(f64),
    Int(i64),
    Owned(String),
}

struct RawGroup<'a> {
    code: i32,
    val: RawVal<'a>,
    line: Option<u64>,
}

impl<'a> RawGroup<'a> {
    fn err(&self, m: impl Into<String>) -> Error {
        match self.line {
            Some(l) => Error::format_at(l, m),
            None => Error::format(m),
        }
    }

    #[inline]
    fn as_str_unescaped(&self) -> Cow<'a, str> {
        match &self.val {
            RawVal::Text(s) => unescape_unicode_cow(s),
            RawVal::Owned(s) => Cow::Owned(unescape_unicode_cow(s).into_owned()),
            RawVal::Float(x) => Cow::Owned(fmt_f64_str(*x)),
            RawVal::Int(i) => Cow::Owned(i.to_string()),
        }
    }

    #[inline]
    fn eq_str(&self, target: &str) -> bool {
        match &self.val {
            RawVal::Text(s) => {
                if find_byte(s.as_bytes(), b'\\').is_none() {
                    *s == target
                } else {
                    unescape_unicode_cow(s) == target
                }
            }
            RawVal::Owned(s) => unescape_unicode_cow(s) == target,
            RawVal::Float(_) | RawVal::Int(_) => false,
        }
    }

    #[inline]
    fn f64(&self) -> Result<f64> {
        match &self.val {
            RawVal::Float(x) => {
                if x.is_finite() {
                    Ok(*x)
                } else {
                    Err(self.err(format!(
                        "group {} value {:?} is not finite",
                        self.code,
                        fmt_f64_str(*x)
                    )))
                }
            }
            RawVal::Int(i) => Ok(*i as f64),
            RawVal::Text(s) => {
                let cow = unescape_unicode_cow(s);
                let trimmed = cow.trim();
                match parse_f64_bytes(trimmed.as_bytes()) {
                    Some(x) if x.is_finite() => Ok(x),
                    Some(_) => {
                        Err(self.err(format!("group {} value {:?} is not finite", self.code, cow)))
                    }
                    None => Err(self.err(format!(
                        "group {} value {:?} is not a number",
                        self.code, cow
                    ))),
                }
            }
            RawVal::Owned(s) => {
                let cow = unescape_unicode_cow(s);
                let trimmed = cow.trim();
                match parse_f64_bytes(trimmed.as_bytes()) {
                    Some(x) if x.is_finite() => Ok(x),
                    Some(_) => {
                        Err(self.err(format!("group {} value {:?} is not finite", self.code, cow)))
                    }
                    None => Err(self.err(format!(
                        "group {} value {:?} is not a number",
                        self.code, cow
                    ))),
                }
            }
        }
    }

    #[inline]
    fn i64(&self) -> Result<i64> {
        match &self.val {
            RawVal::Int(i) => Ok(*i),
            RawVal::Float(x) => crate::common::f64_to_i64(*x).ok_or_else(|| {
                self.err(format!(
                    "group {} value {:?} is not an integer",
                    self.code,
                    fmt_f64_str(*x)
                ))
            }),
            RawVal::Text(s) => {
                let cow = unescape_unicode_cow(s);
                let trimmed = cow.trim();
                parse_int_lenient_bytes(trimmed.as_bytes()).ok_or_else(|| {
                    self.err(format!(
                        "group {} value {:?} is not an integer",
                        self.code, cow
                    ))
                })
            }
            RawVal::Owned(s) => {
                let cow = unescape_unicode_cow(s);
                let trimmed = cow.trim();
                parse_int_lenient_bytes(trimmed.as_bytes()).ok_or_else(|| {
                    self.err(format!(
                        "group {} value {:?} is not an integer",
                        self.code, cow
                    ))
                })
            }
        }
    }
}

struct AsciiStream<'a> {
    text: &'a str,
    pos: usize,
    line: u64,
    eof: bool,
}

impl<'a> AsciiStream<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            pos: 0,
            line: 0,
            eof: false,
        }
    }

    #[inline]
    fn next_line(&mut self) -> Option<&'a str> {
        let bytes = self.text.as_bytes();
        if self.pos >= bytes.len() {
            return None;
        }
        let rest = &bytes[self.pos..];
        let (end, adv) = match find_byte(rest, b'\n') {
            Some(i) => (self.pos + i, i + 1),
            None => (bytes.len(), rest.len()),
        };
        let mut line = &self.text[self.pos..end];
        if let Some(stripped) = line.strip_suffix('\r') {
            line = stripped;
        }
        self.pos += adv;
        self.line += 1;
        Some(line)
    }

    #[inline]
    fn next_group(&mut self) -> Result<Option<RawGroup<'a>>> {
        if self.eof {
            return Ok(None);
        }
        let Some(code_line) = self.next_line() else {
            return Ok(None);
        };
        let c = code_line.trim();
        if c.is_empty() && self.text[self.pos..].trim().is_empty() {
            return Ok(None);
        }
        let code_line_no = self.line;
        let code = parse_i64_bytes(c.as_bytes())
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| fmt_at!(code_line_no, "expected a group code, found {c:?}"))?;
        let val_line = self
            .next_line()
            .ok_or_else(|| Error::format_at(code_line_no, "group code without a value"))?;
        let val = val_line.trim();
        if code == 0 && val == "EOF" {
            self.eof = true;
        }
        Ok(Some(RawGroup {
            code,
            val: RawVal::Text(val),
            line: Some(self.line),
        }))
    }
}

const BINARY_SENTINEL: &[u8] = b"AutoCAD Binary DXF\r\n\x1a\0";

struct BinaryStream<'a> {
    s: Scanner<'a>,
    two_byte: bool,
    utf8: bool,
    eof: bool,
}

impl<'a> BinaryStream<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self {
            s: Scanner::new(b),
            two_byte: b.get(1) == Some(&0),
            utf8: utf8_only(b),
            eof: false,
        }
    }

    #[inline]
    fn next_group(&mut self) -> Result<Option<RawGroup<'a>>> {
        if self.eof || self.s.pos >= self.s.b.len() {
            return Ok(None);
        }
        let short = || Error::format("binary dxf ends inside a group");
        macro_rules! rd {
            ($t:ty) => {
                self.s.read_le::<$t>().ok_or_else(short)?
            };
        }
        let code = if self.two_byte {
            rd!(i16) as i32
        } else {
            match rd!(u8) {
                255 => rd!(i16) as i32,
                c => c as i32,
            }
        };
        let val = match code {
            10..=59 | 110..=149 | 210..=239 | 460..=469 | 1010..=1059 => RawVal::Float(rd!(f64)),
            60..=79 | 170..=179 | 270..=289 | 370..=389 | 400..=409 | 1060..=1070 => {
                RawVal::Int(rd!(i16) as i64)
            }
            90..=99 | 420..=429 | 440..=459 | 1071 => RawVal::Int(rd!(i32) as i64),
            160..=169 => RawVal::Int(rd!(i64)),
            290..=299 => RawVal::Int(rd!(u8) as i64),
            310..=319 | 1004 => {
                let n = rd!(u8) as usize;
                let _ = self.s.take(n).ok_or_else(short)?;
                RawVal::Text("")
            }
            0..=9
            | 100..=105
            | 300..=309
            | 320..=369
            | 390..=399
            | 410..=419
            | 430..=439
            | 470..=481
            | 999
            | 1000..=1003
            | 1005..=1009 => {
                let n = find_byte(&self.s.b[self.s.pos..], 0).ok_or_else(short)?;
                let raw = &self.s.b[self.s.pos..self.s.pos + n];
                self.s.pos += n + 1;
                match dxf_text_cow(raw, self.utf8)? {
                    Cow::Borrowed(s) => RawVal::Text(s),
                    Cow::Owned(s) => RawVal::Owned(s),
                }
            }
            _ => return Err(fmt_err!("unknown binary dxf group code {code}")),
        };
        let g = RawGroup {
            code,
            val,
            line: None,
        };
        if code == 0 && g.eq_str("EOF") {
            self.eof = true;
        }
        Ok(Some(g))
    }
}

enum StreamInner<'a> {
    Ascii(AsciiStream<'a>),
    Binary(BinaryStream<'a>),
}

struct GroupStream<'a> {
    inner: StreamInner<'a>,
    peeked: Option<RawGroup<'a>>,
    last_line: Option<u64>,
    saw_eof: bool,
}

impl<'a> GroupStream<'a> {
    fn ascii(text: &'a str) -> Self {
        Self {
            inner: StreamInner::Ascii(AsciiStream::new(text)),
            peeked: None,
            last_line: None,
            saw_eof: false,
        }
    }

    fn binary(b: &'a [u8]) -> Self {
        Self {
            inner: StreamInner::Binary(BinaryStream::new(b)),
            peeked: None,
            last_line: None,
            saw_eof: false,
        }
    }

    #[inline]
    fn next_raw(&mut self) -> Result<Option<RawGroup<'a>>> {
        if let Some(g) = self.peeked.take() {
            return Ok(Some(g));
        }
        let g = match &mut self.inner {
            StreamInner::Ascii(s) => s.next_group()?,
            StreamInner::Binary(s) => s.next_group()?,
        };
        if let Some(ref gr) = g {
            self.last_line = gr.line;
            if gr.code == 0 && gr.eq_str("EOF") {
                self.saw_eof = true;
            }
        }
        Ok(g)
    }

    /// Reads the next group belonging to the current entity body (`code != 0`).
    /// When a `code == 0` group is encountered, saves it as `peeked` and returns `Ok(None)`.
    #[inline]
    fn next_body(&mut self) -> Result<Option<RawGroup<'a>>> {
        match self.next_raw()? {
            Some(g) if g.code == 0 => {
                self.peeked = Some(g);
                Ok(None)
            }
            other => Ok(other),
        }
    }

    fn drain_body(&mut self) -> Result<()> {
        while self.next_body()?.is_some() {}
        Ok(())
    }
}

const BYLAYER: i64 = 256;
const WIREFRAMES_APP: &str = "WIREFRAMES";

/// OCS to WCS by the arbitrary axis algorithm; the default extrusion is exact identity.
fn ocs(n: [f64; 3]) -> Option<[[f64; 3]; 3]> {
    if n == [0.0, 0.0, 1.0] {
        return None;
    }
    let n = unit_or_zero(n);
    if n == [0.0; 3] {
        return None;
    }
    let ref_axis = if n[0].abs() < 1.0 / 64.0 && n[1].abs() < 1.0 / 64.0 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let ax = unit_or_zero(cross(ref_axis, n));
    let ay = unit_or_zero(cross(n, ax));
    Some([ax, ay, n])
}

#[inline]
fn to_wcs(m: Option<[[f64; 3]; 3]>, p: [f64; 3]) -> [f64; 3] {
    match m {
        None => p,
        Some([ax, ay, n]) => [
            p[0] * ax[0] + p[1] * ay[0] + p[2] * n[0],
            p[0] * ax[1] + p[1] * ay[1] + p[2] * n[1],
            p[0] * ax[2] + p[1] * ay[2] + p[2] * n[2],
        ],
    }
}

#[derive(Default)]
struct LayerColor {
    layers: Vec<String>,
    colors: Vec<i64>,
}

impl LayerColor {
    fn with_capacity(n: usize) -> Self {
        Self {
            layers: Vec::with_capacity(n),
            colors: Vec::with_capacity(n),
        }
    }

    fn push(&mut self, layer: String, color: i64) {
        self.layers.push(layer);
        self.colors.push(color);
    }

    #[inline]
    fn push_n(&mut self, layer: &str, color: i64, n: usize) {
        if n == 1 {
            self.layers.push(layer.to_string());
            self.colors.push(color);
        } else {
            self.layers
                .extend(std::iter::repeat_n(layer.to_string(), n));
            self.colors.extend(std::iter::repeat_n(color, n));
        }
    }

    fn into_table(self) -> Result<Table> {
        let mut t =
            Table::new(self.layers.len()).with_column("layer", Column::utf8(self.layers))?;
        if self.colors.iter().any(|&c| c != BYLAYER) {
            t = t.with_column("color", Column::i64(self.colors))?;
        }
        Ok(t)
    }
}

struct Out {
    weld: Welder,
    fan: PolygonFan,
    face_attrs: LayerColor,
    parts: Vec<Vec<[f64; 3]>>,
    closed: Vec<bool>,
    part_attrs: LayerColor,
    part_feature: Vec<Option<i64>>,
    points: Vec<[f64; 3]>,
    point_attrs: LayerColor,
    skipped: BTreeMap<String, usize>,
    bulges: usize,
    paper: usize,
    smoothed: usize,
    short_parts: usize,
}

impl Out {
    fn with_capacity(est_faces: usize) -> Self {
        Self {
            weld: Welder::with_capacity((est_faces / 2).saturating_add(16)),
            fan: PolygonFan::with_capacity(est_faces),
            face_attrs: LayerColor::with_capacity(est_faces),
            parts: Vec::new(),
            closed: Vec::new(),
            part_attrs: LayerColor::default(),
            part_feature: Vec::new(),
            points: Vec::new(),
            point_attrs: LayerColor::default(),
            skipped: BTreeMap::new(),
            bulges: 0,
            paper: 0,
            smoothed: 0,
            short_parts: 0,
        }
    }

    #[inline]
    fn vid(&mut self, p: [f64; 3]) -> u32 {
        self.weld.insert(p)
    }

    #[inline]
    fn face(&mut self, corners: &[u32], layer: &str, color: i64) {
        let n = self.fan.push(corners, 0);
        self.face_attrs.push_n(layer, color, n);
    }

    fn part(
        &mut self,
        v: Vec<[f64; 3]>,
        closed: bool,
        layer: String,
        color: i64,
        feature: Option<i64>,
    ) {
        if v.is_empty() {
            self.short_parts += 1;
            return;
        }
        self.closed.push(closed && v.len() >= 3);
        self.parts.push(v);
        self.part_attrs.push(layer, color);
        self.part_feature.push(feature);
    }
}

struct PolyVert {
    p: [f64; 3],
    flags: i64,
    bulge: f64,
    color: Option<i64>,
    face_ids: [(i64, Option<u64>); 4],
    has_face_id: [bool; 4],
}

fn read_3dface(out: &mut Out, head: &RawGroup<'_>, st: &mut GroupStream<'_>) -> Result<()> {
    let mut pts = [[0.0f64; 3]; 4];
    let mut seen = [false; 12];
    let mut layer: Option<Cow<'_, str>> = None;
    let mut col: Option<i64> = None;
    let mut paper: Option<i64> = None;

    while let Some(g) = st.next_body()? {
        match g.code {
            67 if paper.is_none() => paper = Some(g.i64()?),
            8 if layer.is_none() => layer = Some(g.as_str_unescaped()),
            62 if col.is_none() => col = Some(g.i64()?),
            10..=13 => {
                let c = (g.code - 10) as usize;
                if !seen[c * 3] {
                    seen[c * 3] = true;
                    pts[c][0] = g.f64()?;
                }
            }
            20..=23 => {
                let c = (g.code - 20) as usize;
                if !seen[c * 3 + 1] {
                    seen[c * 3 + 1] = true;
                    pts[c][1] = g.f64()?;
                }
            }
            30..=33 => {
                let c = (g.code - 30) as usize;
                if !seen[c * 3 + 2] {
                    seen[c * 3 + 2] = true;
                    pts[c][2] = g.f64()?;
                }
            }
            _ => {}
        }
    }

    if paper == Some(1) {
        out.paper += 1;
        return Ok(());
    }
    for c in 0..3 {
        for k in 0..3 {
            if !seen[c * 3 + k] {
                let code = 10 + c as i32 + k as i32 * 10;
                return Err(head.err(format!("3DFACE has no group {code}")));
            }
        }
    }
    let mut ids = [0u32; 4];
    ids[0] = out.vid(pts[0]);
    ids[1] = out.vid(pts[1]);
    ids[2] = out.vid(pts[2]);
    let mut n_ids = 3usize;
    if seen[9] || seen[10] || seen[11] {
        for k in 0..3 {
            if !seen[9 + k] {
                let code = 13 + k as i32 * 10;
                return Err(head.err(format!("3DFACE has no group {code}")));
            }
        }
        let d = out.vid(pts[3]);
        if d != ids[2] {
            ids[3] = d;
            n_ids = 4;
        }
    }
    let lay = layer.as_deref().unwrap_or("0");
    out.face(&ids[..n_ids], lay, col.unwrap_or(BYLAYER));
    Ok(())
}

fn read_line_entity(out: &mut Out, st: &mut GroupStream<'_>) -> Result<()> {
    let mut p0 = [0.0f64; 3];
    let mut p1 = [0.0f64; 3];
    let mut seen = [false; 6];
    let mut layer: Option<String> = None;
    let mut col: Option<i64> = None;
    let mut paper: Option<i64> = None;
    let mut in_app = false;
    let mut feature: Option<i64> = None;

    while let Some(g) = st.next_body()? {
        match g.code {
            67 if paper.is_none() => paper = Some(g.i64()?),
            8 if layer.is_none() => layer = Some(g.as_str_unescaped().into_owned()),
            62 if col.is_none() => col = Some(g.i64()?),
            10 if !seen[0] => {
                seen[0] = true;
                p0[0] = g.f64()?;
            }
            20 if !seen[1] => {
                seen[1] = true;
                p0[1] = g.f64()?;
            }
            30 if !seen[2] => {
                seen[2] = true;
                p0[2] = g.f64()?;
            }
            11 if !seen[3] => {
                seen[3] = true;
                p1[0] = g.f64()?;
            }
            21 if !seen[4] => {
                seen[4] = true;
                p1[1] = g.f64()?;
            }
            31 if !seen[5] => {
                seen[5] = true;
                p1[2] = g.f64()?;
            }
            1001 => in_app = g.eq_str(WIREFRAMES_APP),
            1071 if in_app && feature.is_none() => feature = Some(g.i64()?),
            _ => {}
        }
    }
    if paper == Some(1) {
        out.paper += 1;
        return Ok(());
    }
    out.part(
        vec![p0, p1],
        false,
        layer.unwrap_or_else(|| "0".to_string()),
        col.unwrap_or(BYLAYER),
        feature,
    );
    Ok(())
}

fn read_point_entity(out: &mut Out, st: &mut GroupStream<'_>) -> Result<()> {
    let mut p = [0.0f64; 3];
    let mut seen = [false; 3];
    let mut layer: Option<String> = None;
    let mut col: Option<i64> = None;
    let mut paper: Option<i64> = None;

    while let Some(g) = st.next_body()? {
        match g.code {
            67 if paper.is_none() => paper = Some(g.i64()?),
            8 if layer.is_none() => layer = Some(g.as_str_unescaped().into_owned()),
            62 if col.is_none() => col = Some(g.i64()?),
            10 if !seen[0] => {
                seen[0] = true;
                p[0] = g.f64()?;
            }
            20 if !seen[1] => {
                seen[1] = true;
                p[1] = g.f64()?;
            }
            30 if !seen[2] => {
                seen[2] = true;
                p[2] = g.f64()?;
            }
            _ => {}
        }
    }
    if paper == Some(1) {
        out.paper += 1;
        return Ok(());
    }
    out.points.push(p);
    out.point_attrs.push(
        layer.unwrap_or_else(|| "0".to_string()),
        col.unwrap_or(BYLAYER),
    );
    Ok(())
}

fn read_lwpolyline(out: &mut Out, st: &mut GroupStream<'_>) -> Result<()> {
    let mut elevation = 0.0f64;
    let mut seen_elev = false;
    let mut extr = [0.0, 0.0, 1.0];
    let mut seen_extr = [false; 3];
    let mut flags: Option<i64> = None;
    let mut layer: Option<String> = None;
    let mut col: Option<i64> = None;
    let mut paper: Option<i64> = None;
    let mut in_app = false;
    let mut feature: Option<i64> = None;
    let mut xy: Vec<[f64; 2]> = Vec::new();
    let mut bulges = 0usize;

    while let Some(g) = st.next_body()? {
        match g.code {
            67 if paper.is_none() => paper = Some(g.i64()?),
            8 if layer.is_none() => layer = Some(g.as_str_unescaped().into_owned()),
            62 if col.is_none() => col = Some(g.i64()?),
            70 if flags.is_none() => flags = Some(g.i64()?),
            38 if !seen_elev => {
                seen_elev = true;
                elevation = g.f64()?;
            }
            210 if !seen_extr[0] => {
                seen_extr[0] = true;
                extr[0] = g.f64()?;
            }
            220 if !seen_extr[1] => {
                seen_extr[1] = true;
                extr[1] = g.f64()?;
            }
            230 if !seen_extr[2] => {
                seen_extr[2] = true;
                extr[2] = g.f64()?;
            }
            10 => xy.push([g.f64()?, 0.0]),
            20 => {
                if let Some(p) = xy.last_mut() {
                    p[1] = g.f64()?;
                }
            }
            42 => {
                if g.f64()? != 0.0 {
                    bulges += 1;
                }
            }
            1001 => in_app = g.eq_str(WIREFRAMES_APP),
            1071 if in_app && feature.is_none() => feature = Some(g.i64()?),
            _ => {}
        }
    }
    if paper == Some(1) {
        out.paper += 1;
        return Ok(());
    }
    out.bulges += bulges;
    let m = ocs(extr);
    let pts = xy
        .iter()
        .map(|p| to_wcs(m, [p[0], p[1], elevation]))
        .collect();
    out.part(
        pts,
        flags.unwrap_or(0) & 1 != 0,
        layer.unwrap_or_else(|| "0".to_string()),
        col.unwrap_or(BYLAYER),
        feature,
    );
    Ok(())
}

fn read_polyline(out: &mut Out, start: &RawGroup<'_>, st: &mut GroupStream<'_>) -> Result<()> {
    let mut flags: Option<i64> = None;
    let mut layer: Option<String> = None;
    let mut col: Option<i64> = None;
    let mut paper: Option<i64> = None;
    let mut elev: Option<f64> = None;
    let mut extr = [0.0, 0.0, 1.0];
    let mut seen_extr = [false; 3];
    let mut c71: Option<i64> = None;
    let mut c72: Option<i64> = None;
    let mut c73: Option<i64> = None;
    let mut c74: Option<i64> = None;
    let mut c75: Option<i64> = None;
    let mut in_app = false;
    let mut feature: Option<i64> = None;

    while let Some(g) = st.next_body()? {
        match g.code {
            67 if paper.is_none() => paper = Some(g.i64()?),
            8 if layer.is_none() => layer = Some(g.as_str_unescaped().into_owned()),
            62 if col.is_none() => col = Some(g.i64()?),
            70 if flags.is_none() => flags = Some(g.i64()?),
            71 if c71.is_none() => c71 = Some(g.i64()?),
            72 if c72.is_none() => c72 = Some(g.i64()?),
            73 if c73.is_none() => c73 = Some(g.i64()?),
            74 if c74.is_none() => c74 = Some(g.i64()?),
            75 if c75.is_none() => c75 = Some(g.i64()?),
            30 if elev.is_none() => elev = Some(g.f64()?),
            210 if !seen_extr[0] => {
                seen_extr[0] = true;
                extr[0] = g.f64()?;
            }
            220 if !seen_extr[1] => {
                seen_extr[1] = true;
                extr[1] = g.f64()?;
            }
            230 if !seen_extr[2] => {
                seen_extr[2] = true;
                extr[2] = g.f64()?;
            }
            1001 => in_app = g.eq_str(WIREFRAMES_APP),
            1071 if in_app && feature.is_none() => feature = Some(g.i64()?),
            _ => {}
        }
    }

    let is_paper = paper == Some(1);
    let mut verts = Vec::new();
    while let Some(g) = st.next_raw()? {
        if g.code != 0 {
            continue;
        }
        if g.eq_str("VERTEX") {
            if is_paper {
                st.drain_body()?;
                continue;
            }
            let mut v = PolyVert {
                p: [0.0; 3],
                flags: 0,
                bulge: 0.0,
                color: None,
                face_ids: [(0, None); 4],
                has_face_id: [false; 4],
            };
            let mut seen_p = [false; 3];
            let mut seen_flags = false;
            let mut seen_bulge = false;
            while let Some(vg) = st.next_body()? {
                match vg.code {
                    10 if !seen_p[0] => {
                        seen_p[0] = true;
                        v.p[0] = vg.f64()?;
                    }
                    20 if !seen_p[1] => {
                        seen_p[1] = true;
                        v.p[1] = vg.f64()?;
                    }
                    30 if !seen_p[2] => {
                        seen_p[2] = true;
                        v.p[2] = vg.f64()?;
                    }
                    70 if !seen_flags => {
                        seen_flags = true;
                        v.flags = vg.i64()?;
                    }
                    42 if !seen_bulge => {
                        seen_bulge = true;
                        v.bulge = vg.f64()?;
                    }
                    62 if v.color.is_none() => v.color = Some(vg.i64()?),
                    71..=74 => {
                        let idx = (vg.code - 71) as usize;
                        if !v.has_face_id[idx] {
                            v.has_face_id[idx] = true;
                            v.face_ids[idx] = (vg.i64()?, vg.line);
                        }
                    }
                    _ => {}
                }
            }
            verts.push(v);
        } else if g.eq_str("SEQEND") {
            st.drain_body()?;
            break;
        } else {
            st.peeked = Some(g);
            break;
        }
    }

    if is_paper {
        out.paper += 1;
        return Ok(());
    }

    let flags = flags.unwrap_or(0);
    let lay = layer.unwrap_or_else(|| "0".to_string());
    let col = col.unwrap_or(BYLAYER);

    if flags & 64 != 0 {
        let mut local = Vec::new();
        for v in &verts {
            if v.flags & 192 == 192 {
                local.push(out.vid(v.p));
            }
        }
        for v in &verts {
            if v.flags & 192 != 128 {
                continue;
            }
            let mut ids = [0u32; 4];
            let mut n_ids = 0usize;
            for idx in 0..4 {
                if !v.has_face_id[idx] {
                    continue;
                }
                let (raw_k, line) = v.face_ids[idx];
                let k = raw_k.unsigned_abs() as usize;
                if k > 0 {
                    let vid = *local.get(k - 1).ok_or_else(|| {
                        let m = format!("polyface face uses vertex {k} of {}", local.len());
                        match line {
                            Some(l) => Error::format_at(l, m),
                            None => Error::format(m),
                        }
                    })?;
                    ids[n_ids] = vid;
                    n_ids += 1;
                }
            }
            if n_ids == 4 && ids[3] == ids[2] {
                n_ids = 3;
            }
            if n_ids < 3 {
                out.fan.push(&ids[..n_ids], 0);
            } else {
                out.face(&ids[..n_ids], &lay, v.color.unwrap_or(col));
            }
        }
        return Ok(());
    }

    if flags & 16 != 0 {
        let fitted = c75.unwrap_or(0) != 0 && flags & 4 != 0;
        let (m, n) = if fitted {
            (
                c73.unwrap_or(0).max(0) as usize,
                c74.unwrap_or(0).max(0) as usize,
            )
        } else {
            (
                c71.unwrap_or(0).max(0) as usize,
                c72.unwrap_or(0).max(0) as usize,
            )
        };
        let mut grid = Vec::new();
        for v in &verts {
            if !(fitted && v.flags & 16 != 0) {
                grid.push(out.vid(v.p));
            }
        }
        if m.checked_mul(n) != Some(grid.len()) {
            return Err(start.err(format!(
                "polygon mesh declares {m} x {n} vertices but has {}",
                grid.len()
            )));
        }
        let rows = if flags & 1 != 0 {
            m
        } else {
            m.saturating_sub(1)
        };
        let cols = if flags & 32 != 0 {
            n
        } else {
            n.saturating_sub(1)
        };
        for i in 0..rows {
            for j in 0..cols {
                let (i1, j1) = ((i + 1) % m, (j + 1) % n);
                out.face(
                    &[
                        grid[i * n + j],
                        grid[i * n + j1],
                        grid[i1 * n + j1],
                        grid[i1 * n + j],
                    ],
                    &lay,
                    col,
                );
            }
        }
        return Ok(());
    }

    let mut pts = Vec::with_capacity(verts.len());
    if flags & 8 != 0 {
        for v in &verts {
            if v.flags & 16 == 0 {
                pts.push(v.p);
            }
        }
    } else {
        let (elevation, m) = (elev.unwrap_or(0.0), ocs(extr));
        for v in &verts {
            if v.flags & 16 == 0 {
                out.bulges += usize::from(v.bulge != 0.0);
                pts.push(to_wcs(m, [v.p[0], v.p[1], elevation]));
            }
        }
    }
    out.part(pts, flags & 1 != 0, lay, col, feature);
    Ok(())
}

fn read_mesh_entity(out: &mut Out, head: &RawGroup<'_>, st: &mut GroupStream<'_>) -> Result<()> {
    let mut body = Vec::new();
    while let Some(g) = st.next_body()? {
        body.push(g);
    }
    if body
        .iter()
        .find(|g| g.code == 67)
        .map_or(Ok(0), RawGroup::i64)?
        == 1
    {
        out.paper += 1;
        return Ok(());
    }
    let bad = |g: &RawGroup<'_>, m: &str| g.err(format!("MESH entity: {m}"));
    let (mut verts, mut list, mut smoothed, mut j) = (None, None, false, 0);
    while j < body.len() {
        let at = &body[j];
        match at.code {
            91 if verts.is_none() => {
                smoothed |= at.i64()? > 0;
                j += 1;
            }
            92 if verts.is_none() => {
                let n = usize::try_from(at.i64()?).map_err(|_| bad(at, "negative vertex count"))?;
                j += 1;
                if n.checked_mul(3).is_none_or(|k| j + k > body.len()) {
                    return Err(bad(at, "vertex list ends early"));
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    if [body[j].code, body[j + 1].code, body[j + 2].code] != [10, 20, 30] {
                        return Err(bad(&body[j], "expected vertex groups 10, 20, 30"));
                    }
                    let p = [body[j].f64()?, body[j + 1].f64()?, body[j + 2].f64()?];
                    v.push(out.vid(p));
                    j += 3;
                }
                verts = Some(v);
            }
            93 if list.is_none() => {
                let n =
                    usize::try_from(at.i64()?).map_err(|_| bad(at, "negative face list size"))?;
                j += 1;
                if j + n > body.len() {
                    return Err(bad(at, "face list ends early"));
                }
                if let Some(g) = body[j..j + n].iter().find(|g| g.code != 90) {
                    return Err(bad(g, "expected face list group 90"));
                }
                list = Some(&body[j..j + n]);
                j += n;
            }
            _ => j += 1,
        }
    }
    out.smoothed += usize::from(smoothed);
    let verts = verts.unwrap_or_default();
    let list = list.unwrap_or_default();
    let lay = body
        .iter()
        .find(|g| g.code == 8)
        .map_or_else(|| Cow::Borrowed("0"), RawGroup::as_str_unescaped);
    let col = body
        .iter()
        .find(|g| g.code == 62)
        .map_or(Ok(BYLAYER), RawGroup::i64)?;
    let mut ids = Vec::with_capacity(4);
    let mut i = 0;
    while i < list.len() {
        let n = usize::try_from(list[i].i64()?).map_err(|_| bad(&list[i], "negative face size"))?;
        let slice = list
            .get(i + 1..i + 1 + n)
            .ok_or_else(|| bad(list.last().unwrap_or(head), "face list ends inside a face"))?;
        ids.clear();
        for g in slice {
            let k = g.i64()?;
            let v = usize::try_from(k)
                .ok()
                .and_then(|k| verts.get(k).copied())
                .ok_or_else(|| bad(g, &format!("face uses vertex {k} of {}", verts.len())))?;
            ids.push(v);
        }
        out.face(&ids, &lay, col);
        i += 1 + n;
    }
    Ok(())
}

fn unit_name(code: i64) -> Option<&'static str> {
    Some(match code {
        1 => "in",
        2 => "ft",
        4 => "mm",
        5 => "cm",
        6 => "m",
        7 => "km",
        10 => "yd",
        21 => "us_ft",
        _ => return None,
    })
}

fn unit_code(name: &str) -> i64 {
    match name.trim().to_ascii_lowercase().as_str() {
        "in" => 1,
        "ft" | "foot" | "feet" => 2,
        "mm" => 4,
        "cm" => 5,
        "m" | "metre" | "meter" | "metres" | "meters" => 6,
        "km" => 7,
        "yd" => 10,
        "us_ft" | "us_survey_foot" => 21,
        _ => 0,
    }
}

pub fn read(r: &[u8]) -> Result<Data> {
    let binary = r.starts_with(BINARY_SENTINEL);
    let ascii_text: Cow<'_, str>;
    let mut st = match r.strip_prefix(BINARY_SENTINEL) {
        Some(rest) => GroupStream::binary(rest),
        None => {
            let clean = r.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(r);
            ascii_text = dxf_text_cow(clean, utf8_only(clean))?;
            GroupStream::ascii(&ascii_text)
        }
    };

    let mut out = Out::with_capacity(r.len() / 220);
    let mut in_entities = false;
    let mut length_unit: Option<String> = None;

    while let Some(head) = st.next_raw()? {
        if head.code != 0 {
            continue;
        }
        if head.eq_str("EOF") {
            break;
        }
        if head.eq_str("SECTION") {
            in_entities = false;
            let mut in_header = false;
            let mut expect_insunits = false;
            let mut saw_name = false;
            while let Some(g) = st.next_body()? {
                if !saw_name && g.code == 2 {
                    saw_name = true;
                    if g.eq_str("ENTITIES") {
                        in_entities = true;
                    } else if g.eq_str("HEADER") {
                        in_header = true;
                    }
                } else if in_header {
                    if expect_insunits {
                        expect_insunits = false;
                        if g.code == 70 {
                            length_unit = unit_name(g.i64()?).map(String::from);
                            continue;
                        }
                    }
                    if g.code == 9 && g.eq_str("$INSUNITS") {
                        expect_insunits = true;
                    }
                }
            }
            continue;
        }
        if head.eq_str("ENDSEC") {
            in_entities = false;
            st.drain_body()?;
            continue;
        }
        if !in_entities {
            st.drain_body()?;
            continue;
        }

        if head.eq_str("3DFACE") {
            read_3dface(&mut out, &head, &mut st)?;
        } else if head.eq_str("POLYLINE") {
            read_polyline(&mut out, &head, &mut st)?;
        } else if head.eq_str("LWPOLYLINE") {
            read_lwpolyline(&mut out, &mut st)?;
        } else if head.eq_str("LINE") {
            read_line_entity(&mut out, &mut st)?;
        } else if head.eq_str("POINT") {
            read_point_entity(&mut out, &mut st)?;
        } else if !binary && head.eq_str("MESH") {
            read_mesh_entity(&mut out, &head, &mut st)?;
        } else if head.eq_str("VERTEX") || head.eq_str("SEQEND") {
            st.drain_body()?;
        } else {
            let mut paper: Option<i64> = None;
            while let Some(g) = st.next_body()? {
                if g.code == 67 && paper.is_none() {
                    paper = Some(g.i64()?);
                }
            }
            if paper == Some(1) {
                out.paper += 1;
            } else {
                let name = head.as_str_unescaped().into_owned();
                *out.skipped.entry(name).or_default() += 1;
            }
        }
    }

    if !st.saw_eof {
        let m = "file ends without the 0/EOF group; it is truncated";
        return Err(match st.last_line {
            Some(l) => Error::format_at(l, m),
            None => Error::format(m),
        });
    }

    let mut warnings: Vec<String> = out
        .skipped
        .iter()
        .map(|(kind, n)| format!("skipped {n} {kind} entities"))
        .collect();
    for (n, msg) in [
        (
            out.bulges,
            format!(
                "ignored nonzero bulge on {} polyline vertices; arcs read as straight segments",
                out.bulges
            ),
        ),
        (
            out.paper,
            format!(
                "skipped {} paper space entities (group 67 = 1); only model space is read",
                out.paper
            ),
        ),
        (
            out.smoothed,
            format!(
                "read the level-0 cage of {} MESH entities with a smoothing level above 0; CAD shows the subdivided surface, which is not read",
                out.smoothed
            ),
        ),
        (
            out.short_parts,
            format!("skipped {} polylines with no vertices", out.short_parts),
        ),
    ] {
        if n > 0 {
            warnings.push(msg);
        }
    }
    out.fan.warn_skipped(&mut warnings);
    let mut data = Data {
        length_unit: length_unit.clone(),
        warnings,
        ..Data::default()
    };
    if !out.fan.tris.is_empty() || !out.weld.verts.is_empty() {
        let n = out.weld.verts.len();
        data.mesh = Some(out.fan.into_mesh(
            out.weld.verts,
            Table::new(n),
            out.face_attrs.into_table()?,
        )?);
    }
    if !out.parts.is_empty() {
        let tags = &out.part_feature;
        let (mut feature_of_part, mut firsts) = (Vec::with_capacity(tags.len()), Vec::new());
        for (p, tag) in tags.iter().enumerate() {
            if p == 0 || tag.is_none() || *tag != tags[p - 1] {
                firsts.push(p as u32);
            }
            feature_of_part.push(firsts.len() as u32 - 1);
        }
        let parts = out.part_attrs.into_table()?;
        data.polylines = Some(
            Polylines::from_parts(out.parts, out.closed, Some(feature_of_part))?
                .with_attributes(parts.take(&firsts))?,
        );
    }
    if !out.points.is_empty() {
        data.points =
            Some(PointSet::new(out.points)?.with_attributes(out.point_attrs.into_table()?)?);
    }
    data.apply_metadata(None, length_unit.as_deref());
    Ok(data)
}

/// Borrowed / deduplicated layer and color view of a table (zero allocs when no `layer` col).
struct LayerColors<'a> {
    /// `None` when table has no `"layer"` column (all rows are `"0"`).
    layers: Option<Vec<Cow<'a, str>>>,
    colors: Option<(&'a [i64], &'a Column)>,
}

impl<'a> LayerColors<'a> {
    fn from_table(
        table: &'a Table,
        extra: &[&str],
        what: &str,
        opts: &WriteOptions,
    ) -> Result<Self> {
        let rows = table.rows();
        let mut layers: Option<Vec<Cow<'a, str>>> = None;
        let mut colors: Option<(&'a [i64], &'a Column)> = None;
        for (name, col) in table.names().iter().zip(table.columns()) {
            match (name.as_str(), &col.data) {
                ("layer", ColumnData::Utf8(v)) => {
                    let mut cache: FxHashMap<&'a str, Cow<'a, str>> = fx_map_with_capacity(16);
                    let mut out = Vec::with_capacity(rows);
                    for i in 0..rows {
                        if col.is_valid(i) {
                            let raw = v[i].as_str();
                            if let Some(esc) = cache.get(raw) {
                                out.push(esc.clone());
                            } else {
                                let esc = escape_layer(raw, what)?;
                                cache.insert(raw, esc.clone());
                                out.push(esc);
                            }
                        } else {
                            out.push(Cow::Borrowed("0"));
                        }
                    }
                    layers = Some(out);
                }
                ("color", ColumnData::Int64(v)) => {
                    colors = Some((v.as_slice(), col));
                }
                (n, _) if extra.contains(&n) => {}
                _ => unsupported_column(
                    "dxf",
                    what,
                    name,
                    &format!(
                        " ({}); it stores layer (utf8) and color (int64)",
                        col.type_name()
                    ),
                    opts,
                )?,
            }
        }
        Ok(Self { layers, colors })
    }

    #[inline]
    fn layer(&self, i: usize) -> &str {
        match &self.layers {
            Some(v) => &v[i],
            None => "0",
        }
    }

    #[inline]
    fn color(&self, i: usize) -> Option<i64> {
        let (v, col) = self.colors?;
        (col.is_valid(i) && v[i] != BYLAYER).then_some(v[i])
    }
}

#[inline]
fn push_code(out: &mut Vec<u8>, code: i32) {
    if code < 10 {
        out.extend_from_slice(&[b' ', b' ', b'0' + code as u8, b'\n']);
    } else if code < 100 {
        out.extend_from_slice(&[
            b' ',
            b'0' + (code / 10) as u8,
            b'0' + (code % 10) as u8,
            b'\n',
        ]);
    } else if code < 1000 {
        out.extend_from_slice(&[
            b'0' + (code / 100) as u8,
            b'0' + ((code / 10) % 10) as u8,
            b'0' + (code % 10) as u8,
            b'\n',
        ]);
    } else {
        push_i64(out, code as i64);
        out.push(b'\n');
    }
}

#[inline]
fn push_g_str(out: &mut Vec<u8>, code: i32, s: &str) {
    push_code(out, code);
    out.extend_from_slice(s.as_bytes());
    out.push(b'\n');
}

#[inline]
fn push_g_i64(out: &mut Vec<u8>, code: i32, v: i64) {
    push_code(out, code);
    push_i64(out, v);
    out.push(b'\n');
}

#[inline]
fn push_g_usize(out: &mut Vec<u8>, code: i32, v: usize) {
    push_code(out, code);
    push_usize(out, v);
    out.push(b'\n');
}

#[inline]
fn push_point(out: &mut Vec<u8>, code: i32, p: [f64; 3]) {
    push_code(out, code);
    push_f64(out, p[0]);
    out.push(b'\n');
    push_code(out, code + 10);
    push_f64(out, p[1]);
    out.push(b'\n');
    push_code(out, code + 20);
    push_f64(out, p[2]);
    out.push(b'\n');
}

#[inline]
fn push_entity(out: &mut Vec<u8>, kind: &str, layer: &str, color: Option<i64>) {
    push_g_str(out, 0, kind);
    push_g_str(out, 8, layer);
    if let Some(c) = color {
        push_g_i64(out, 62, c);
    }
}

#[inline]
fn push_polyline_head(out: &mut Vec<u8>, layer: &str, color: Option<i64>, flags: i32) {
    push_entity(out, "POLYLINE", layer, color);
    out.extend_from_slice(b" 66\n1\n 10\n0.0\n 20\n0.0\n 30\n0.0\n");
    push_g_i64(out, 70, flags as i64);
}

#[inline]
fn push_vertex(out: &mut Vec<u8>, layer: &str, color: Option<i64>, p: [f64; 3], flags: i32) {
    push_entity(out, "VERTEX", layer, color);
    push_point(out, 10, p);
    push_g_i64(out, 70, flags as i64);
}

const POLYFACE_MAX: usize = 32767;

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    write_ref(data.as_ref(), opts)
}

pub(crate) fn write_ref(data: DataRef<'_>, opts: &WriteOptions) -> Result<Vec<u8>> {
    if data.grid.is_some() {
        return Err(Error::Unsupported(
            "dxf cannot store an unstructured grid; write .vtu".into(),
        ));
    }

    // Validate all inputs and prepare layer/color views before writing.
    let mesh_prep = if let Some(m) = data.mesh {
        check_allowed_columns("dxf", "vertex", m.vertex_attributes(), &[], opts)?;
        let has_poly = has_polygon_column(m)?;
        let faces = if has_poly || opts.dxf_entity == DxfEntity::Polyface {
            Some(tris_and_quads(m)?)
        } else {
            None
        };
        let lc = LayerColors::from_table(m.face_attributes(), &["polygon"], "face", opts)?;
        Some((m, faces, lc))
    } else {
        None
    };

    let pl_prep = if let Some(pl) = data.polylines {
        check_allowed_columns("dxf", "polyline vertex", pl.vertex_attributes(), &[], opts)?;
        let lc = LayerColors::from_table(pl.attributes(), &[], "polyline", opts)?;
        for f in 0..pl.len() {
            if pl.feature_parts(f).is_empty() {
                return Err(unsup!(
                    "dxf cannot store polyline feature {f}: it has no parts"
                ));
            }
        }
        Some((pl, lc))
    } else {
        None
    };

    let ps_prep = if let Some(ps) = data.points {
        let lc = LayerColors::from_table(ps.attributes(), &[], "point", opts)?;
        Some((ps, lc))
    } else {
        None
    };

    // Collect unique layers in first-appearance order using FxHashSet<&str>.
    let mut used: Vec<&str> = vec!["0"];
    let mut seen = fx_set_with_capacity(16);
    seen.insert("0");

    if let Some((m, ref faces, ref lc)) = mesh_prep
        && lc.layers.is_some()
    {
        if let Some(faces) = faces {
            for &(k, _, _) in faces {
                let l = lc.layer(k);
                if seen.insert(l) {
                    used.push(l);
                }
            }
        } else {
            for k in 0..m.n_faces() {
                let l = lc.layer(k);
                if seen.insert(l) {
                    used.push(l);
                }
            }
        }
    }
    if let Some((pl, ref lc)) = pl_prep
        && lc.layers.is_some()
    {
        for f in 0..pl.len() {
            let l = lc.layer(f);
            if seen.insert(l) {
                used.push(l);
            }
        }
    }
    if let Some((ps, ref lc)) = ps_prep
        && lc.layers.is_some()
    {
        for i in 0..ps.len() {
            let l = lc.layer(i);
            if seen.insert(l) {
                used.push(l);
            }
        }
    }

    let est_size = 512
        + used.len() * 64
        + mesh_prep.as_ref().map_or(0, |(m, _, _)| m.n_faces() * 240)
        + pl_prep.as_ref().map_or(0, |(pl, _)| pl.n_vertices() * 80)
        + ps_prep.as_ref().map_or(0, |(ps, _)| ps.len() * 80);
    let mut out = Vec::with_capacity(est_size);

    let unit = data.first_length_unit().map_or(0, unit_code);
    out.extend_from_slice(
        b"  0\nSECTION\n  2\nHEADER\n  9\n$ACADVER\n  1\nAC1015\n  9\n$INSUNITS\n 70\n",
    );
    push_i64(&mut out, unit);
    out.extend_from_slice(
        b"\n  0\nENDSEC\n  0\nSECTION\n  2\nTABLES\n  0\nTABLE\n  2\nLAYER\n 70\n",
    );
    push_usize(&mut out, used.len());
    out.push(b'\n');
    for l in &used {
        out.extend_from_slice(b"  0\nLAYER\n  2\n");
        out.extend_from_slice(l.as_bytes());
        out.extend_from_slice(b"\n 70\n0\n 62\n7\n  6\nCONTINUOUS\n");
    }
    out.extend_from_slice(
        b"  0\nENDTAB\n  0\nTABLE\n  2\nAPPID\n 70\n1\n  0\nAPPID\n  2\nWIREFRAMES\n 70\n0\n  0\nENDTAB\n  0\nENDSEC\n  0\nSECTION\n  2\nENTITIES\n",
    );

    if let Some((m, faces, lc)) = mesh_prep {
        let v = m.vertices();
        match opts.dxf_entity {
            DxfEntity::Face3d => {
                if let Some(faces) = faces {
                    par_format_into(&mut out, faces.len(), 2048, 240, |buf, range| {
                        for &(k, ids, n) in &faces[range] {
                            push_entity(buf, "3DFACE", lc.layer(k), lc.color(k));
                            for (c, &id) in ids[..n as usize].iter().enumerate() {
                                push_point(buf, 10 + c as i32, v[id as usize]);
                            }
                            if n == 3 {
                                push_point(buf, 13, v[ids[2] as usize]);
                            }
                        }
                    });
                } else {
                    let tris = m.triangles();
                    par_format_into(&mut out, tris.len(), 2048, 240, |buf, range| {
                        for k in range {
                            let [a, b, c] = tris[k];
                            push_entity(buf, "3DFACE", lc.layer(k), lc.color(k));
                            push_point(buf, 10, v[a as usize]);
                            push_point(buf, 11, v[b as usize]);
                            push_point(buf, 12, v[c as usize]);
                            push_point(buf, 13, v[c as usize]);
                        }
                    });
                }
            }
            DxfEntity::Polyface => {
                let faces = faces.expect("computed for Polyface");
                let mut s = 0;
                while s < faces.len() {
                    let lay = lc.layer(faces[s].0);
                    let mut local: FxHashMap<u32, usize> = fx_map_with_capacity(1024);
                    let mut order = Vec::with_capacity(1024);
                    let mut e = s;
                    while e < faces.len() && lc.layer(faces[e].0) == lay && e - s < POLYFACE_MAX {
                        let ids = &faces[e].1[..faces[e].2 as usize];
                        if order.len() + ids.iter().filter(|&&id| !local.contains_key(&id)).count()
                            > POLYFACE_MAX
                        {
                            break;
                        }
                        for &id in ids {
                            local.entry(id).or_insert_with(|| {
                                order.push(id);
                                order.len()
                            });
                        }
                        e += 1;
                    }
                    push_polyline_head(&mut out, lay, None, 64);
                    push_g_usize(&mut out, 71, order.len());
                    push_g_usize(&mut out, 72, e - s);
                    for &id in &order {
                        push_vertex(&mut out, lay, None, v[id as usize], 192);
                    }
                    for &(k, ids, n) in &faces[s..e] {
                        push_vertex(&mut out, lay, lc.color(k), [0.0; 3], 128);
                        for (c, id) in ids[..n as usize].iter().enumerate() {
                            push_g_usize(&mut out, 71 + c as i32, local[id]);
                        }
                    }
                    push_entity(&mut out, "SEQEND", lay, None);
                    s = e;
                }
            }
        }
    }

    if let Some((pl, lc)) = pl_prep {
        for f in 0..pl.len() {
            let lay = lc.layer(f);
            let col = lc.color(f);
            let parts = pl.feature_parts(f);
            for p in parts.clone() {
                push_polyline_head(&mut out, lay, col, 8 | pl.closed()[p] as i32);
                if parts.len() > 1 {
                    push_g_str(&mut out, 1001, WIREFRAMES_APP);
                    push_g_usize(&mut out, 1071, f);
                }
                for &q in pl.part(p) {
                    push_vertex(&mut out, lay, None, q, 32);
                }
                push_entity(&mut out, "SEQEND", lay, None);
            }
        }
    }

    if let Some((ps, lc)) = ps_prep {
        for (i, &q) in ps.coords().iter().enumerate() {
            push_entity(&mut out, "POINT", lc.layer(i), lc.color(i));
            push_point(&mut out, 10, q);
        }
    }

    out.extend_from_slice(b"  0\nENDSEC\n  0\nEOF\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use crate::common::decode_text;

    use super::*;

    fn face(corners: &str) -> String {
        format!("0\nSECTION\n2\nENTITIES\n0\n3DFACE\n8\nA\n{corners}0\nENDSEC\n0\nEOF\n")
    }

    const CORNERS: &str = "10\n0\n20\n0\n30\n0\n11\n1\n21\n0\n31\n0\n12\n0\n22\n1\n32\n0\n";

    #[test]
    fn a_file_without_eof_is_an_error_naming_its_last_line() {
        let full = face(CORNERS);
        assert!(read(full.as_bytes()).is_ok());
        let cut = &full[..full.find("0\nENDSEC").unwrap()];
        let e = read(cut.as_bytes()).unwrap_err().to_string();
        assert!(e.contains("line 26") && e.contains("EOF"), "{e}");
        assert!(read(b"").is_err());
    }

    #[test]
    fn paper_space_entities_are_skipped_with_a_warning() {
        let two = face(CORNERS).replace(
            "0\nENDSEC",
            &format!("0\n3DFACE\n8\nTITLE\n67\n1\n{CORNERS}0\nPOLYLINE\n67\n1\n70\n8\n0\nVERTEX\n10\n0\n20\n0\n30\n0\n0\nSEQEND\n0\nENDSEC"),
        );
        let d = read(two.as_bytes()).unwrap();
        assert_eq!(d.mesh.unwrap().n_faces(), 1);
        assert!(d.polylines.is_none());
        assert_eq!(
            d.warnings,
            ["skipped 2 paper space entities (group 67 = 1); only model space is read"]
        );
    }

    #[test]
    fn a_utf8_byte_order_mark_is_skipped() {
        let mut b = b"\xEF\xBB\xBF".to_vec();
        b.extend(face(CORNERS).bytes());
        assert_eq!(read(&b).unwrap().mesh.unwrap().n_faces(), 1);
    }

    fn mesh(level: i64, count: &str, face: &str) -> String {
        let v = "10\n0\n20\n0\n30\n0\n10\n1\n20\n0\n30\n0\n10\n0\n20\n1\n30\n0\n";
        format!(
            "0\nSECTION\n2\nENTITIES\n0\nMESH\n8\nA\n71\n2\n72\n0\n91\n{level}\n92\n{count}\n{v}93\n4\n90\n3\n{face}0\nENDSEC\n0\nEOF\n"
        )
    }

    #[test]
    fn a_smoothed_mesh_warns_that_only_its_cage_is_read() {
        let flat = read(mesh(0, "3", "90\n0\n90\n1\n90\n2\n").as_bytes()).unwrap();
        assert!(flat.warnings.is_empty());
        let smooth = read(mesh(2, "3", "90\n0\n90\n1\n90\n2\n").as_bytes()).unwrap();
        assert_eq!(smooth.mesh.unwrap().n_faces(), 1);
        assert!(smooth.warnings[0].contains("level-0 cage of 1 MESH"));
    }

    #[test]
    fn entity_errors_name_the_line_of_the_group() {
        let e = |s: String| read(s.as_bytes()).unwrap_err().to_string();
        let count = e(mesh(0, "2000000000", "90\n0\n90\n1\n90\n2\n"));
        assert!(
            count.starts_with("line 16: MESH entity: vertex list ends early"),
            "{count}"
        );
        let index = e(mesh(0, "3", "90\n0\n90\n9\n90\n2\n"));
        assert!(
            index.starts_with("line 42: MESH entity: face uses vertex 9"),
            "{index}"
        );
        let nan = e(face(&CORNERS.replace("21\n0\n", "21\nnan\n")));
        assert!(
            nan.starts_with("line 18: group 21 value \"nan\" is not finite"),
            "{nan}"
        );
    }

    #[test]
    fn a_3dface_missing_a_corner_group_is_an_error() {
        let e = read(face(&CORNERS.replace("22\n1\n", "")).as_bytes())
            .unwrap_err()
            .to_string();
        assert!(e.contains("3DFACE has no group 22"), "{e}");
    }

    #[test]
    fn cp1252_fallback_decodes_high_bytes() {
        assert_eq!(decode_text(b"caf\xe9 \x80"), "caf\u{e9} \u{20AC}");
        assert_eq!(decode_text("caf\u{e9}".as_bytes()), "caf\u{e9}");
    }

    #[test]
    fn unicode_escapes_are_replaced() {
        assert_eq!(unescape_unicode("A\\U+00E9B"), "A\u{e9}B");
        assert_eq!(unescape_unicode("bad\\U+zz"), "bad\\U+zz");
        assert_eq!(unescape_unicode("\\u+0041\\U+0042"), "AB");
        assert_eq!(unescape_unicode("\\U++041"), "\\U++041");
        assert_eq!(unescape_unicode("\\U+005CU+0041"), "\\U+0041");
    }

    #[test]
    fn layer_escape_inverts_unescape() {
        for l in [" A ", "X\\U+0041", "caf\u{e9}", "a\tb", "\\", "0"] {
            let e = escape_layer(l, "t").unwrap();
            assert!(e.bytes().all(|b| b.is_ascii_graphic()) || e.contains(' '));
            assert_eq!(e.trim(), e);
            assert_eq!(unescape_unicode(&e), l);
        }
        assert!(escape_layer("", "t").is_err());
        assert!(escape_layer("a\nb", "t").is_err());
        assert!(escape_layer("\u{1F600}", "t").is_err());
    }

    #[test]
    fn version_gates_the_cp1252_fallback() {
        let head = |v: &str| format!("  0\nSECTION\n  2\nHEADER\n  9\n$ACADVER\n  1\n{v}\n");
        assert!(!utf8_only(head("AC1015").as_bytes()));
        assert!(utf8_only(head("AC1021").as_bytes()));
        assert!(utf8_only(head("AC1032").as_bytes()));
        assert!(!utf8_only(b"no header"));
        assert!(dxf_text(b"caf\xe9", true).is_err());
        assert_eq!(dxf_text(b"caf\xe9", false).unwrap(), "caf\u{e9}");
    }

    #[test]
    fn arbitrary_axis_matches_identity_and_flip() {
        assert!(ocs([0.0, 0.0, 1.0]).is_none());
        let m = ocs([0.0, 0.0, -1.0]);
        let p = to_wcs(m, [1.0, 2.0, 3.0]);
        assert_eq!(p, [-1.0, 2.0, -3.0]);
    }
}
