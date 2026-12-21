//! AutoCAD DXF: group-code reader for ASCII and binary files, hand-written
//! ASCII R2000 writer.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use wireframes_core::{Column, ColumnData, Error, PointSet, Polylines, Result, Table};

use crate::common::{
    PolygonFan, Scanner, Welder, check_allowed_columns, cross, decode_text, find, fmt_at, fmt_err,
    fmt_f64, invalid, parse_int_lenient, tris_and_quads, unit_or_zero, unsup, unsupported_column,
};
use crate::{Data, DxfEntity, WriteOptions};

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

fn dxf_text(b: &[u8], utf8_only: bool) -> Result<String> {
    if !utf8_only {
        return Ok(decode_text(b));
    }
    String::from_utf8(b.to_vec())
        .map_err(|_| Error::format("dxf from AC1021 on must be UTF-8, but the text is not"))
}

/// Replaces AutoCAD `\U+XXXX` escapes in one left-to-right pass, so a decoded
/// backslash never starts another escape.
fn unescape_unicode(s: &str) -> String {
    let (mut out, mut rest) = (String::with_capacity(s.len()), s);
    while let Some(i) = rest.find('\\') {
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
    out
}

/// The inverse of `unescape_unicode` for a layer name: backslashes, edge spaces
/// and anything outside printable ASCII become `\U+XXXX`, so the name survives
/// the reader's trimming and an R2000 code page.
fn escape_layer(l: &str, what: &str) -> Result<String> {
    if l.is_empty() || l.contains(['\n', '\r']) {
        return Err(invalid!("{what} layer {l:?} is not a valid dxf layer name"));
    }
    let n = l.chars().count();
    let mut out = String::with_capacity(l.len());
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
    Ok(out)
}

struct Group {
    code: i32,
    value: String,
    line: Option<u64>,
}

impl Group {
    fn err(&self, m: impl Into<String>) -> Error {
        match self.line {
            Some(l) => Error::format_at(l, m),
            None => Error::format(m),
        }
    }

    fn f64(&self) -> Result<f64> {
        match self.value.trim().parse::<f64>() {
            Ok(x) if x.is_finite() => Ok(x),
            Ok(_) => Err(self.err(format!(
                "group {} value {:?} is not finite",
                self.code, self.value
            ))),
            Err(_) => Err(self.err(format!(
                "group {} value {:?} is not a number",
                self.code, self.value
            ))),
        }
    }

    fn i64(&self) -> Result<i64> {
        parse_int_lenient(self.value.trim()).ok_or_else(|| {
            self.err(format!(
                "group {} value {:?} is not an integer",
                self.code, self.value
            ))
        })
    }
}

fn ascii_groups(b: &[u8]) -> Result<Vec<Group>> {
    let text = dxf_text(b, utf8_only(b))?;
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::with_capacity(lines.len() / 2);
    let mut i = 0;
    while i < lines.len() {
        let c = lines[i].trim();
        if c.is_empty() && lines[i..].iter().all(|l| l.trim().is_empty()) {
            break;
        }
        let code = c
            .parse::<i32>()
            .map_err(|_| fmt_at!(i as u64 + 1, "expected a group code, found {c:?}"))?;
        let value = lines
            .get(i + 1)
            .ok_or_else(|| Error::format_at(i as u64 + 1, "group code without a value"))?
            .trim();
        out.push(Group {
            code,
            value: unescape_unicode(value),
            line: Some(i as u64 + 2),
        });
        if code == 0 && value == "EOF" {
            break;
        }
        i += 2;
    }
    Ok(out)
}

const BINARY_SENTINEL: &[u8] = b"AutoCAD Binary DXF\r\n\x1a\0";

fn binary_groups(b: &[u8]) -> Result<Vec<Group>> {
    let short = || Error::format("binary dxf ends inside a group");
    let two_byte = b.get(1) == Some(&0);
    let utf8 = utf8_only(b);
    let mut s = Scanner::new(b);
    let mut out = Vec::new();
    macro_rules! rd {
        ($t:ty) => {
            s.read_le::<$t>().ok_or_else(short)?
        };
    }
    while s.pos < s.b.len() {
        let code = if two_byte {
            rd!(i16) as i32
        } else {
            match rd!(u8) {
                255 => rd!(i16) as i32,
                c => c as i32,
            }
        };
        let value = match code {
            10..=59 | 110..=149 | 210..=239 | 460..=469 | 1010..=1059 => fmt_f64(rd!(f64)),
            60..=79 | 170..=179 | 270..=289 | 370..=389 | 400..=409 | 1060..=1070 => {
                rd!(i16).to_string()
            }
            90..=99 | 420..=429 | 440..=459 | 1071 => rd!(i32).to_string(),
            160..=169 => rd!(i64).to_string(),
            290..=299 => rd!(u8).to_string(),
            310..=319 | 1004 => {
                let n = rd!(u8) as usize;
                s.take(n)
                    .ok_or_else(short)?
                    .iter()
                    .map(|x| format!("{x:02X}"))
                    .collect()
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
                let n = s.b[s.pos..]
                    .iter()
                    .position(|&c| c == 0)
                    .ok_or_else(short)?;
                let text = unescape_unicode(&dxf_text(&s.b[s.pos..s.pos + n], utf8)?);
                s.pos += n + 1;
                text
            }
            _ => return Err(fmt_err!("unknown binary dxf group code {code}")),
        };
        let eof = code == 0 && value == "EOF";
        out.push(Group {
            code,
            value,
            line: None,
        });
        if eof {
            break;
        }
    }
    Ok(out)
}

fn first(body: &[Group], code: i32) -> Option<&Group> {
    body.iter().find(|g| g.code == code)
}

fn f_or(body: &[Group], code: i32, default: f64) -> Result<f64> {
    first(body, code).map_or(Ok(default), Group::f64)
}

fn i_or(body: &[Group], code: i32, default: i64) -> Result<i64> {
    first(body, code).map_or(Ok(default), Group::i64)
}

fn point(body: &[Group], code: i32) -> Result<[f64; 3]> {
    Ok([
        f_or(body, code, 0.0)?,
        f_or(body, code + 10, 0.0)?,
        f_or(body, code + 20, 0.0)?,
    ])
}

fn extrusion(body: &[Group]) -> Result<[f64; 3]> {
    Ok([
        f_or(body, 210, 0.0)?,
        f_or(body, 220, 0.0)?,
        f_or(body, 230, 1.0)?,
    ])
}

/// A point whose x, y and z groups must all be present.
fn required_point(kind: &str, head: &Group, body: &[Group], code: i32) -> Result<[f64; 3]> {
    let mut p = [0.0; 3];
    for (k, c) in [code, code + 10, code + 20].into_iter().enumerate() {
        p[k] = first(body, c)
            .ok_or_else(|| head.err(format!("{kind} has no group {c}")))?
            .f64()?;
    }
    Ok(p)
}

const BYLAYER: i64 = 256;

fn layer(body: &[Group]) -> String {
    first(body, 8).map_or_else(|| "0".to_string(), |g| g.value.clone())
}

fn color(body: &[Group]) -> Result<i64> {
    i_or(body, 62, BYLAYER)
}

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

fn to_wcs(m: Option<[[f64; 3]; 3]>, p: [f64; 3]) -> [f64; 3] {
    match m {
        None => p,
        Some([ax, ay, n]) => std::array::from_fn(|k| p[0] * ax[k] + p[1] * ay[k] + p[2] * n[k]),
    }
}

#[derive(Default)]
struct LayerColor {
    layers: Vec<String>,
    colors: Vec<i64>,
}

impl LayerColor {
    fn push(&mut self, layer: String, color: i64) {
        self.layers.push(layer);
        self.colors.push(color);
    }

    fn push_n(&mut self, layer: &str, color: i64, n: usize) {
        self.layers
            .extend(std::iter::repeat_n(layer.to_string(), n));
        self.colors.extend(std::iter::repeat_n(color, n));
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

#[derive(Default)]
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
    fn vid(&mut self, p: [f64; 3]) -> u32 {
        self.weld.insert(p)
    }

    fn face(&mut self, corners: &[u32], layer: &str, color: i64) {
        let n = self.fan.push(corners, 0);
        self.face_attrs.push_n(layer, color, n);
    }

    fn part(&mut self, v: Vec<[f64; 3]>, closed: bool, body: &[Group]) -> Result<()> {
        let (layer, color, feature) = (layer(body), color(body)?, xdata_feature(body)?);
        if v.is_empty() {
            self.short_parts += 1;
            return Ok(());
        }
        self.closed.push(closed && v.len() >= 3);
        self.parts.push(v);
        self.part_attrs.push(layer, color);
        self.part_feature.push(feature);
        Ok(())
    }
}

const WIREFRAMES_APP: &str = "WIREFRAMES";

/// The feature index in a `WIREFRAMES` extended-data block, written on every part of
/// a feature with several parts.
fn xdata_feature(body: &[Group]) -> Result<Option<i64>> {
    let Some(k) = body
        .iter()
        .position(|g| g.code == 1001 && g.value == WIREFRAMES_APP)
    else {
        return Ok(None);
    };
    body[k + 1..]
        .iter()
        .take_while(|g| g.code != 1001)
        .find(|g| g.code == 1071)
        .map(Group::i64)
        .transpose()
}

fn polyline(out: &mut Out, start: &Group, head: &[Group], verts: &[&[Group]]) -> Result<()> {
    let (flags, lay, col) = (i_or(head, 70, 0)?, layer(head), color(head)?);
    let vflag = |v: &[Group]| i_or(v, 70, 0);
    if flags & 64 != 0 {
        let mut local = Vec::new();
        for v in verts {
            if vflag(v)? & 192 == 192 {
                local.push(out.vid(point(v, 10)?));
            }
        }
        for v in verts {
            if vflag(v)? & 192 != 128 {
                continue;
            }
            let mut ids = Vec::with_capacity(4);
            for g in (71..=74).filter_map(|c| first(v, c)) {
                let k = g.i64()?.unsigned_abs() as usize;
                if k > 0 {
                    ids.push(*local.get(k - 1).ok_or_else(|| {
                        g.err(format!("polyface face uses vertex {k} of {}", local.len()))
                    })?);
                }
            }
            if ids.len() == 4 && ids[3] == ids[2] {
                ids.pop();
            }
            if ids.len() < 3 {
                out.fan.push(&ids, 0);
            } else {
                out.face(&ids, &lay, first(v, 62).map_or(Ok(col), Group::i64)?);
            }
        }
        return Ok(());
    }
    if flags & 16 != 0 {
        let fitted = i_or(head, 75, 0)? != 0 && flags & 4 != 0;
        let (cm, cn) = if fitted { (73, 74) } else { (71, 72) };
        let (m, n) = (
            i_or(head, cm, 0)?.max(0) as usize,
            i_or(head, cn, 0)?.max(0) as usize,
        );
        let mut grid = Vec::new();
        for v in verts {
            if !(fitted && vflag(v)? & 16 != 0) {
                grid.push(out.vid(point(v, 10)?));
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
        for v in verts {
            if vflag(v)? & 16 == 0 {
                pts.push(point(v, 10)?);
            }
        }
    } else {
        let (elevation, m) = (f_or(head, 30, 0.0)?, ocs(extrusion(head)?));
        for v in verts {
            if vflag(v)? & 16 == 0 {
                out.bulges += usize::from(f_or(v, 42, 0.0)? != 0.0);
                pts.push(to_wcs(m, [f_or(v, 10, 0.0)?, f_or(v, 20, 0.0)?, elevation]));
            }
        }
    }
    out.part(pts, flags & 1 != 0, head)
}

fn lwpolyline(out: &mut Out, body: &[Group]) -> Result<()> {
    let (elevation, m) = (f_or(body, 38, 0.0)?, ocs(extrusion(body)?));
    let mut xy: Vec<[f64; 2]> = Vec::new();
    for g in body {
        match g.code {
            10 => xy.push([g.f64()?, 0.0]),
            20 => {
                if let Some(p) = xy.last_mut() {
                    p[1] = g.f64()?;
                }
            }
            42 if g.f64()? != 0.0 => out.bulges += 1,
            _ => {}
        }
    }
    let pts = xy
        .iter()
        .map(|p| to_wcs(m, [p[0], p[1], elevation]))
        .collect();
    out.part(pts, i_or(body, 70, 0)? & 1 != 0, body)
}

fn mesh_entity(out: &mut Out, head: &Group, body: &[Group]) -> Result<()> {
    let bad = |g: &Group, m: &str| g.err(format!("MESH entity: {m}"));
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
    let (verts, list, lay, col) = (
        verts.unwrap_or_default(),
        list.unwrap_or_default(),
        layer(body),
        color(body)?,
    );
    let mut i = 0;
    while i < list.len() {
        let n = usize::try_from(list[i].i64()?).map_err(|_| bad(&list[i], "negative face size"))?;
        let ids = list
            .get(i + 1..i + 1 + n)
            .ok_or_else(|| bad(list.last().unwrap_or(head), "face list ends inside a face"))?
            .iter()
            .map(|g| {
                let k = g.i64()?;
                usize::try_from(k)
                    .ok()
                    .and_then(|k| verts.get(k).copied())
                    .ok_or_else(|| bad(g, &format!("face uses vertex {k} of {}", verts.len())))
            })
            .collect::<Result<Vec<u32>>>()?;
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

fn take_polyline_verts<'a>(
    entities: &[(&str, &Group, &'a [Group])],
    k: &mut usize,
) -> Vec<&'a [Group]> {
    let mut verts = Vec::new();
    while *k < entities.len() && entities[*k].0 == "VERTEX" {
        verts.push(entities[*k].2);
        *k += 1;
    }
    if *k < entities.len() && entities[*k].0 == "SEQEND" {
        *k += 1;
    }
    verts
}

pub fn read(r: &[u8]) -> Result<Data> {
    let binary = r.starts_with(BINARY_SENTINEL);
    let groups = match r.strip_prefix(BINARY_SENTINEL) {
        Some(rest) => binary_groups(rest)?,
        None => ascii_groups(r.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(r))?,
    };
    if !groups
        .last()
        .is_some_and(|g| g.code == 0 && g.value == "EOF")
    {
        let m = "file ends without the 0/EOF group; it is truncated";
        return Err(groups.last().map_or_else(|| Error::format(m), |g| g.err(m)));
    }
    let mut entities: Vec<(&str, &Group, &[Group])> = Vec::new();
    let (mut section, mut length_unit, mut i) = (String::new(), None, 0);
    while i < groups.len() {
        if groups[i].code != 0 {
            i += 1;
            continue;
        }
        let kind = groups[i].value.as_str();
        let end = (i + 1..groups.len())
            .find(|&j| groups[j].code == 0)
            .unwrap_or(groups.len());
        let body = &groups[i + 1..end];
        match kind {
            "SECTION" => {
                section = first(body, 2).map(|g| g.value.clone()).unwrap_or_default();
                if section == "HEADER" {
                    for (k, g) in body.iter().enumerate() {
                        if g.code == 9
                            && g.value == "$INSUNITS"
                            && let Some(v) = body.get(k + 1).filter(|v| v.code == 70)
                        {
                            length_unit = unit_name(v.i64()?).map(String::from);
                        }
                    }
                }
            }
            "ENDSEC" => section.clear(),
            "EOF" => break,
            _ if section == "ENTITIES" => entities.push((kind, &groups[i], body)),
            _ => {}
        }
        i = end;
    }
    let (mut out, mut k) = (Out::default(), 0);
    while k < entities.len() {
        let (kind, head, body) = entities[k];
        k += 1;
        if i_or(body, 67, 0)? == 1 && !matches!(kind, "VERTEX" | "SEQEND") {
            out.paper += 1;
            if kind == "POLYLINE" {
                take_polyline_verts(&entities, &mut k);
            }
            continue;
        }
        match kind {
            "3DFACE" => {
                let mut ids = Vec::with_capacity(4);
                for c in [10, 11, 12] {
                    let p = required_point(kind, head, body, c)?;
                    ids.push(out.vid(p));
                }
                if [13, 23, 33].iter().any(|&c| first(body, c).is_some()) {
                    let d = out.vid(required_point(kind, head, body, 13)?);
                    if d != ids[2] {
                        ids.push(d);
                    }
                }
                out.face(&ids, &layer(body), color(body)?);
            }
            "POLYLINE" => {
                let verts = take_polyline_verts(&entities, &mut k);
                polyline(&mut out, head, body, &verts)?;
            }
            "LWPOLYLINE" => lwpolyline(&mut out, body)?,
            "LINE" => out.part(vec![point(body, 10)?, point(body, 11)?], false, body)?,
            "POINT" => {
                out.points.push(point(body, 10)?);
                out.point_attrs.push(layer(body), color(body)?);
            }
            "MESH" if !binary => mesh_entity(&mut out, head, body)?,
            "VERTEX" | "SEQEND" => {}
            other => *out.skipped.entry(other.to_string()).or_default() += 1,
        }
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

/// Per-row layer and color (`None` means BYLAYER) from a table holding at most
/// `layer`, `color` and the names in `extra`.
fn layer_color(
    table: &Table,
    extra: &[&str],
    what: &str,
    opts: &WriteOptions,
) -> Result<(Vec<String>, Vec<Option<i64>>)> {
    let rows = table.rows();
    let (mut layers, mut colors) = (vec!["0".to_string(); rows], vec![None; rows]);
    for (name, col) in table.names().iter().zip(table.columns()) {
        match (name.as_str(), &col.data) {
            ("layer", ColumnData::Utf8(v)) => {
                for i in 0..rows {
                    if col.is_valid(i) {
                        layers[i] = escape_layer(&v[i], what)?;
                    }
                }
            }
            ("color", ColumnData::Int64(v)) => {
                for i in 0..rows {
                    if col.is_valid(i) && v[i] != BYLAYER {
                        colors[i] = Some(v[i]);
                    }
                }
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
    Ok((layers, colors))
}

struct W(String);

impl W {
    fn g(&mut self, code: i32, value: impl std::fmt::Display) {
        let _ = write!(self.0, "{code:>3}\n{value}\n");
    }

    fn p(&mut self, code: i32, p: [f64; 3]) {
        for (k, x) in p.into_iter().enumerate() {
            self.g(code + k as i32 * 10, fmt_f64(x));
        }
    }

    fn entity(&mut self, kind: &str, layer: &str, color: Option<i64>) {
        self.g(0, kind);
        self.g(8, layer);
        if let Some(c) = color {
            self.g(62, c);
        }
    }

    fn polyline_head(&mut self, layer: &str, color: Option<i64>, flags: i32) {
        self.entity("POLYLINE", layer, color);
        self.g(66, 1);
        self.p(10, [0.0; 3]);
        self.g(70, flags);
    }

    fn vertex(&mut self, layer: &str, color: Option<i64>, p: [f64; 3], flags: i32) {
        self.entity("VERTEX", layer, color);
        self.p(10, p);
        self.g(70, flags);
    }
}

const POLYFACE_MAX: usize = 32767;

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    if data.grid.is_some() {
        return Err(Error::Unsupported(
            "dxf cannot store an unstructured grid; write .vtu".into(),
        ));
    }
    let mut ents = W(String::new());
    let mut used: Vec<String> = vec!["0".to_string()];
    let mut note = |l: &str| {
        if !used.iter().any(|u| u == l) {
            used.push(l.to_string());
        }
    };
    if let Some(m) = &data.mesh {
        check_allowed_columns("dxf", "vertex", m.vertex_attributes(), &[], opts)?;
        let faces = tris_and_quads(m)?;
        let (layers, colors) = layer_color(m.face_attributes(), &["polygon"], "face", opts)?;
        let v = m.vertices();
        match opts.dxf_entity {
            DxfEntity::Face3d => {
                for &(k, ids, n) in &faces {
                    note(&layers[k]);
                    ents.entity("3DFACE", &layers[k], colors[k]);
                    for (c, &id) in ids[..n as usize].iter().enumerate() {
                        ents.p(10 + c as i32, v[id as usize]);
                    }
                    if n == 3 {
                        ents.p(13, v[ids[2] as usize]);
                    }
                }
            }
            DxfEntity::Polyface => {
                let mut s = 0;
                while s < faces.len() {
                    let lay = &layers[faces[s].0];
                    note(lay);
                    let (mut local, mut order, mut e) = (HashMap::new(), Vec::new(), s);
                    while e < faces.len() && layers[faces[e].0] == *lay && e - s < POLYFACE_MAX {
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
                    ents.polyline_head(lay, None, 64);
                    ents.g(71, order.len());
                    ents.g(72, e - s);
                    for &id in &order {
                        ents.vertex(lay, None, v[id as usize], 192);
                    }
                    for &(k, ids, n) in &faces[s..e] {
                        ents.vertex(lay, colors[k], [0.0; 3], 128);
                        for (c, id) in ids[..n as usize].iter().enumerate() {
                            ents.g(71 + c as i32, local[id]);
                        }
                    }
                    ents.entity("SEQEND", lay, None);
                    s = e;
                }
            }
        }
    }
    if let Some(pl) = &data.polylines {
        check_allowed_columns("dxf", "polyline vertex", pl.vertex_attributes(), &[], opts)?;
        let (layers, colors) = layer_color(pl.attributes(), &[], "polyline", opts)?;
        for f in 0..pl.len() {
            note(&layers[f]);
            let parts = pl.feature_parts(f);
            if parts.is_empty() {
                return Err(unsup!(
                    "dxf cannot store polyline feature {f}: it has no parts"
                ));
            }
            for p in parts.clone() {
                ents.polyline_head(&layers[f], colors[f], 8 | pl.closed()[p] as i32);
                if parts.len() > 1 {
                    ents.g(1001, WIREFRAMES_APP);
                    ents.g(1071, f);
                }
                for &q in pl.part(p) {
                    ents.vertex(&layers[f], None, q, 32);
                }
                ents.entity("SEQEND", &layers[f], None);
            }
        }
    }
    if let Some(ps) = &data.points {
        let (layers, colors) = layer_color(ps.attributes(), &[], "point", opts)?;
        for (i, &q) in ps.coords().iter().enumerate() {
            note(&layers[i]);
            ents.entity("POINT", &layers[i], colors[i]);
            ents.p(10, q);
        }
    }
    let unit = data.first_length_unit().map_or(0, unit_code);
    let mut out = format!(
        "  0\nSECTION\n  2\nHEADER\n  9\n$ACADVER\n  1\nAC1015\n  9\n$INSUNITS\n 70\n{unit}\n  0\nENDSEC\n  0\nSECTION\n  2\nTABLES\n  0\nTABLE\n  2\nLAYER\n 70\n{}\n",
        used.len()
    );
    for l in &used {
        let _ = write!(
            out,
            "  0\nLAYER\n  2\n{l}\n 70\n0\n 62\n7\n  6\nCONTINUOUS\n"
        );
    }
    let _ = write!(
        out,
        "  0\nENDTAB\n  0\nTABLE\n  2\nAPPID\n 70\n1\n  0\nAPPID\n  2\n{WIREFRAMES_APP}\n 70\n0\n  0\nENDTAB\n  0\nENDSEC\n  0\nSECTION\n  2\nENTITIES\n{}  0\nENDSEC\n  0\nEOF\n",
        ents.0
    );
    Ok(out.into_bytes())
}

#[cfg(test)]
mod tests {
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
