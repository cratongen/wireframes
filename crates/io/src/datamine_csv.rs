//! Datamine wireframe CSV pairs: `_pt.csv` points and `_tr.csv` triangles.

use std::borrow::Cow;
use std::path::Path;

use wireframes_core::{Column, ColumnData, Error, Mesh, Result, Table};

use crate::common::{
    FxHashMap, SKIP_HINT, decode_text_cow, f64_to_i64, find_byte, fits_exact_f64, fmt_at, fmt_err,
    fx_map_with_capacity, invalid, par_format_into, parse_f64_bytes, parse_i64_bytes, push_f64,
    push_i64, push_u32, push_usize, unsupported_column,
};
use crate::{Data, DataRef, WriteOptions};

const NULL: f64 = -1.0e30;
const TRIANGLE_IDS: [&str; 4] = ["TRIANGLE", "TRIANG", "TRI", "TRISOL"];

/// `;` when the header record has a `;` outside quotes, else `,`.
fn sniff(b: &[u8]) -> u8 {
    let mut quoted = false;
    for &c in b {
        match c {
            b'"' => quoted = !quoted,
            b';' if !quoted => return b';',
            b'\n' if !quoted => break,
            _ => {}
        }
    }
    b','
}

/// Borrowed field parsed from a CSV byte slice.
struct RawField<'a> {
    raw: &'a str,
    quoted: bool,
}

impl<'a> RawField<'a> {
    #[inline]
    fn text(&self) -> Cow<'a, str> {
        let t = self.raw.trim();
        if let Some(inner) = t.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            if find_byte(inner.as_bytes(), b'"').is_some() {
                Cow::Owned(inner.replace("\"\"", "\""))
            } else {
                Cow::Borrowed(inner)
            }
        } else {
            Cow::Borrowed(t)
        }
    }

    #[inline]
    fn is_empty_unquoted(&self) -> bool {
        !self.quoted && self.raw.trim().is_empty()
    }
}

/// Streaming byte-slice CSV record reader. Reuses one `fields` scratch vector
/// across all records — zero per-record heap allocations.
struct CsvReader<'a> {
    text: &'a str,
    pos: usize,
    line: u64,
    delim: u8,
    file: &'static str,
}

impl<'a> CsvReader<'a> {
    fn new(text: &'a str, delim: u8, file: &'static str) -> Self {
        Self {
            text,
            pos: 0,
            line: 1,
            delim,
            file,
        }
    }

    /// Reads the next non-blank record into `fields`, returning its 1-based start line.
    fn next_record(&mut self, fields: &mut Vec<RawField<'a>>) -> Result<Option<u64>> {
        let b = self.text.as_bytes();
        let len = b.len();
        'records: loop {
            if self.pos >= len {
                return Ok(None);
            }
            fields.clear();
            let start_line = self.line;
            let mut field_start = self.pos;
            let mut quoted = false;
            let mut i = self.pos;

            while i < len {
                let c = b[i];
                if c == b'"' {
                    quoted = !quoted;
                    i += 1;
                } else if !quoted && c == self.delim {
                    let raw = &self.text[field_start..i];
                    let is_q = raw.trim_start().starts_with('"');
                    fields.push(RawField { raw, quoted: is_q });
                    i += 1;
                    field_start = i;
                } else if c == b'\n' {
                    self.line += 1;
                    if !quoted {
                        let mut end = i;
                        if end > field_start && b[end - 1] == b'\r' {
                            end -= 1;
                        }
                        let raw = &self.text[field_start..end];
                        let is_q = raw.trim_start().starts_with('"');
                        fields.push(RawField { raw, quoted: is_q });
                        self.pos = i + 1;
                        if !(fields.len() == 1 && fields[0].text().is_empty()) {
                            return Ok(Some(start_line));
                        }
                        continue 'records;
                    }
                    i += 1;
                } else {
                    i += 1;
                }
            }

            if quoted {
                return Err(fmt_at!(
                    start_line,
                    "{} has a quote that is never closed",
                    self.file
                ));
            }
            let mut end = len;
            if end > field_start && b[end - 1] == b'\r' {
                end -= 1;
            }
            let raw = &self.text[field_start..end];
            let is_q = raw.trim_start().starts_with('"');
            fields.push(RawField { raw, quoted: is_q });
            self.pos = len;
            if !(fields.len() == 1 && fields[0].text().is_empty()) {
                return Ok(Some(start_line));
            }
            return Ok(None);
        }
    }
}

#[inline]
fn parse_num_field(s: &str, delim: u8) -> Option<f64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    if delim == b';' && find_byte(bytes, b',').is_some() {
        if bytes.len() <= 64 {
            let mut buf = [0u8; 64];
            for (d, &c) in buf.iter_mut().zip(bytes) {
                *d = if c == b',' { b'.' } else { c };
            }
            return parse_f64_bytes(&buf[..bytes.len()]);
        }
        return s.replace(',', ".").parse().ok();
    }
    parse_f64_bytes(bytes)
}

#[inline]
fn parse_value_field(
    file: &'static str,
    header: &[String],
    line: u64,
    field: &RawField<'_>,
    c: usize,
    delim: u8,
) -> Result<f64> {
    let text = field.text();
    match parse_num_field(&text, delim) {
        Some(v) if v != NULL && v.is_finite() => Ok(v),
        Some(v) if v != NULL => Err(fmt_at!(line, "{file} {} {v} is not finite", header[c])),
        _ => Err(fmt_at!(
            line,
            "{file} {} {:?} is not a number",
            header[c],
            text
        )),
    }
}

#[inline]
fn parse_id_field(
    file: &'static str,
    header: &[String],
    line: u64,
    field: &RawField<'_>,
    c: usize,
    delim: u8,
) -> Result<i64> {
    // Fast integer path before float fallback.
    if !field.quoted {
        let trimmed = field.raw.trim().as_bytes();
        if let Some(id) = parse_i64_bytes(trimmed)
            && id.abs() < 9_000_000_000_000_000
        {
            return Ok(id);
        }
    }
    let v = parse_value_field(file, header, line, field, c, delim)?;
    f64_to_i64(v).ok_or_else(|| fmt_at!(line, "{file} {} {v} is not an integer", header[c]))
}

/// Adaptive extra-column accumulator: starts as Float64 and switches to Utf8
/// only if a quoted or non-numeric value appears.
struct ExtraCol {
    col_idx: usize,
    name: String,
    quoted: bool,
    nums: Option<Vec<Option<f64>>>,
    raw: Vec<String>,
}

impl ExtraCol {
    fn new(col_idx: usize, name: String, est_rows: usize) -> Self {
        Self {
            col_idx,
            name,
            quoted: false,
            nums: Some(Vec::with_capacity(est_rows)),
            raw: Vec::with_capacity(est_rows),
        }
    }

    #[inline]
    fn push(&mut self, field: &RawField<'_>, delim: u8) {
        let text = field.text();
        self.quoted |= field.quoted;
        if self.quoted {
            self.nums = None;
        }
        if let Some(nums) = &mut self.nums {
            if text.is_empty() {
                nums.push(None);
            } else if let Some(v) = parse_num_field(&text, delim) {
                nums.push((v != NULL).then_some(v));
            } else {
                self.nums = None;
            }
        }
        self.raw.push(text.into_owned());
    }

    fn finish(self) -> Result<(String, Column)> {
        let (col, valid): (Column, Vec<bool>) = match self.nums {
            Some(v) => (
                Column::f64(v.iter().map(|x| x.unwrap_or(f64::NAN)).collect()),
                v.iter().map(Option::is_some).collect(),
            ),
            None => {
                let valid = self.raw.iter().map(|s| !s.is_empty()).collect();
                (Column::utf8(self.raw), valid)
            }
        };
        let col = if valid.iter().all(|&v| v) {
            col
        } else {
            col.with_valid(valid)?
        };
        Ok((self.name, col))
    }
}

fn find_col(header: &[String], names: &[&str]) -> Option<usize> {
    names
        .iter()
        .find_map(|n| header.iter().position(|h| h.eq_ignore_ascii_case(n)))
}

fn need_col(header: &[String], file: &'static str, name: &str) -> Result<usize> {
    find_col(header, &[name])
        .ok_or_else(|| fmt_err!("{file} has no {name} column; columns are {header:?}"))
}

fn parse_header<'a>(
    reader: &mut CsvReader<'a>,
    fields: &mut Vec<RawField<'a>>,
) -> Result<Vec<String>> {
    if reader.next_record(fields)?.is_none() {
        return Err(fmt_err!("{} is empty", reader.file));
    }
    while fields.last().is_some_and(RawField::is_empty_unquoted) {
        fields.pop();
    }
    Ok(fields.iter().map(|f| f.text().into_owned()).collect())
}

#[inline]
fn normalize_row(
    fields: &mut Vec<RawField<'_>>,
    header_len: usize,
    line: u64,
    file: &'static str,
) -> Result<()> {
    while fields.len() > header_len && fields.last().is_some_and(RawField::is_empty_unquoted) {
        fields.pop();
    }
    if fields.len() != header_len {
        return Err(fmt_at!(
            line,
            "{file} row has {} fields, header has {header_len}",
            fields.len()
        ));
    }
    Ok(())
}

/// PID -> vertex index lookup: zero-memory fast path for standard 1..=N PIDs,
/// dense `Vec<u32>` for compact ranges, else `FxHashMap<i64, u32>`.
enum PidMap {
    Sequential(usize),
    Dense { min: i64, table: Vec<u32> },
    Sparse(FxHashMap<i64, u32>),
}

impl PidMap {
    #[inline]
    fn get(&self, pid: i64) -> Option<u32> {
        match self {
            PidMap::Sequential(n) => {
                if pid >= 1 && pid <= *n as i64 {
                    Some((pid - 1) as u32)
                } else {
                    None
                }
            }
            PidMap::Dense { min, table } => {
                let off = pid.checked_sub(*min)?;
                if off >= 0 && (off as usize) < table.len() {
                    let v = table[off as usize];
                    (v != u32::MAX).then_some(v)
                } else {
                    None
                }
            }
            PidMap::Sparse(map) => map.get(&pid).copied(),
        }
    }
}

/// Reads a `_pt.csv` and `_tr.csv` pair.
pub fn read(pt: &[u8], tr: &[u8]) -> Result<Data> {
    read_pair(pt, tr, None)
}

/// As [`read`]; with `paths = Some((pt, tr))` a format error names the file of
/// the pair that holds it.
pub(crate) fn read_pair(pt: &[u8], tr: &[u8], paths: Option<(&Path, &Path)>) -> Result<Data> {
    let at = |p: Option<&Path>, e: Error| match p {
        Some(p) => e.with_path(p),
        None => e,
    };
    let (vertices, index, vertex_table) =
        read_points(pt).map_err(|e| at(paths.map(|(p, _)| p), e))?;
    let (triangles, face_table) =
        read_triangles(tr, &index).map_err(|e| at(paths.map(|(_, t)| t), e))?;
    let mesh = Mesh::new(vertices, triangles)?.with_attributes(vertex_table, face_table)?;
    Ok(Data {
        mesh: Some(mesh),
        ..Data::default()
    })
}

fn read_points(pt: &[u8]) -> Result<(Vec<[f64; 3]>, PidMap, Table)> {
    let text_cow = decode_text_cow(pt);
    let text = text_cow.strip_prefix('\u{feff}').unwrap_or(&text_cow);
    let delim = sniff(text.as_bytes());
    let mut reader = CsvReader::new(text, delim, "_pt.csv");
    let mut fields = Vec::with_capacity(16);
    let header = parse_header(&mut reader, &mut fields)?;
    let cols = [
        need_col(&header, "_pt.csv", "XP")?,
        need_col(&header, "_pt.csv", "YP")?,
        need_col(&header, "_pt.csv", "ZP")?,
        need_col(&header, "_pt.csv", "PID")?,
    ];
    let est = text.len() / 36;
    let mut vertices = Vec::with_capacity(est);
    let mut extras: Vec<ExtraCol> = header
        .iter()
        .enumerate()
        .filter(|(c, _)| !cols.contains(c))
        .map(|(c, name)| ExtraCol::new(c, name.clone(), est))
        .collect();

    let mut seq_1_based = true;
    let mut sparse: FxHashMap<i64, u32> = FxHashMap::default();
    let mut min_pid = i64::MAX;
    let mut max_pid = i64::MIN;
    let mut first_row = true;

    while let Some(line) = reader.next_record(&mut fields)? {
        normalize_row(&mut fields, header.len(), line, "_pt.csv")?;
        if first_row {
            first_row = false;
            if parse_num_field(&fields[cols[0]].text(), delim).is_none() {
                continue;
            }
        }
        let xyz = [
            parse_value_field("_pt.csv", &header, line, &fields[cols[0]], cols[0], delim)?,
            parse_value_field("_pt.csv", &header, line, &fields[cols[1]], cols[1], delim)?,
            parse_value_field("_pt.csv", &header, line, &fields[cols[2]], cols[2], delim)?,
        ];
        let pid = parse_id_field("_pt.csv", &header, line, &fields[cols[3]], cols[3], delim)?;
        let k = vertices.len();
        if seq_1_based {
            if pid == (k as i64) + 1 {
                // Still sequential 1..=N
            } else {
                seq_1_based = false;
                sparse = fx_map_with_capacity(est.max(k + 16));
                for prev in 0..k {
                    sparse.insert((prev as i64) + 1, prev as u32);
                }
                if k > 0 {
                    min_pid = 1;
                    max_pid = k as i64;
                }
                if sparse.insert(pid, k as u32).is_some() {
                    return Err(fmt_at!(line, "duplicate PID {pid} in _pt.csv"));
                }
                min_pid = min_pid.min(pid);
                max_pid = max_pid.max(pid);
            }
        } else {
            if sparse.insert(pid, k as u32).is_some() {
                return Err(fmt_at!(line, "duplicate PID {pid} in _pt.csv"));
            }
            min_pid = min_pid.min(pid);
            max_pid = max_pid.max(pid);
        }
        vertices.push(xyz);
        for ex in &mut extras {
            ex.push(&fields[ex.col_idx], delim);
        }
    }

    let pid_map = if seq_1_based {
        PidMap::Sequential(vertices.len())
    } else if !vertices.is_empty()
        && let Some(span) = max_pid.checked_sub(min_pid)
        && span >= 0
        && (span as u64) <= (vertices.len() as u64).saturating_mul(4).min(64_000_000)
    {
        let mut table = vec![u32::MAX; span as usize + 1];
        for (pid, idx) in sparse {
            table[(pid - min_pid) as usize] = idx;
        }
        PidMap::Dense {
            min: min_pid,
            table,
        }
    } else {
        PidMap::Sparse(sparse)
    };

    let mut vt = Table::new(vertices.len());
    for ex in extras {
        let (name, col) = ex.finish()?;
        vt = vt.with_column(&name, col)?;
    }
    Ok((vertices, pid_map, vt))
}

fn read_triangles(tr: &[u8], index: &PidMap) -> Result<(Vec<[u32; 3]>, Table)> {
    let text_cow = decode_text_cow(tr);
    let text = text_cow.strip_prefix('\u{feff}').unwrap_or(&text_cow);
    let delim = sniff(text.as_bytes());
    let mut reader = CsvReader::new(text, delim, "_tr.csv");
    let mut fields = Vec::with_capacity(16);
    let header = parse_header(&mut reader, &mut fields)?;
    let tcols = [
        need_col(&header, "_tr.csv", "PID1")?,
        need_col(&header, "_tr.csv", "PID2")?,
        need_col(&header, "_tr.csv", "PID3")?,
    ];
    let tri_id_col = find_col(&header, &TRIANGLE_IDS);
    let est = text.len() / 20;
    let mut triangles = Vec::with_capacity(est);
    let mut extras: Vec<ExtraCol> = header
        .iter()
        .enumerate()
        .filter(|&(c, _)| !tcols.contains(&c) && tri_id_col != Some(c))
        .map(|(c, name)| ExtraCol::new(c, name.clone(), est))
        .collect();

    let mut first_row = true;
    while let Some(line) = reader.next_record(&mut fields)? {
        normalize_row(&mut fields, header.len(), line, "_tr.csv")?;
        if first_row {
            first_row = false;
            if parse_num_field(&fields[tcols[0]].text(), delim).is_none() {
                continue;
            }
        }
        let mut tri = [0u32; 3];
        for (k, &c) in tcols.iter().enumerate() {
            let pid = parse_id_field("_tr.csv", &header, line, &fields[c], c, delim)?;
            tri[k] = index
                .get(pid)
                .ok_or_else(|| fmt_at!(line, "_tr.csv uses PID {pid}, missing from _pt.csv"))?;
        }
        triangles.push(tri);
        for ex in &mut extras {
            ex.push(&fields[ex.col_idx], delim);
        }
    }

    let mut ft = Table::new(triangles.len());
    for ex in extras {
        let (name, col) = ex.finish()?;
        ft = ft.with_column(&name, col)?;
    }
    Ok((triangles, ft))
}

fn push_header_field(out: &mut Vec<u8>, s: &str) {
    if s.contains([',', '"', '\n', '\r', ';']) || s.trim() != s {
        out.push(b'"');
        for &b in s.as_bytes() {
            if b == b'"' {
                out.extend_from_slice(b"\"\"");
            } else {
                out.push(b);
            }
        }
        out.push(b'"');
    } else {
        out.extend_from_slice(s.as_bytes());
    }
}

#[inline]
fn push_cell(out: &mut Vec<u8>, col: &Column, i: usize) {
    let valid = col.is_valid(i);
    match &col.data {
        ColumnData::Float64(v) => push_f64(out, if valid { v[i] } else { NULL }),
        ColumnData::Int64(v) if valid => push_i64(out, v[i]),
        ColumnData::Bool(v) if valid => out.push(b'0' + v[i] as u8),
        ColumnData::Utf8(v) if valid => {
            out.push(b'"');
            let bytes = v[i].as_bytes();
            if find_byte(bytes, b'"').is_none() {
                out.extend_from_slice(bytes);
            } else {
                for &b in bytes {
                    if b == b'"' {
                        out.extend_from_slice(b"\"\"");
                    } else {
                        out.push(b);
                    }
                }
            }
            out.push(b'"');
        }
        ColumnData::Int64(_) | ColumnData::Bool(_) => push_f64(out, NULL),
        ColumnData::Utf8(_) => {}
    }
}

/// Borrowed list of columns storable by Datamine (avoids cloning `Table`).
fn storable_cols<'a>(
    t: &'a Table,
    what: &str,
    opts: &WriteOptions,
) -> Result<Vec<(&'a str, &'a Column)>> {
    let mut out = Vec::with_capacity(t.num_columns());
    for (name, col) in t.names().iter().zip(t.columns()) {
        if let ColumnData::Int64(v) = &col.data
            && !fits_exact_f64(col, v)
        {
            unsupported_column(
                "datamine csv",
                what,
                name,
                &format!(
                    ": datamine numbers are doubles, and values beyond 2^53 do not fit a double exactly{SKIP_HINT}"
                ),
                opts,
            )?;
            continue;
        }
        out.push((name.as_str(), col));
    }
    Ok(out)
}

fn write_csv_header(
    out: &mut Vec<u8>,
    fixed: &[&str],
    cols: &[(&str, &Column)],
    what: &str,
) -> Result<()> {
    for (i, &f) in fixed.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(f.as_bytes());
    }
    for &(name, _) in cols {
        if name.is_empty() || fixed.iter().any(|r| r.eq_ignore_ascii_case(name)) {
            return Err(invalid!(
                "{what} column {name:?} clashes with a datamine field"
            ));
        }
        out.push(b',');
        push_header_field(out, name);
    }
    out.push(b'\n');
    Ok(())
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<(Vec<u8>, Vec<u8>)> {
    write_ref(data.as_ref(), opts)
}

/// Writes the `(pt, tr)` pair. PIDs are 1-based in vertex order.
pub(crate) fn write_ref(data: DataRef<'_>, opts: &WriteOptions) -> Result<(Vec<u8>, Vec<u8>)> {
    if data.polylines.is_some() || data.points.is_some() || data.grid.is_some() {
        return Err(Error::Unsupported(
            "a datamine wireframe pair holds only a mesh".into(),
        ));
    }
    let mesh = data
        .mesh
        .ok_or_else(|| Error::Unsupported("a datamine wireframe pair needs a mesh".into()))?;
    let vcols = storable_cols(mesh.vertex_attributes(), "vertex", opts)?;
    let fcols = storable_cols(mesh.face_attributes(), "face", opts)?;

    let verts = mesh.vertices();
    let tris = mesh.triangles();

    let mut pt = Vec::with_capacity(verts.len() * (48 + vcols.len() * 12) + 64);
    write_csv_header(&mut pt, &["XP", "YP", "ZP", "PID"], &vcols, "vertex")?;
    par_format_into(
        &mut pt,
        verts.len(),
        2048,
        48 + vcols.len() * 12,
        |buf, range| {
            for i in range {
                let v = verts[i];
                push_f64(buf, v[0]);
                buf.push(b',');
                push_f64(buf, v[1]);
                buf.push(b',');
                push_f64(buf, v[2]);
                buf.push(b',');
                push_usize(buf, i + 1);
                for &(_, col) in &vcols {
                    buf.push(b',');
                    push_cell(buf, col, i);
                }
                buf.push(b'\n');
            }
        },
    );

    let mut tr = Vec::with_capacity(tris.len() * (28 + fcols.len() * 12) + 64);
    write_csv_header(
        &mut tr,
        &["TRIANGLE", "PID1", "PID2", "PID3"],
        &fcols,
        "face",
    )?;
    par_format_into(
        &mut tr,
        tris.len(),
        4096,
        28 + fcols.len() * 12,
        |buf, range| {
            for i in range {
                let t = tris[i];
                push_usize(buf, i + 1);
                buf.push(b',');
                push_u32(buf, t[0] + 1);
                buf.push(b',');
                push_u32(buf, t[1] + 1);
                buf.push(b',');
                push_u32(buf, t[2] + 1);
                for &(_, col) in &fcols {
                    buf.push(b',');
                    push_cell(buf, col, i);
                }
                buf.push(b'\n');
            }
        },
    );

    Ok((pt, tr))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PT: &str = "XP,YP,ZP,PID\n0,0,0,1\n1,0,0,2\n0,1,0,3\n";

    #[test]
    fn triangle_id_alias_is_chosen_by_priority_not_column_order() {
        let h: Vec<String> = ["TRISOL", "TRI", "TRIANGLE", "PID1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(find_col(&h, &TRIANGLE_IDS), Some(2));
        let h2: Vec<String> = ["TRISOL", "PID1"].iter().map(|s| s.to_string()).collect();
        assert_eq!(find_col(&h2, &TRIANGLE_IDS), Some(0));
    }

    #[test]
    fn a_trisol_column_beside_triangle_round_trips() {
        let tr = "TRISOL,TRIANGLE,PID1,PID2,PID3\n7,1,1,2,3\n";
        let data = read(PT.as_bytes(), tr.as_bytes()).unwrap();
        let (pt2, tr2) = write(&data, &WriteOptions::default()).unwrap();
        let again = read(&pt2, &tr2).unwrap().mesh.unwrap();
        let col = again.face_attributes().column("TRISOL").unwrap();
        assert_eq!(col.data, ColumnData::Float64(vec![7.0]));
    }

    const TR: &str = "TRIANGLE,PID1,PID2,PID3\n1,1,2,3\n";

    #[test]
    fn a_trailing_delimiter_adds_no_columns() {
        let pt = PT.replace('\n', ",\n");
        let tr = TR.replace('\n', ",\n");
        let m = read(pt.as_bytes(), tr.as_bytes()).unwrap().mesh.unwrap();
        assert_eq!(m.vertex_attributes().num_columns(), 0);
        assert_eq!(m.face_attributes().num_columns(), 0);
        let filled = "TRIANGLE,PID1,PID2,PID3,\n1,1,2,3,X\n";
        assert!(read(PT.as_bytes(), filled.as_bytes()).is_err());
    }

    #[test]
    fn quoted_text_that_looks_numeric_stays_text() {
        let m = Mesh::new(
            vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap()
        .with_face_column("CODE", Column::utf8(vec!["007".into()]))
        .unwrap();
        let data = Data {
            mesh: Some(m),
            ..Data::default()
        };
        let (pt, tr) = write(&data, &WriteOptions::default()).unwrap();
        let back = read(&pt, &tr).unwrap().mesh.unwrap();
        let col = back.face_attributes().column("CODE").unwrap();
        assert_eq!(col.data, ColumnData::Utf8(vec!["007".into()]));
        let plain = "TRIANGLE,PID1,PID2,PID3,CODE\n1,1,2,3,007\n";
        let m = read(PT.as_bytes(), plain.as_bytes()).unwrap().mesh.unwrap();
        let col = m.face_attributes().column("CODE").unwrap();
        assert_eq!(col.data, ColumnData::Float64(vec![7.0]));
    }

    #[test]
    fn int64_beyond_2_pow_53_is_refused_or_skipped() {
        let tri = |v: i64| {
            let m = Mesh::new(
                vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                vec![[0, 1, 2]],
            )
            .unwrap()
            .with_face_column("ID", Column::i64(vec![v]))
            .unwrap();
            Data {
                mesh: Some(m),
                ..Data::default()
            }
        };
        assert!(write(&tri(1 << 53), &WriteOptions::default()).is_ok());
        let e = write(&tri((1 << 53) + 1), &WriteOptions::default()).unwrap_err();
        assert!(matches!(e, Error::Unsupported(_)), "{e}");
        let skip = WriteOptions {
            skip_unsupported_columns: true,
            ..WriteOptions::default()
        };
        let (pt, tr) = write(&tri((1 << 53) + 1), &skip).unwrap();
        let back = read(&pt, &tr).unwrap().mesh.unwrap();
        assert_eq!(back.face_attributes().num_columns(), 0);
    }

    #[test]
    fn a_non_finite_coordinate_names_its_line() {
        let pt = PT.replace("1,0,0,2", "1,nan,0,2");
        let e = read_pair(
            pt.as_bytes(),
            TR.as_bytes(),
            Some((Path::new("a_pt.csv"), Path::new("a_tr.csv"))),
        )
        .unwrap_err();
        assert_eq!(e.to_string(), "a_pt.csv:3: _pt.csv YP NaN is not finite");
    }

    #[test]
    fn each_error_names_the_file_of_the_pair_that_holds_it() {
        let (pt, tr) = (Path::new("a_pt.csv"), Path::new("a_tr.csv"));
        let bad_pt = "XP,YP,ZP,PID\n0,0,0,1\n1,0,0\n";
        let good_tr = "TRIANGLE,PID1,PID2,PID3\n1,1,2,3\n";
        let e = read_pair(bad_pt.as_bytes(), good_tr.as_bytes(), Some((pt, tr))).unwrap_err();
        assert!(e.to_string().starts_with("a_pt.csv:3: "), "{e}");
        let bad_tr = "TRIANGLE,PID1,PID2,PID3\n1,1,2,9\n";
        let e = read_pair(PT.as_bytes(), bad_tr.as_bytes(), Some((pt, tr))).unwrap_err();
        assert!(e.to_string().starts_with("a_tr.csv:2: "), "{e}");
    }
}
