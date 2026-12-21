use std::io::Write;

use wireframes_core::{Error, Result, Table};

use crate::common::{
    PolygonFan, Scanner, check_allowed_columns, fmt_at, lossy, mesh_only, parse_coord, parse_i64,
    polygon_corners, polygon_groups, push_xyz, tokens, unsup,
};
use crate::{Data, WriteOptions};

fn keyword(tok: &[u8], line: u64) -> Result<(bool, bool)> {
    let Some(mut p) = tok.strip_suffix(b"OFF") else {
        return Err(fmt_at!(
            line,
            "expected an OFF keyword, found {:?}",
            lossy(tok)
        ));
    };
    let (mut homogeneous, mut ndim) = (false, false);
    for prefix in [&b"ST"[..], b"C", b"N", b"4", b"n"] {
        if let Some(rest) = p.strip_prefix(prefix) {
            p = rest;
            homogeneous |= prefix == b"4";
            ndim |= prefix == b"n";
        }
    }
    if !p.is_empty() {
        return Err(fmt_at!(line, "unknown OFF keyword {:?}", lossy(tok)));
    }
    Ok((homogeneous, ndim))
}

fn count(tok: &[u8], line: u64, what: &str) -> Result<usize> {
    let n = parse_i64(tok, line)?;
    usize::try_from(n).map_err(|_| fmt_at!(line, "{what} count {n} is negative"))
}

pub fn read(r: &[u8]) -> Result<Data> {
    let mut lines = Scanner::at(r, 0, 0);
    let (no, first) = lines
        .next_content_line()
        .ok_or_else(|| Error::format("empty off file"))?;
    let mut toks = tokens(first);
    let (homogeneous, ndim) = keyword(toks.next().unwrap_or_default(), no)?;
    let mut header: Vec<(u64, &[u8])> = toks.map(|t| (no, t)).collect();
    if header
        .first()
        .is_some_and(|t| t.1.eq_ignore_ascii_case(b"BINARY"))
    {
        return Err(Error::Unsupported("binary off is not supported".into()));
    }
    while header.len() < if ndim { 4 } else { 3 } {
        let (no, line) = lines.next_content_line().ok_or_else(|| {
            Error::format_at(lines.line, "off header ends before the element counts")
        })?;
        if line.eq_ignore_ascii_case(b"BINARY") {
            return Err(Error::Unsupported("binary off is not supported".into()));
        }
        header.extend(tokens(line).map(|t| (no, t)));
    }
    let mut h = header.into_iter();
    let mut next = || h.next().expect("length checked");
    if ndim {
        let (no, t) = next();
        let dim = parse_i64(t, no)?;
        if dim != 3 {
            return Err(unsup!("nOFF with dimension {dim}; only 3 is supported"));
        }
    }
    let (no, t) = next();
    let nv = count(t, no, "vertex")?;
    let (no, t) = next();
    let nf = count(t, no, "face")?;

    let width = if homogeneous { 4 } else { 3 };
    let mut verts = Vec::with_capacity(nv.min(r.len() / 6));
    for _ in 0..nv {
        let (no, line) = lines.next_content_line().ok_or_else(|| {
            fmt_at!(
                lines.line,
                "file ends after {} of {nv} vertices",
                verts.len()
            )
        })?;
        let (mut p, mut it) = ([0.0; 4], tokens(line));
        for c in p.iter_mut().take(width) {
            let t = it
                .next()
                .ok_or_else(|| fmt_at!(no, "vertex needs {width} values"))?;
            *c = parse_coord(t, no)?;
        }
        if homogeneous {
            if p[3] == 0.0 {
                return Err(Error::format_at(no, "homogeneous coordinate w is zero"));
            }
            let q = [p[0] / p[3], p[1] / p[3], p[2] / p[3]];
            if q.iter().any(|x| !x.is_finite()) {
                return Err(Error::format_at(no, "vertex divided by w is not finite"));
            }
            verts.push(q);
        } else {
            verts.push([p[0], p[1], p[2]]);
        }
    }

    let (mut polys, mut corners) = (PolygonFan::default(), Vec::new());
    for f in 0..nf {
        let (no, line) = lines
            .next_content_line()
            .ok_or_else(|| fmt_at!(lines.line, "file ends after {f} of {nf} faces"))?;
        let mut it = tokens(line);
        let n = count(it.next().unwrap_or_default(), no, "corner")?;
        corners.clear();
        for _ in 0..n {
            let t = it
                .next()
                .ok_or_else(|| fmt_at!(no, "face lists fewer than {n} corners"))?;
            let i = parse_i64(t, no)?;
            if i < 0 || i as u64 >= nv as u64 {
                return Err(fmt_at!(
                    no,
                    "face index {i} is out of range for {nv} vertices"
                ));
            }
            corners.push(i as u32);
        }
        polys.push(&corners, 0);
    }

    let mut data = Data::default();
    polys.warn_skipped(&mut data.warnings);
    let n_tris = polys.tris.len();
    data.mesh = Some(polys.into_mesh(verts, Table::new(nv), Table::new(n_tris))?);
    Ok(data)
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    let m = mesh_only(data, "off")?;
    check_allowed_columns("off", "vertex", m.vertex_attributes(), &[], opts)?;
    check_allowed_columns("off", "face", m.face_attributes(), &["polygon"], opts)?;
    let groups = polygon_groups(&m)?;
    let mut out = Vec::with_capacity(m.n_vertices() * 40 + m.n_faces() * 20 + 32);
    writeln!(out, "OFF\n{} {} 0", m.n_vertices(), groups.len())?;
    for p in m.vertices() {
        push_xyz(&mut out, p)?;
        out.push(b'\n');
    }
    let mut corners = Vec::new();
    for g in &groups {
        polygon_corners(m.triangles(), g, &mut corners);
        write!(out, "{}", corners.len())?;
        for &i in &corners {
            write!(out, " {i}")?;
        }
        out.push(b'\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_truncated_file_names_the_line_it_ends_on() {
        let cut_in_vertices = "OFF\n4 4 0\n0 0 0\n1 0 0\n";
        let e = read(cut_in_vertices.as_bytes()).unwrap_err().to_string();
        assert_eq!(e, "line 4: file ends after 2 of 4 vertices");
        let cut_in_faces = "OFF\n3 2 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n\n";
        let e = read(cut_in_faces.as_bytes()).unwrap_err().to_string();
        assert_eq!(e, "line 7: file ends after 1 of 2 faces");
        let e = read(b"OFF\n# counts follow\n").unwrap_err().to_string();
        assert_eq!(e, "line 2: off header ends before the element counts");
    }
}
