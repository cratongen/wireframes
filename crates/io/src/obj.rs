use wireframes_core::{Column, Error, Mesh, PointSet, Polylines, Result};

use crate::common::{
    FxHashMap, PolygonFan, Scanner, check_allowed_columns, compact_mesh_vertices, decode_name,
    encode_name, find_byte, fmt_at, fmt_err, has_polygon_column, par_format_into, parse_coord,
    parse_i64, polygon_corners, polygon_groups, push_u64, push_usize, push_xyz, strip_comment,
    strip_ring, tokens, utf8_values,
};
use crate::{Data, DataRef, WriteOptions};

/// Calls `f(line_number, line)` for each non-empty, comment-stripped line. A line
/// ending in `\` outside a `#` comment joins the next one; the number is that
/// of the first physical line.
fn for_each_line(data: &[u8], mut f: impl FnMut(u64, &[u8]) -> Result<()>) -> Result<()> {
    let (mut joined, mut joined_line, mut s) = (Vec::new(), 0u64, Scanner::at(data, 0, 0));
    while let Some(line) = s.raw_line() {
        let stripped = strip_comment(line);
        let trimmed = stripped.trim_ascii();
        if let [head @ .., b'\\'] = trimmed {
            if joined.is_empty() {
                joined_line = s.line();
            }
            joined.extend_from_slice(head);
            joined.push(b' ');
        } else if !joined.is_empty() {
            joined.extend_from_slice(stripped);
            f(joined_line, &joined)?;
            joined.clear();
        } else if !trimmed.is_empty() {
            f(s.line(), trimmed)?;
        }
    }
    if !joined.is_empty() {
        f(joined_line, &joined)?;
    }
    Ok(())
}

#[inline]
fn index(tok: &[u8], n: usize, line: u64) -> Result<u32> {
    let head = match find_byte(tok, b'/') {
        Some(i) => &tok[..i],
        None => tok,
    };
    let i = parse_i64(head, line)?;
    let r = match i.cmp(&0) {
        std::cmp::Ordering::Greater => i - 1,
        std::cmp::Ordering::Less => n as i64 + i,
        std::cmp::Ordering::Equal => {
            return Err(Error::format_at(
                line,
                "index 0 is not valid; obj indices start at 1",
            ));
        }
    };
    u32::try_from(r).map_err(|_| {
        fmt_at!(
            line,
            "index {i} is out of range with {n} vertices defined so far"
        )
    })
}

const NULL_ID: u32 = u32::MAX;

#[derive(Default)]
struct Names {
    ids: FxHashMap<Vec<u8>, u32>,
    names: Vec<String>,
    buf: Vec<u8>,
}

impl Names {
    fn intern(&mut self, toks: &[u8]) -> u32 {
        self.buf.clear();
        for t in tokens(toks) {
            if !self.buf.is_empty() {
                self.buf.push(b' ');
            }
            self.buf.extend_from_slice(t);
        }
        if let Some(&id) = self.ids.get(&self.buf) {
            return id;
        }
        let name = if self.buf.is_empty() {
            Some("default".into())
        } else {
            decode_name(&self.buf)
        };
        let id = match name {
            None => NULL_ID,
            Some(n) => {
                self.names.push(n);
                self.names.len() as u32 - 1
            }
        };
        self.ids.insert(self.buf.clone(), id);
        id
    }

    fn column(&self, ids: &[u32]) -> Result<Column> {
        let c = Column::utf8(
            ids.iter()
                .map(|&i| self.names.get(i as usize).cloned().unwrap_or_default())
                .collect(),
        );
        if ids.contains(&NULL_ID) {
            c.with_valid(ids.iter().map(|&i| i != NULL_ID).collect())
        } else {
            Ok(c)
        }
    }
}

pub fn read(r: &[u8]) -> Result<Data> {
    let est = r.len() / 64;
    let mut verts = Vec::with_capacity(est / 2);
    let mut polys = PolygonFan::with_capacity(est);
    let mut corners = Vec::with_capacity(4);
    let mut names = Names::default();
    let default = names.intern(b"");
    let (mut obj, mut grp, mut saw_o, mut saw_g) = (default, default, false, false);
    let (mut face_obj, mut face_grp) = (Vec::new(), Vec::new());
    let (mut line_idx, mut line_off, mut point_idx) = (Vec::new(), vec![0usize], Vec::new());
    let (mut short_lines, mut unknown) = (0usize, 0usize);

    for_each_line(r, |no, line| {
        let mut it = tokens(line);
        let Some(kw) = it.next() else { return Ok(()) };
        match kw {
            b"v" => {
                let mut p = [0.0; 3];
                for c in &mut p {
                    let t = it
                        .next()
                        .ok_or_else(|| Error::format_at(no, "vertex needs 3 coordinates"))?;
                    *c = parse_coord(t, no)?;
                }
                verts.push(p);
            }
            b"f" | b"l" | b"p" => {
                corners.clear();
                for t in it {
                    corners.push(index(t, verts.len(), no)?);
                }
                match kw {
                    b"f" => {
                        let n = polys.push(&corners, 0);
                        if saw_o {
                            face_obj.extend(std::iter::repeat_n(obj, n));
                        }
                        if saw_g {
                            face_grp.extend(std::iter::repeat_n(grp, n));
                        }
                    }
                    b"l" if corners.is_empty() => short_lines += 1,
                    b"l" => {
                        line_idx.extend_from_slice(&corners);
                        line_off.push(line_idx.len());
                    }
                    _ => point_idx.extend_from_slice(&corners),
                }
            }
            b"o" | b"g" => {
                let rest = &line[line.iter().position(u8::is_ascii_alphabetic).unwrap_or(0) + 1..];
                let id = names.intern(rest);
                if kw == b"o" {
                    if !saw_o {
                        saw_o = true;
                        face_obj.resize(polys.tris.len(), default);
                    }
                    obj = id;
                } else {
                    if !saw_g {
                        saw_g = true;
                        face_grp.resize(polys.tris.len(), default);
                    }
                    grp = id;
                }
            }
            b"vt" | b"vn" | b"vp" | b"s" | b"mtllib" | b"usemtl" => {}
            _ => unknown += 1,
        }
        Ok(())
    })?;

    let n = verts.len();
    let check = |i: &u32| {
        if *i as usize >= n {
            Err(fmt_err!(
                "index {} is out of range; the file has {n} vertices",
                *i as u64 + 1
            ))
        } else {
            Ok(())
        }
    };
    polys
        .tris
        .iter()
        .flatten()
        .chain(&line_idx)
        .chain(&point_idx)
        .try_for_each(check)?;

    let mut warnings = Vec::new();
    polys.warn_skipped(&mut warnings);
    if short_lines > 0 {
        warnings.push(format!("skipped {short_lines} lines with no vertices"));
    }
    if unknown > 0 {
        warnings.push(format!("ignored {unknown} unknown statements"));
    }

    let mut data = Data {
        warnings,
        ..Data::default()
    };
    let (mut tris, polygon_col) = polys.finish();
    if line_idx.is_empty() && point_idx.is_empty() {
        if !tris.is_empty() || !verts.is_empty() {
            let mut mesh = Mesh::new(verts, tris)?;
            if saw_o {
                mesh = mesh.with_face_column("object", names.column(&face_obj)?)?;
            }
            if saw_g {
                mesh = mesh.with_face_column("group", names.column(&face_grp)?)?;
            }
            if let Some(c) = polygon_col {
                mesh = mesh.with_face_column("polygon", c)?;
            }
            data.mesh = Some(mesh);
        }
        return Ok(data);
    }

    let (keep, remap) = compact_mesh_vertices(
        n,
        line_idx.iter().chain(&point_idx).map(|&i| i as usize),
        tris.iter().flatten().map(|&i| i as usize),
    );
    tris.iter_mut()
        .flatten()
        .for_each(|i| *i = remap[*i as usize]);
    let mesh_verts: Vec<[f64; 3]> = keep.iter().map(|&i| verts[i as usize]).collect();
    if !tris.is_empty() || !mesh_verts.is_empty() {
        let mut mesh = Mesh::new(mesh_verts, tris)?;
        if saw_o {
            mesh = mesh.with_face_column("object", names.column(&face_obj)?)?;
        }
        if saw_g {
            mesh = mesh.with_face_column("group", names.column(&face_grp)?)?;
        }
        if let Some(c) = polygon_col {
            mesh = mesh.with_face_column("polygon", c)?;
        }
        data.mesh = Some(mesh);
    }

    if line_off.len() > 1 {
        let (mut parts, mut closed) = (
            Vec::with_capacity(line_off.len() - 1),
            Vec::with_capacity(line_off.len() - 1),
        );
        for w in line_off.windows(2) {
            let (ids, ring) = strip_ring(&line_idx[w[0]..w[1]]);
            parts.push(ids.iter().map(|&i| verts[i as usize]).collect());
            closed.push(ring);
        }
        data.polylines = Some(Polylines::from_parts(parts, closed, None)?);
    }
    if !point_idx.is_empty() {
        data.points = Some(PointSet::new(
            point_idx.iter().map(|&i| verts[i as usize]).collect(),
        )?);
    }
    Ok(data)
}

#[inline]
fn push_vertex(out: &mut Vec<u8>, p: &[f64; 3]) {
    out.extend_from_slice(b"v ");
    push_xyz(out, p);
    out.push(b'\n');
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    write_ref(data.as_ref(), opts)
}

pub(crate) fn write_ref(data: DataRef<'_>, opts: &WriteOptions) -> Result<Vec<u8>> {
    if data.grid.is_some() {
        return Err(Error::Unsupported(
            "obj cannot store an unstructured grid".into(),
        ));
    }
    let (mut out, mut base) = (Vec::new(), 0usize);
    if let Some(m) = data.mesh {
        check_allowed_columns("obj", "vertex", m.vertex_attributes(), &[], opts)?;
        let fa = m.face_attributes();
        let (objects, groups) = (
            utf8_values(fa, "object", "obj")?,
            utf8_values(fa, "group", "obj")?,
        );
        check_allowed_columns("obj", "face", fa, &["object", "group", "polygon"], opts)?;
        let has_poly = has_polygon_column(m)?;
        let verts = m.vertices();
        let tris = m.triangles();
        out.reserve(verts.len() * 44 + tris.len() * 24);
        par_format_into(&mut out, verts.len(), 2048, 44, |buf, range| {
            for p in &verts[range] {
                push_vertex(buf, p);
            }
        });
        if objects.is_none() && groups.is_none() && !has_poly {
            par_format_into(&mut out, tris.len(), 4096, 24, |buf, range| {
                for &[a, b, c] in &tris[range] {
                    buf.extend_from_slice(b"f ");
                    push_u64(buf, a as u64 + 1);
                    buf.push(b' ');
                    push_u64(buf, b as u64 + 1);
                    buf.push(b' ');
                    push_u64(buf, c as u64 + 1);
                    buf.push(b'\n');
                }
            });
        } else {
            let mut corners = Vec::with_capacity(4);
            let (mut last_o, mut last_g) = (None, None);
            for g in polygon_groups(m)? {
                for (vals, last, kw) in [
                    (&objects, &mut last_o, b"o "),
                    (&groups, &mut last_g, b"g "),
                ] {
                    if let Some((v, c)) = vals {
                        let name = c.is_valid(g.start).then(|| v[g.start].as_str());
                        if *last != Some(name) {
                            out.extend_from_slice(kw);
                            encode_name(name, true, &mut out);
                            out.push(b'\n');
                            *last = Some(name);
                        }
                    }
                }
                polygon_corners(tris, &g, &mut corners);
                out.push(b'f');
                for &i in &corners {
                    out.push(b' ');
                    push_u64(&mut out, i as u64 + 1);
                }
                out.push(b'\n');
            }
        }
        base = verts.len();
    }
    if let Some(pl) = data.polylines {
        check_allowed_columns("obj", "polyline vertex", pl.vertex_attributes(), &[], opts)?;
        check_allowed_columns("obj", "polyline feature", pl.attributes(), &[], opts)?;
        if !opts.skip_unsupported_columns && (0..pl.len()).any(|f| pl.feature_parts(f).len() != 1) {
            return Err(Error::Unsupported(
                "obj stores one part per polyline feature; set skip_unsupported_columns to write parts as features".into(),
            ));
        }
        for p in pl.vertices() {
            push_vertex(&mut out, p);
        }
        for p in 0..pl.n_parts() {
            let r = pl.part_range(p);
            out.push(b'l');
            for i in r.clone() {
                out.push(b' ');
                push_usize(&mut out, base + i + 1);
            }
            if pl.closed()[p] {
                out.push(b' ');
                push_usize(&mut out, base + r.start + 1);
            }
            out.push(b'\n');
        }
        base += pl.n_vertices();
    }
    if let Some(ps) = data.points {
        check_allowed_columns("obj", "point", ps.attributes(), &[], opts)?;
        for p in ps.coords() {
            push_vertex(&mut out, p);
        }
        for i in 0..ps.len() {
            out.extend_from_slice(b"p ");
            push_usize(&mut out, base + i + 1);
            out.push(b'\n');
        }
    }
    Ok(out)
}
