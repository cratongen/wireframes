use std::io::Write;

use wireframes_core::{Column, Error, Mesh, Result, Table};

use crate::common::{
    FromBytes, Scanner, Welder, as_str, check_allowed_columns, cross, decode_name, encode_name,
    fmt_at, fmt_err, int64_values, invalid, lossy, mesh_only, parse_coord, push_xyz, unit_or_zero,
    utf8_values,
};
use crate::{Data, WriteOptions};

fn binary_count(r: &[u8]) -> Option<u64> {
    (r.len() >= 84).then(|| u32::from_endian(&r[80..84], false) as u64)
}

fn starts_with_solid(r: &[u8]) -> bool {
    let t = r[..r.len().min(512)].trim_ascii();
    t.len() >= 5 && t[..5].eq_ignore_ascii_case(b"solid")
}

pub fn read(r: &[u8]) -> Result<Data> {
    let len = r.len() as u64;
    let padded = |n: u64| {
        read_binary(
            r,
            n as usize,
            vec![format!(
                "binary stl declares {n} triangles; ignored {} trailing bytes",
                len - 84 - 50 * n
            )],
        )
    };
    match binary_count(r) {
        Some(n) if 84 + 50 * n == len => read_binary(r, n as usize, Vec::new()),
        count if starts_with_solid(r) => match (read_ascii(r), count) {
            (Ok(d), _) => Ok(d),
            (Err(_), Some(n)) if 84 + 50 * n < len => padded(n),
            (Err(e), _) => Err(e),
        },
        Some(n) if 84 + 50 * n < len => padded(n),
        Some(n) => Err(fmt_err!(
            "binary stl declares {n} triangles ({} bytes) but the file has {len} bytes",
            84 + 50 * n
        )),
        None => Err(Error::format(
            "not an stl file: shorter than a binary header and does not start with \"solid\"",
        )),
    }
}

fn read_binary(r: &[u8], n: usize, warnings: Vec<String>) -> Result<Data> {
    let (mut w, mut tris, mut attr) = (
        Welder::default(),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for (f, rec) in r[84..84 + 50 * n].chunks_exact(50).enumerate() {
        let mut s = Scanner::at(rec, 12, 1);
        let mut tri = [0u32; 3];
        for slot in &mut tri {
            let mut p = [0.0; 3];
            for x in &mut p {
                *x = s.read_le::<f32>().expect("50-byte record") as f64;
                if !x.is_finite() {
                    return Err(fmt_err!("triangle {f} has a non-finite coordinate"));
                }
            }
            *slot = w.insert(p);
        }
        tris.push(tri);
        attr.push(s.read_le::<u16>().expect("50-byte record") as i64);
    }
    let mut mesh = Mesh::new(w.verts, tris)?;
    if attr.iter().any(|&a| a != 0) {
        mesh = mesh.with_face_column("stl_attribute", Column::i64(attr))?;
    }
    Ok(Data {
        mesh: Some(mesh),
        warnings,
        ..Data::default()
    })
}

struct Cursor<'a>(Scanner<'a>);

impl<'a> Cursor<'a> {
    fn expect(&mut self, kw: &str) -> Result<()> {
        match self.0.next_token() {
            Some(t) if t.eq_ignore_ascii_case(kw.as_bytes()) => Ok(()),
            t => Err(fmt_at!(
                self.0.line,
                "expected {kw:?}, found {:?}",
                lossy(t.unwrap_or(b"end of file"))
            )),
        }
    }

    fn number(&mut self) -> Result<f64> {
        let line = self.0.line;
        let t = self
            .0
            .next_token()
            .ok_or_else(|| Error::format_at(line, "file ends inside a facet"))?;
        parse_coord(t, self.0.line)
    }
}

fn read_ascii(r: &[u8]) -> Result<Data> {
    let mut c = Cursor(Scanner::new(r));
    let (mut w, mut tris, mut names, mut solid_of_face, mut corners) = (
        Welder::default(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let (mut current, mut short, mut open) = (None, 0usize, None);
    while let Some(t) = c.0.next_token() {
        if t.eq_ignore_ascii_case(b"solid") {
            if let Some(at) = open {
                return Err(fmt_at!(
                    c.0.line,
                    "solid opened on line {at} has no endsolid before this solid"
                ));
            }
            open = Some(c.0.line);
            current = Some(names.len() as u32);
            names.push(c.0.rest_of_line(false));
        } else if t.eq_ignore_ascii_case(b"endsolid") {
            c.0.rest_of_line(false);
            (current, open) = (None, None);
        } else if t.eq_ignore_ascii_case(b"facet") {
            c.expect("normal")?;
            for _ in 0..3 {
                c.number().or_else(|e| match e {
                    Error::Format { .. } => Ok(0.0),
                    e => Err(e),
                })?;
            }
            c.expect("outer")?;
            c.expect("loop")?;
            corners.clear();
            loop {
                let line = c.0.line;
                match c.0.next_token() {
                    Some(t) if t.eq_ignore_ascii_case(b"vertex") => {
                        corners.push([c.number()?, c.number()?, c.number()?]);
                    }
                    Some(t) if t.eq_ignore_ascii_case(b"endloop") => break,
                    t => {
                        return Err(fmt_at!(
                            line,
                            "expected \"vertex\" or \"endloop\", found {:?}",
                            as_str(t.unwrap_or(b"end of file"))
                        ));
                    }
                }
            }
            c.expect("endfacet")?;
            if corners.len() < 3 {
                short += 1;
                continue;
            }
            let before = tris.len();
            let (a, mut prev) = (w.insert(corners[0]), w.insert(corners[1]));
            for &p in &corners[2..] {
                let next = w.insert(p);
                tris.push([a, prev, next]);
                prev = next;
            }
            let id = *current.get_or_insert_with(|| {
                names.push(b"");
                names.len() as u32 - 1
            });
            solid_of_face.extend(std::iter::repeat_n(id, tris.len() - before));
        } else {
            return Err(fmt_at!(
                c.0.line,
                "expected \"solid\", \"facet\" or \"endsolid\", found {:?}",
                lossy(t)
            ));
        }
    }
    if let Some(at) = open {
        return Err(fmt_at!(
            c.0.line,
            "solid opened on line {at} ends without endsolid; the file is truncated"
        ));
    }
    let mut data = Data::default();
    if short > 0 {
        data.warnings
            .push(format!("skipped {short} facets with fewer than 3 vertices"));
    }
    let mut mesh = Mesh::new(w.verts, tris)?;
    let first = solid_of_face.first().map(|&i| names[i as usize]);
    let one_default = matches!(first, Some(b"" | DEFAULT_SOLID))
        && solid_of_face
            .iter()
            .all(|&i| Some(names[i as usize]) == first);
    if !solid_of_face.is_empty() && !one_default {
        let decoded: Vec<Option<String>> = names.iter().map(|n| decode_name(n)).collect();
        let valid: Vec<bool> = solid_of_face
            .iter()
            .map(|&i| decoded[i as usize].is_some())
            .collect();
        let col = solid_of_face
            .iter()
            .map(|&i| decoded[i as usize].clone().unwrap_or_default())
            .collect();
        mesh = mesh.with_face_column("solid", Column::utf8(col).with_valid(valid)?)?;
    }
    data.mesh = Some(mesh);
    Ok(data)
}

fn normal(c: [[f64; 3]; 3]) -> [f64; 3] {
    unit_or_zero(cross(
        std::array::from_fn(|k| c[1][k] - c[0][k]),
        std::array::from_fn(|k| c[2][k] - c[0][k]),
    ))
}

/// The name a mesh without a `solid` column is written under; a column value
/// equal to it is written escaped so the reader keeps the column.
const DEFAULT_SOLID: &[u8] = b"wireframes";

fn solid_name(name: Option<&str>) -> String {
    let mut out = Vec::new();
    match name {
        Some(n) if n.as_bytes() == DEFAULT_SOLID => out.extend_from_slice(b"%77ireframes"),
        _ => encode_name(name, false, &mut out),
    }
    lossy(&out).into_owned()
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    let m = mesh_only(data, "stl")?;
    check_allowed_columns("stl", "vertex", m.vertex_attributes(), &[], opts)?;
    let fa = m.face_attributes();
    let keep = if opts.ascii { "solid" } else { "stl_attribute" };
    check_allowed_columns("stl", "face", fa, &[keep], opts)?;
    if opts.ascii {
        write_ascii(&m, utf8_values(fa, "solid", "stl")?)
    } else {
        write_binary(&m, fa)
    }
}

fn write_ascii(m: &Mesh, solids: Option<(&[String], &Column)>) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(m.n_faces() * 260 + 32);
    let mut current: Option<String> = None;
    for f in 0..m.n_faces() {
        let name = match solids {
            Some((v, c)) => solid_name(c.is_valid(f).then(|| v[f].as_str())),
            None => "wireframes".into(),
        };
        if current.as_ref() != Some(&name) {
            if let Some(prev) = &current {
                writeln!(out, "endsolid {prev}")?;
            }
            writeln!(out, "solid {name}")?;
            current = Some(name);
        }
        let c = m.corners(f as u32);
        out.extend_from_slice(b"  facet normal ");
        push_xyz(&mut out, &normal(c))?;
        out.extend_from_slice(b"\n    outer loop\n");
        for p in c {
            out.extend_from_slice(b"      vertex ");
            push_xyz(&mut out, &p)?;
            out.push(b'\n');
        }
        out.extend_from_slice(b"    endloop\n  endfacet\n");
    }
    match current {
        Some(prev) => writeln!(out, "endsolid {prev}")?,
        None => out.extend_from_slice(b"solid wireframes\nendsolid wireframes\n"),
    }
    Ok(out)
}

/// How many vertices binary STL moves by storing them as f32, and the largest
/// coordinate change.
pub fn f32_rounding(m: &Mesh) -> (usize, f64) {
    let (mut moved, mut worst) = (0, 0.0f64);
    for p in m.vertices() {
        let d = p
            .iter()
            .map(|&x| (x - x as f32 as f64).abs())
            .fold(0.0, f64::max);
        if d != 0.0 {
            moved += 1;
            worst = worst.max(d);
        }
    }
    (moved, worst)
}

fn to_f32(x: f64) -> Result<f32> {
    let y = x as f32;
    y.is_finite()
        .then_some(y)
        .ok_or_else(|| invalid!("coordinate {x} does not fit in the f32 range of binary stl"))
}

fn write_binary(m: &Mesh, fa: &Table) -> Result<Vec<u8>> {
    let attr = int64_values(fa, "stl_attribute")?;
    let n = u32::try_from(m.n_faces()).map_err(|_| {
        invalid!(
            "binary stl holds at most {} triangles, mesh has {}",
            u32::MAX,
            m.n_faces()
        )
    })?;
    let mut out = Vec::with_capacity(84 + 50 * m.n_faces());
    let mut header = [0u8; 80];
    header[..10].copy_from_slice(b"wireframes");
    out.extend_from_slice(&header);
    n.push_le(&mut out);
    for f in 0..m.n_faces() {
        let c = m.corners(f as u32);
        normal(c)
            .into_iter()
            .for_each(|x| (x as f32).push_le(&mut out));
        for p in c {
            for x in p {
                to_f32(x)?.push_le(&mut out);
            }
        }
        let a = match attr {
            Some((v, c)) if c.is_valid(f) => u16::try_from(v[f])
                .map_err(|_| invalid!("stl_attribute {} on face {f} does not fit in u16", v[f]))?,
            _ => 0,
        };
        a.push_le(&mut out);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_rounding_counts_the_vertices_binary_stl_moves() {
        let m = Mesh::new(
            vec![
                [0.5, 1.0, 2.0],
                [700_000.1, 7_500_000.0, 0.0],
                [0.0, 7_500_000.3, 0.0],
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        let (moved, worst) = f32_rounding(&m);
        assert_eq!(moved, 2);
        let expect = (7_500_000.3f64 - 7_500_000.3f32 as f64).abs();
        assert_eq!(
            worst,
            expect.max((700_000.1f64 - 700_000.1f32 as f64).abs())
        );
        let exact = Mesh::new(
            vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.25, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap();
        assert_eq!(f32_rounding(&exact), (0, 0.0));
    }

    const FACET: &str = "facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n";

    #[test]
    fn an_ascii_solid_without_endsolid_is_truncated() {
        let whole = format!("solid a\n{FACET}{FACET}endsolid a\n");
        assert!(read(whole.as_bytes()).is_ok());
        let cut = format!("solid a\n{FACET}");
        let e = read(cut.as_bytes()).unwrap_err().to_string();
        assert!(e.contains("line 1 ends without endsolid"), "{e}");
        let unclosed = format!("solid a\n{FACET}solid b\n{FACET}endsolid b\n");
        assert!(read(unclosed.as_bytes()).is_err());
    }

    #[test]
    fn a_binary_file_with_a_solid_header_and_padding_reads_as_binary() {
        let mut b = b"solid exported by package".to_vec();
        b.resize(80, b' ');
        b.extend(1u32.to_le_bytes());
        for x in [0f32, 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 0.] {
            b.extend(x.to_le_bytes());
        }
        b.extend([0u8; 2]);
        b.extend([0u8; 7]);
        let d = read(&b).unwrap();
        assert_eq!(d.mesh.unwrap().n_faces(), 1);
        assert_eq!(
            d.warnings,
            ["binary stl declares 1 triangles; ignored 7 trailing bytes"]
        );
    }
}
