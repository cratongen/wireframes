use rayon::prelude::*;
use wireframes_core::{Column, Error, Mesh, Result, Table};

use crate::common::{
    FromBytes, Scanner, Welder, Welder32, as_str, canon_f32_bits, check_allowed_columns, cross,
    decode_name, encode_name, fmt_at, fmt_err, int64_values, invalid, lossy, mesh_only_ref,
    par_format_into, parse_coord_lazy, push_xyz, unit_or_zero, utf8_values,
};
use crate::{Data, DataRef, WriteOptions};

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn read_binary_avx2(
    body: &[u8],
    n: usize,
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>, Option<Vec<i64>>)> {
    use std::arch::x86_64::*;

    let mut w = Welder32::with_capacity((n / 2).saturating_add(16));
    let mut tris = Vec::with_capacity(n);
    let mut attr: Option<Vec<i64>> = None;

    let exp_mask = _mm256_set1_epi32(0x7F80_0000u32 as i32);
    let neg_zero = _mm256_set1_epi32(0x8000_0000u32 as i32);

    for (f, rec) in body.chunks_exact(50).enumerate() {
        let v0 = unsafe { _mm256_loadu_si256(rec.as_ptr().add(12).cast()) };
        let b8 = u32::from_le_bytes(rec[44..48].try_into().unwrap());

        let nonfin = _mm256_cmpeq_epi32(_mm256_and_si256(v0, exp_mask), exp_mask);
        if _mm256_testz_si256(nonfin, nonfin) == 0 || (b8 & 0x7F80_0000) == 0x7F80_0000 {
            return Err(fmt_err!("triangle {f} has a non-finite coordinate"));
        }

        let is_nz = _mm256_cmpeq_epi32(v0, neg_zero);
        let keys_v = _mm256_andnot_si256(is_nz, v0);

        let mut raw = [0u32; 8];
        let mut keys = [0u32; 8];
        unsafe {
            _mm256_storeu_si256(raw.as_mut_ptr().cast(), v0);
            _mm256_storeu_si256(keys.as_mut_ptr().cast(), keys_v);
        }
        let k8 = if b8 == 0x8000_0000 { 0 } else { b8 };

        let i0 = w.insert_f32_bits([keys[0], keys[1], keys[2]], [raw[0], raw[1], raw[2]]);
        let i1 = w.insert_f32_bits([keys[3], keys[4], keys[5]], [raw[3], raw[4], raw[5]]);
        let i2 = w.insert_f32_bits([keys[6], keys[7], k8], [raw[6], raw[7], b8]);
        tris.push([i0, i1, i2]);

        let a = u16::from_le_bytes([rec[48], rec[49]]);
        if a != 0 {
            let v = attr.get_or_insert_with(|| vec![0i64; n]);
            v[f] = a as i64;
        }
    }

    Ok((w.verts, tris, attr))
}

fn read_binary_scalar(
    body: &[u8],
    n: usize,
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>, Option<Vec<i64>>)> {
    let mut w = Welder32::with_capacity((n / 2).saturating_add(16));
    let mut tris = Vec::with_capacity(n);
    let mut attr: Option<Vec<i64>> = None;

    for (f, rec) in body.chunks_exact(50).enumerate() {
        let mut tri = [0u32; 3];
        for (vi, slot) in tri.iter_mut().enumerate() {
            let off = 12 + vi * 12;
            let b0 = u32::from_le_bytes(rec[off..off + 4].try_into().unwrap());
            let b1 = u32::from_le_bytes(rec[off + 4..off + 8].try_into().unwrap());
            let b2 = u32::from_le_bytes(rec[off + 8..off + 12].try_into().unwrap());
            if (b0 & 0x7F80_0000) == 0x7F80_0000
                || (b1 & 0x7F80_0000) == 0x7F80_0000
                || (b2 & 0x7F80_0000) == 0x7F80_0000
            {
                return Err(fmt_err!("triangle {f} has a non-finite coordinate"));
            }
            let key = [
                canon_f32_bits(f32::from_bits(b0)),
                canon_f32_bits(f32::from_bits(b1)),
                canon_f32_bits(f32::from_bits(b2)),
            ];
            *slot = w.insert_f32_bits(key, [b0, b1, b2]);
        }
        tris.push(tri);
        let a = u16::from_le_bytes([rec[48], rec[49]]);
        if a != 0 {
            let v = attr.get_or_insert_with(|| vec![0i64; n]);
            v[f] = a as i64;
        }
    }

    Ok((w.verts, tris, attr))
}

fn read_binary(r: &[u8], n: usize, warnings: Vec<String>) -> Result<Data> {
    let body = &r[84..84 + 50 * n];
    #[cfg(target_arch = "x86_64")]
    let (verts, tris, attr) = if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe { read_binary_avx2(body, n)? }
    } else {
        read_binary_scalar(body, n)?
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (verts, tris, attr) = read_binary_scalar(body, n)?;

    let mut mesh = Mesh::new(verts, tris)?;
    if let Some(attr) = attr {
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
    #[inline]
    fn expect(&mut self, kw: &str) -> Result<()> {
        match self.0.next_token() {
            Some(t) if t.eq_ignore_ascii_case(kw.as_bytes()) => Ok(()),
            t => Err(fmt_at!(
                self.0.line(),
                "expected {kw:?}, found {:?}",
                lossy(t.unwrap_or(b"end of file"))
            )),
        }
    }

    #[inline]
    fn number(&mut self) -> Result<f64> {
        let pos = self.0.pos;
        let t = self
            .0
            .next_token()
            .ok_or_else(|| Error::format_at(self.0.line_at(pos), "file ends inside a facet"))?;
        parse_coord_lazy(t, || self.0.line())
    }
}

fn read_ascii(r: &[u8]) -> Result<Data> {
    let mut c = Cursor(Scanner::new(r));
    let est_tris = r.len() / 220;
    let mut w = Welder::with_capacity((est_tris / 2).saturating_add(16));
    let mut tris = Vec::with_capacity(est_tris);
    let mut names: Vec<&[u8]> = Vec::new();
    let mut solid_of_face = Vec::with_capacity(est_tris);
    let mut corners = Vec::with_capacity(4);
    let (mut current, mut short, mut open) = (None, 0usize, None);
    while let Some(t) = c.0.next_token() {
        if t.eq_ignore_ascii_case(b"solid") {
            let line = c.0.sync_line();
            if let Some(at) = open {
                return Err(fmt_at!(
                    line,
                    "solid opened on line {at} has no endsolid before this solid"
                ));
            }
            open = Some(line);
            current = Some(names.len() as u32);
            names.push(c.0.rest_of_line(false));
        } else if t.eq_ignore_ascii_case(b"endsolid") {
            c.0.rest_of_line(false);
            (current, open) = (None, None);
        } else if t.eq_ignore_ascii_case(b"facet") {
            c.expect("normal")?;
            // Skip the 3 discarded facet normal tokens without parsing them.
            let _ = c.0.next_token();
            let _ = c.0.next_token();
            let _ = c.0.next_token();
            c.expect("outer")?;
            c.expect("loop")?;
            corners.clear();
            loop {
                let pos = c.0.pos;
                match c.0.next_token() {
                    Some(t) if t.eq_ignore_ascii_case(b"vertex") => {
                        corners.push([c.number()?, c.number()?, c.number()?]);
                    }
                    Some(t) if t.eq_ignore_ascii_case(b"endloop") => break,
                    t => {
                        return Err(fmt_at!(
                            c.0.line_at(pos),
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
                c.0.line(),
                "expected \"solid\", \"facet\" or \"endsolid\", found {:?}",
                lossy(t)
            ));
        }
    }
    if let Some(at) = open {
        return Err(fmt_at!(
            c.0.line(),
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

#[inline]
fn normal(c: [[f64; 3]; 3]) -> [f64; 3] {
    unit_or_zero(cross(
        [c[1][0] - c[0][0], c[1][1] - c[0][1], c[1][2] - c[0][2]],
        [c[2][0] - c[0][0], c[2][1] - c[0][1], c[2][2] - c[0][2]],
    ))
}

/// The name a mesh without a `solid` column is written under; a column value
/// equal to it is written escaped so the reader keeps the column.
const DEFAULT_SOLID: &[u8] = b"wireframes";

fn push_solid_name(name: Option<&str>, out: &mut Vec<u8>) {
    match name {
        Some(n) if n.as_bytes() == DEFAULT_SOLID => out.extend_from_slice(b"%77ireframes"),
        _ => encode_name(name, false, out),
    }
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    write_ref(data.as_ref(), opts)
}

pub(crate) fn write_ref(data: DataRef<'_>, opts: &WriteOptions) -> Result<Vec<u8>> {
    let m = mesh_only_ref(data, "stl")?;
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

#[inline]
fn write_ascii_facet(out: &mut Vec<u8>, c: [[f64; 3]; 3]) {
    out.extend_from_slice(b"  facet normal ");
    push_xyz(out, &normal(c));
    out.extend_from_slice(b"\n    outer loop\n      vertex ");
    push_xyz(out, &c[0]);
    out.extend_from_slice(b"\n      vertex ");
    push_xyz(out, &c[1]);
    out.extend_from_slice(b"\n      vertex ");
    push_xyz(out, &c[2]);
    out.extend_from_slice(b"\n    endloop\n  endfacet\n");
}

fn write_ascii(m: &Mesh, solids: Option<(&[String], &Column)>) -> Result<Vec<u8>> {
    let nf = m.n_faces();
    if nf == 0 {
        return Ok(b"solid wireframes\nendsolid wireframes\n".to_vec());
    }
    let verts = m.vertices();
    let tris = m.triangles();
    let mut out = Vec::with_capacity(nf * 260 + 64);

    match solids {
        None => {
            out.extend_from_slice(b"solid wireframes\n");
            par_format_into(&mut out, nf, 1024, 260, |buf, range| {
                for f in range {
                    let [a, b, c] = tris[f];
                    write_ascii_facet(
                        buf,
                        [verts[a as usize], verts[b as usize], verts[c as usize]],
                    );
                }
            });
            out.extend_from_slice(b"endsolid wireframes\n");
        }
        Some((v, col)) => {
            let mut f = 0;
            let mut name_buf = Vec::new();
            while f < nf {
                let solid = col.is_valid(f).then(|| v[f].as_str());
                let start = f;
                f += 1;
                while f < nf && col.is_valid(f).then(|| v[f].as_str()) == solid {
                    f += 1;
                }
                name_buf.clear();
                push_solid_name(solid, &mut name_buf);
                out.extend_from_slice(b"solid ");
                out.extend_from_slice(&name_buf);
                out.push(b'\n');
                let run_len = f - start;
                par_format_into(&mut out, run_len, 1024, 260, |buf, range| {
                    for off in range {
                        let [a, b, c] = tris[start + off];
                        write_ascii_facet(
                            buf,
                            [verts[a as usize], verts[b as usize], verts[c as usize]],
                        );
                    }
                });
                out.extend_from_slice(b"endsolid ");
                out.extend_from_slice(&name_buf);
                out.push(b'\n');
            }
        }
    }
    Ok(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn f32_rounding_avx2(verts: &[[f64; 3]]) -> (usize, f64) {
    use std::arch::x86_64::*;

    let sign_bit = _mm256_set1_pd(-0.0);
    let zero = _mm256_setzero_pd();
    let mut worst_v = zero;
    let mut moved = 0usize;

    let mut i = 0;
    let n = verts.len();
    while i + 4 <= n {
        let (a, b, c) = unsafe {
            let ptr: *const f64 = verts.as_ptr().add(i).cast();
            (
                _mm256_loadu_pd(ptr),
                _mm256_loadu_pd(ptr.add(4)),
                _mm256_loadu_pd(ptr.add(8)),
            )
        };

        let ra = _mm256_cvtps_pd(_mm256_cvtpd_ps(a));
        let rb = _mm256_cvtps_pd(_mm256_cvtpd_ps(b));
        let rc = _mm256_cvtps_pd(_mm256_cvtpd_ps(c));

        let da = _mm256_andnot_pd(sign_bit, _mm256_sub_pd(a, ra));
        let db = _mm256_andnot_pd(sign_bit, _mm256_sub_pd(b, rb));
        let dc = _mm256_andnot_pd(sign_bit, _mm256_sub_pd(c, rc));

        worst_v = _mm256_max_pd(worst_v, _mm256_max_pd(da, _mm256_max_pd(db, dc)));

        let ma = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NEQ_OQ>(da, zero)) as u32;
        let mb = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NEQ_OQ>(db, zero)) as u32;
        let mc = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NEQ_OQ>(dc, zero)) as u32;
        let bits = ma | (mb << 4) | (mc << 8);
        moved += usize::from((bits & 0x007) != 0)
            + usize::from((bits & 0x038) != 0)
            + usize::from((bits & 0x1C0) != 0)
            + usize::from((bits & 0xE00) != 0);

        i += 4;
    }

    let mut lane = [0.0f64; 4];
    unsafe { _mm256_storeu_pd(lane.as_mut_ptr(), worst_v) };
    let mut worst = lane[0].max(lane[1]).max(lane[2]).max(lane[3]);

    for p in &verts[i..] {
        let d = (p[0] - p[0] as f32 as f64)
            .abs()
            .max((p[1] - p[1] as f32 as f64).abs())
            .max((p[2] - p[2] as f32 as f64).abs());
        if d != 0.0 {
            moved += 1;
            worst = worst.max(d);
        }
    }
    (moved, worst)
}

/// How many vertices binary STL moves by storing them as f32, and the largest
/// coordinate change.
pub fn f32_rounding(m: &Mesh) -> (usize, f64) {
    let verts = m.vertices();
    #[cfg(target_arch = "x86_64")]
    if verts.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { f32_rounding_avx2(verts) };
    }
    let (mut moved, mut worst) = (0, 0.0f64);
    for p in verts {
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

#[inline]
fn to_f32(x: f64) -> Result<f32> {
    let y = x as f32;
    y.is_finite()
        .then_some(y)
        .ok_or_else(|| invalid!("coordinate {x} does not fit in the f32 range of binary stl"))
}

#[inline]
fn write_binary_one_scalar(
    rec: &mut [u8],
    verts: &[[f64; 3]],
    tri: [u32; 3],
    attr: u16,
) -> Result<()> {
    let c = [
        verts[tri[0] as usize],
        verts[tri[1] as usize],
        verts[tri[2] as usize],
    ];
    let n = normal(c);
    rec[0..4].copy_from_slice(&(n[0] as f32).to_le_bytes());
    rec[4..8].copy_from_slice(&(n[1] as f32).to_le_bytes());
    rec[8..12].copy_from_slice(&(n[2] as f32).to_le_bytes());
    for (vi, p) in c.iter().enumerate() {
        let off = 12 + vi * 12;
        rec[off..off + 4].copy_from_slice(&to_f32(p[0])?.to_le_bytes());
        rec[off + 4..off + 8].copy_from_slice(&to_f32(p[1])?.to_le_bytes());
        rec[off + 8..off + 12].copy_from_slice(&to_f32(p[2])?.to_le_bytes());
    }
    rec[48..50].copy_from_slice(&attr.to_le_bytes());
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn write_binary_chunk_avx2_fma(
    out: &mut [u8],
    verts: &[[f64; 3]],
    tris: &[[u32; 3]],
    attrs: Option<&[u16]>,
) -> Result<()> {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_pd();
    let inf = _mm256_set1_pd(f64::INFINITY);
    let exp_mask = _mm_set1_epi32(0x7F80_0000u32 as i32);

    let n = tris.len();
    let mut f = 0;
    while f + 4 <= n {
        let p0 = [
            verts[tris[f][0] as usize],
            verts[tris[f + 1][0] as usize],
            verts[tris[f + 2][0] as usize],
            verts[tris[f + 3][0] as usize],
        ];
        let p1 = [
            verts[tris[f][1] as usize],
            verts[tris[f + 1][1] as usize],
            verts[tris[f + 2][1] as usize],
            verts[tris[f + 3][1] as usize],
        ];
        let p2 = [
            verts[tris[f][2] as usize],
            verts[tris[f + 1][2] as usize],
            verts[tris[f + 2][2] as usize],
            verts[tris[f + 3][2] as usize],
        ];

        let ax = _mm256_setr_pd(p0[0][0], p0[1][0], p0[2][0], p0[3][0]);
        let ay = _mm256_setr_pd(p0[0][1], p0[1][1], p0[2][1], p0[3][1]);
        let az = _mm256_setr_pd(p0[0][2], p0[1][2], p0[2][2], p0[3][2]);
        let bx = _mm256_setr_pd(p1[0][0], p1[1][0], p1[2][0], p1[3][0]);
        let by = _mm256_setr_pd(p1[0][1], p1[1][1], p1[2][1], p1[3][1]);
        let bz = _mm256_setr_pd(p1[0][2], p1[1][2], p1[2][2], p1[3][2]);
        let cx = _mm256_setr_pd(p2[0][0], p2[1][0], p2[2][0], p2[3][0]);
        let cy = _mm256_setr_pd(p2[0][1], p2[1][1], p2[2][1], p2[3][1]);
        let cz = _mm256_setr_pd(p2[0][2], p2[1][2], p2[2][2], p2[3][2]);

        let ux = _mm256_sub_pd(bx, ax);
        let uy = _mm256_sub_pd(by, ay);
        let uz = _mm256_sub_pd(bz, az);
        let vx = _mm256_sub_pd(cx, ax);
        let vy = _mm256_sub_pd(cy, ay);
        let vz = _mm256_sub_pd(cz, az);

        let nx = _mm256_fmsub_pd(uy, vz, _mm256_mul_pd(uz, vy));
        let ny = _mm256_fmsub_pd(uz, vx, _mm256_mul_pd(ux, vz));
        let nz = _mm256_fmsub_pd(ux, vy, _mm256_mul_pd(uy, vx));

        let len_sq = _mm256_fmadd_pd(nx, nx, _mm256_fmadd_pd(ny, ny, _mm256_mul_pd(nz, nz)));
        let len = _mm256_sqrt_pd(len_sq);
        let ok = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(len, zero),
            _mm256_cmp_pd::<_CMP_LT_OQ>(len, inf),
        );
        let unx = _mm256_and_pd(ok, _mm256_div_pd(nx, len));
        let uny = _mm256_and_pd(ok, _mm256_div_pd(ny, len));
        let unz = _mm256_and_pd(ok, _mm256_div_pd(nz, len));

        let nxf = _mm256_cvtpd_ps(unx);
        let nyf = _mm256_cvtpd_ps(uny);
        let nzf = _mm256_cvtpd_ps(unz);

        let axf = _mm256_cvtpd_ps(ax);
        let ayf = _mm256_cvtpd_ps(ay);
        let azf = _mm256_cvtpd_ps(az);
        let bxf = _mm256_cvtpd_ps(bx);
        let byf = _mm256_cvtpd_ps(by);
        let bzf = _mm256_cvtpd_ps(bz);
        let cxf = _mm256_cvtpd_ps(cx);
        let cyf = _mm256_cvtpd_ps(cy);
        let czf = _mm256_cvtpd_ps(cz);

        let mut bad = _mm_setzero_si128();
        for v in [axf, ayf, azf, bxf, byf, bzf, cxf, cyf, czf] {
            let vi = _mm_castps_si128(v);
            bad = _mm_or_si128(bad, _mm_cmpeq_epi32(_mm_and_si128(vi, exp_mask), exp_mask));
        }
        if _mm_testz_si128(bad, bad) == 0 {
            for k in 0..4 {
                let a = attrs.map_or(0, |s| s[f + k]);
                write_binary_one_scalar(
                    &mut out[(f + k) * 50..(f + k + 1) * 50],
                    verts,
                    tris[f + k],
                    a,
                )?;
            }
            f += 4;
            continue;
        }

        let mut snx = [0f32; 4];
        let mut sny = [0f32; 4];
        let mut snz = [0f32; 4];
        let mut sax = [0f32; 4];
        let mut say = [0f32; 4];
        let mut saz = [0f32; 4];
        let mut sbx = [0f32; 4];
        let mut sby = [0f32; 4];
        let mut sbz = [0f32; 4];
        let mut scx = [0f32; 4];
        let mut scy = [0f32; 4];
        let mut scz = [0f32; 4];
        unsafe {
            _mm_storeu_ps(snx.as_mut_ptr(), nxf);
            _mm_storeu_ps(sny.as_mut_ptr(), nyf);
            _mm_storeu_ps(snz.as_mut_ptr(), nzf);
            _mm_storeu_ps(sax.as_mut_ptr(), axf);
            _mm_storeu_ps(say.as_mut_ptr(), ayf);
            _mm_storeu_ps(saz.as_mut_ptr(), azf);
            _mm_storeu_ps(sbx.as_mut_ptr(), bxf);
            _mm_storeu_ps(sby.as_mut_ptr(), byf);
            _mm_storeu_ps(sbz.as_mut_ptr(), bzf);
            _mm_storeu_ps(scx.as_mut_ptr(), cxf);
            _mm_storeu_ps(scy.as_mut_ptr(), cyf);
            _mm_storeu_ps(scz.as_mut_ptr(), czf);
        }

        for k in 0..4 {
            let rec = &mut out[(f + k) * 50..(f + k + 1) * 50];
            rec[0..4].copy_from_slice(&snx[k].to_le_bytes());
            rec[4..8].copy_from_slice(&sny[k].to_le_bytes());
            rec[8..12].copy_from_slice(&snz[k].to_le_bytes());
            rec[12..16].copy_from_slice(&sax[k].to_le_bytes());
            rec[16..20].copy_from_slice(&say[k].to_le_bytes());
            rec[20..24].copy_from_slice(&saz[k].to_le_bytes());
            rec[24..28].copy_from_slice(&sbx[k].to_le_bytes());
            rec[28..32].copy_from_slice(&sby[k].to_le_bytes());
            rec[32..36].copy_from_slice(&sbz[k].to_le_bytes());
            rec[36..40].copy_from_slice(&scx[k].to_le_bytes());
            rec[40..44].copy_from_slice(&scy[k].to_le_bytes());
            rec[44..48].copy_from_slice(&scz[k].to_le_bytes());
            let a = attrs.map_or(0, |s| s[f + k]);
            rec[48..50].copy_from_slice(&a.to_le_bytes());
        }
        f += 4;
    }

    while f < n {
        let a = attrs.map_or(0, |s| s[f]);
        write_binary_one_scalar(&mut out[f * 50..(f + 1) * 50], verts, tris[f], a)?;
        f += 1;
    }
    Ok(())
}

fn write_binary_chunk(
    out: &mut [u8],
    verts: &[[f64; 3]],
    tris: &[[u32; 3]],
    attrs: Option<&[u16]>,
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if tris.len() >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        return unsafe { write_binary_chunk_avx2_fma(out, verts, tris, attrs) };
    }
    for (f, &tri) in tris.iter().enumerate() {
        let a = attrs.map_or(0, |s| s[f]);
        write_binary_one_scalar(&mut out[f * 50..(f + 1) * 50], verts, tri, a)?;
    }
    Ok(())
}

fn write_binary(m: &Mesh, fa: &Table) -> Result<Vec<u8>> {
    let attr_col = int64_values(fa, "stl_attribute")?;
    let nf = m.n_faces();
    let n = u32::try_from(nf).map_err(|_| {
        invalid!(
            "binary stl holds at most {} triangles, mesh has {nf}",
            u32::MAX
        )
    })?;

    let attrs: Option<Vec<u16>> = match attr_col {
        Some((v, c)) => {
            let mut out = Vec::with_capacity(nf);
            for f in 0..nf {
                let a = if c.is_valid(f) {
                    u16::try_from(v[f]).map_err(|_| {
                        invalid!("stl_attribute {} on face {f} does not fit in u16", v[f])
                    })?
                } else {
                    0
                };
                out.push(a);
            }
            Some(out)
        }
        None => None,
    };

    let mut out = vec![0u8; 84 + 50 * nf];
    out[..10].copy_from_slice(b"wireframes");
    out[80..84].copy_from_slice(&n.to_le_bytes());

    let verts = m.vertices();
    let tris = m.triangles();
    let body = &mut out[84..];
    const CHUNK_TRIS: usize = 2048;

    if nf >= CHUNK_TRIS * 2 {
        body.par_chunks_mut(CHUNK_TRIS * 50)
            .enumerate()
            .try_for_each(|(ci, chunk)| {
                let start = ci * CHUNK_TRIS;
                let end = (start + CHUNK_TRIS).min(nf);
                let attr_slice = attrs.as_deref().map(|a| &a[start..end]);
                write_binary_chunk(chunk, verts, &tris[start..end], attr_slice)
            })?;
    } else {
        write_binary_chunk(body, verts, tris, attrs.as_deref())?;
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
