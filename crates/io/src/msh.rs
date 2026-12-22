//! Gmsh MSH. Reads 4.1 and 2.x, ASCII and little-endian binary; writes 4.1.

use std::io::Write;

use wireframes_core::{Column, ColumnData, Error, Mesh, Result, Table};

use crate::common::{
    FromBytes, FxHashMap, PolygonFan, SKIP_HINT, Scanner, all_finite_f64, fits_exact_f64,
    fx_map_with_capacity, has_polygon_column, lossy, mesh_only_ref, par_format_into,
    parse_f64_bytes, parse_i64_bytes, parse_usize_bytes, push_f64, push_i64, push_usize, push_xyz,
    tris_and_quads, unsup, unsupported_column,
};
use crate::{Data, DataRef, WriteOptions};

/// Nodes of each Gmsh element type up to fourth order; type 0 does not exist.
const NODES: [usize; 32] = [
    0, 2, 3, 4, 4, 8, 6, 5, 3, 6, 9, 10, 27, 18, 14, 1, 8, 20, 15, 13, 9, 10, 12, 15, 15, 21, 4, 5,
    6, 20, 35, 56,
];

/// Corner nodes of a surface element type; high-order elements list their
/// corners first.
#[inline]
fn corners(kind: i64) -> Option<usize> {
    match kind {
        2 | 9 | 20..=25 => Some(3),
        3 | 10 | 16 => Some(4),
        _ => None,
    }
}

#[inline]
fn dimension(kind: i64) -> usize {
    match kind {
        15 => 0,
        1 | 8 | 26..=28 => 1,
        k if corners(k).is_some() => 2,
        _ => 3,
    }
}

struct Cursor<'a> {
    s: Scanner<'a>,
    binary: bool,
}

impl<'a> Cursor<'a> {
    fn fail(&self, message: impl Into<String>) -> Error {
        if self.binary {
            Error::format(format!("byte {}: {}", self.s.pos, message.into()))
        } else {
            Error::format_at(self.s.line(), message)
        }
    }

    /// The next non-blank line, trimmed.
    #[inline]
    fn line(&mut self) -> Option<&'a [u8]> {
        self.s.skip_ws();
        (self.s.pos < self.s.b.len()).then(|| self.s.rest_of_line(true))
    }

    #[inline]
    fn next_tok(&mut self, what: &str) -> Result<&'a [u8]> {
        self.s
            .next_token()
            .ok_or_else(|| self.fail(format!("file ends before {what}")))
    }

    /// A whitespace-separated text token, in both ASCII and binary files.
    fn text<T: std::str::FromStr>(&mut self, what: &str) -> Result<T> {
        let tok = self.next_tok(what)?;
        std::str::from_utf8(tok)
            .ok()
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| self.fail(format!("expected {what}, found {:?}", lossy(tok))))
    }

    #[inline]
    fn text_i64(&mut self, what: &str) -> Result<i64> {
        let tok = self.next_tok(what)?;
        parse_i64_bytes(tok)
            .ok_or_else(|| self.fail(format!("expected {what}, found {:?}", lossy(tok))))
    }

    #[inline]
    fn text_u64(&mut self, what: &str) -> Result<u64> {
        let tok = self.next_tok(what)?;
        parse_usize_bytes(tok)
            .map(|v| v as u64)
            .or_else(|| std::str::from_utf8(tok).ok()?.parse::<u64>().ok())
            .ok_or_else(|| self.fail(format!("expected {what}, found {:?}", lossy(tok))))
    }

    #[inline]
    fn text_usize(&mut self, what: &str) -> Result<usize> {
        let tok = self.next_tok(what)?;
        parse_usize_bytes(tok)
            .ok_or_else(|| self.fail(format!("expected {what}, found {:?}", lossy(tok))))
    }

    #[inline]
    fn text_f64(&mut self, what: &str) -> Result<f64> {
        let tok = self.next_tok(what)?;
        parse_f64_bytes(tok)
            .ok_or_else(|| self.fail(format!("expected {what}, found {:?}", lossy(tok))))
    }

    #[inline]
    fn bin<T: FromBytes>(&mut self, what: &str) -> Result<T> {
        self.s
            .read_le()
            .ok_or_else(|| self.fail(format!("file ends before {what}")))
    }

    #[inline]
    fn val_f64(&mut self, what: &str) -> Result<f64> {
        if self.binary {
            self.bin::<f64>(what)
        } else {
            self.text_f64(what)
        }
    }

    #[inline]
    fn val_u64(&mut self, what: &str) -> Result<u64> {
        if self.binary {
            self.bin::<u64>(what)
        } else {
            self.text_u64(what)
        }
    }

    /// A 4-byte signed int in binary files.
    #[inline]
    fn int(&mut self, what: &str) -> Result<i64> {
        if self.binary {
            self.bin::<i32>(what).map(i64::from)
        } else {
            self.text_i64(what)
        }
    }

    #[inline]
    fn pos_tag(&mut self, what: &str) -> Result<u64> {
        let t = self.int(what)?;
        u64::try_from(t).map_err(|_| self.fail(format!("tag {t} is negative")))
    }

    #[inline]
    fn xyz(&mut self) -> Result<[f64; 3]> {
        Ok([self.val_f64("x")?, self.val_f64("y")?, self.val_f64("z")?])
    }

    #[inline]
    fn count(&mut self, what: &str) -> Result<usize> {
        let n = self.val_u64(what)?;
        usize::try_from(n).map_err(|_| self.fail(format!("{what} {n} is too large")))
    }

    fn end(&mut self, section: &str) -> Result<()> {
        let marker = format!("$End{section}");
        while let Some(line) = self.line() {
            if line == marker.as_bytes() {
                return Ok(());
            }
        }
        Err(self.fail(format!("file ends before {marker}")))
    }
}

/// Tag-to-row lookup using a dense `Vec<u32>` when tags fit a compact range,
/// with automatic `FxHashMap<u64, u32>` fallback for out-of-range or sparse tags.
#[derive(Default)]
struct TagMap {
    dense: Vec<u32>,
    dense_min: u64,
    sparse: FxHashMap<u64, u32>,
}

impl TagMap {
    fn configure_dense(&mut self, num_items: usize, min_tag: u64, max_tag: u64) {
        if self.dense.is_empty() && self.sparse.is_empty() && num_items > 0 && min_tag <= max_tag {
            let span = max_tag - min_tag;
            let limit = (num_items as u64).saturating_mul(4).min(64_000_000);
            if span <= limit {
                self.dense = vec![u32::MAX; span as usize + 1];
                self.dense_min = min_tag;
                return;
            }
        }
        self.sparse.reserve(num_items);
    }

    fn reserve_sparse(&mut self, n: usize) {
        self.sparse.reserve(n);
    }

    /// Returns `true` if `tag` was already present (duplicate).
    #[inline]
    fn insert(&mut self, tag: u64, val: u32) -> bool {
        if !self.dense.is_empty() && tag >= self.dense_min {
            let idx = tag - self.dense_min;
            if (idx as usize) < self.dense.len() {
                let slot = &mut self.dense[idx as usize];
                if *slot != u32::MAX {
                    return true;
                }
                *slot = val;
                return false;
            }
        }
        self.sparse.insert(tag, val).is_some()
    }

    #[inline]
    fn get(&self, tag: u64) -> Option<u32> {
        if !self.dense.is_empty() && tag >= self.dense_min {
            let idx = tag - self.dense_min;
            if (idx as usize) < self.dense.len() {
                let v = self.dense[idx as usize];
                return (v != u32::MAX).then_some(v);
            }
        }
        self.sparse.get(&tag).copied()
    }
}

/// Columns of `$NodeData` or `$ElementData`, one per component, by name.
#[derive(Default)]
struct Fields {
    columns: Vec<(String, Vec<f64>, Vec<bool>)>,
}

impl Fields {
    fn set(&mut self, name: String, values: Vec<f64>, valid: Vec<bool>) {
        match self.columns.iter_mut().find(|(n, _, _)| *n == name) {
            Some(c) => (c.1, c.2) = (values, valid),
            None => self.columns.push((name, values, valid)),
        }
    }

    fn add_to_table(
        self,
        mut table: Table,
        reserved: &[&str],
        warnings: &mut Vec<String>,
    ) -> Result<Table> {
        for (name, values, valid) in self.columns {
            if reserved.contains(&name.as_str()) {
                warnings.push(format!(
                    "skipped element data {name:?}, which would replace the face column of that name"
                ));
                continue;
            }
            table = table.with_column(&name, Column::f64(values).with_valid(valid)?)?;
        }
        Ok(table)
    }
}

/// Reads one data section; `rows_by_tag` maps tag to row index.
fn read_data(c: &mut Cursor, fields: &mut Fields, rows: usize, rows_by_tag: &TagMap) -> Result<()> {
    let strings = c.text_usize("the number of string tags")?;
    let mut name = "data".to_string();
    for k in 0..strings {
        let line = c
            .line()
            .ok_or_else(|| c.fail("file ends before a string tag"))?;
        if k == 0 {
            name = unquote(line);
        }
    }
    for _ in 0..c.text_usize("the number of real tags")? {
        c.text_f64("a real tag")?;
    }
    let ints = (0..c.text_usize("the number of integer tags")?)
        .map(|_| c.text_i64("an integer tag"))
        .collect::<Result<Vec<_>>>()?;
    let components = ints.get(1).copied().unwrap_or(1);
    let count = ints.get(2).copied().unwrap_or(0);
    if !(1..=9).contains(&components) {
        return Err(unsup!(
            "msh data {name:?} has {components} components; from 1 to 9 are read"
        ));
    }
    let count =
        usize::try_from(count).map_err(|_| c.fail(format!("data {name:?} has {count} values")))?;
    if c.binary {
        c.s.rest_of_line(true);
    }
    let mut values = vec![(vec![f64::NAN; rows], vec![false; rows]); components as usize];
    for _ in 0..count {
        let tag = c.int("a data tag")?;
        let at = u64::try_from(tag)
            .ok()
            .and_then(|t| rows_by_tag.get(t))
            .map(|i| i as usize)
            .ok_or_else(|| c.fail(format!("data {name:?} names unknown tag {tag}")))?;
        for (v, ok) in &mut values {
            v[at] = c.val_f64("a data value")?;
            ok[at] = true;
        }
    }
    for (k, (v, ok)) in values.into_iter().enumerate() {
        let column = if components == 1 {
            name.clone()
        } else {
            format!("{name}_{k}")
        };
        fields.set(column, v, ok);
    }
    Ok(())
}

/// A string tag without its one pair of outer quotes.
fn unquote(line: &[u8]) -> String {
    let line = line.trim_ascii();
    let inner = line
        .strip_prefix(b"\"")
        .and_then(|l| l.strip_suffix(b"\""))
        .unwrap_or(line);
    lossy(inner).into_owned()
}

struct Faces {
    fan: PolygonFan,
    physical: Vec<Option<i64>>,
    tags: TagMap,
    skipped: [usize; 4],
}

impl Default for Faces {
    fn default() -> Self {
        Self {
            fan: PolygonFan::with_source(0),
            physical: Vec::new(),
            tags: TagMap::default(),
            skipped: [0; 4],
        }
    }
}

impl Faces {
    #[inline]
    fn push_elem(
        &mut self,
        c: &Cursor,
        nodes: &Nodes,
        kind: i64,
        tag: u64,
        node_tags: &[u64],
        physical: Option<i64>,
    ) -> Result<()> {
        let Some(n) = corners(kind) else {
            self.skipped[dimension(kind)] += 1;
            return Ok(());
        };
        let mut ids = [0u32; 4];
        for k in 0..n {
            ids[k] = nodes.get(c, tag, node_tags[k])?;
        }
        let e = self.physical.len() as u32;
        if self.tags.insert(tag, e) {
            return Err(c.fail(format!("element tag {tag} appears twice")));
        }
        self.fan.push(&ids[..n], e);
        self.physical.push(physical);
        Ok(())
    }
}

#[derive(Default)]
struct Nodes {
    points: Vec<[f64; 3]>,
    index: TagMap,
}

impl Nodes {
    #[inline]
    fn push(&mut self, c: &Cursor, tag: u64, p: [f64; 3]) -> Result<()> {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(c.fail(format!("node {tag} has a coordinate that is not finite")));
        }
        if self.index.insert(tag, self.points.len() as u32) {
            return Err(c.fail(format!("node tag {tag} appears twice")));
        }
        self.points.push(p);
        Ok(())
    }

    #[inline]
    fn get(&self, c: &Cursor, element: u64, tag: u64) -> Result<u32> {
        self.index
            .get(tag)
            .ok_or_else(|| c.fail(format!("element {element} uses unknown node {tag}")))
    }
}

#[inline]
fn node_count(c: &Cursor, kind: i64) -> Result<usize> {
    usize::try_from(kind)
        .ok()
        .and_then(|k| NODES.get(k).copied())
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            unsup!(
                "{} is not read; wireframes reads gmsh element types 1 to 31",
                c.fail(format!("element type {kind}"))
            )
        })
}

/// Reads `$Elements` of a 2.x file.
fn elements_v2(c: &mut Cursor, nodes: &Nodes, faces: &mut Faces) -> Result<()> {
    let n = c.text_usize("the number of elements")?;
    if c.binary {
        c.s.rest_of_line(true);
    }
    let est = n.min(c.s.b.len().saturating_sub(c.s.pos) / 8);
    faces.fan.tris.reserve(est);
    faces.fan.source.reserve(est);
    faces.physical.reserve(est);
    faces.tags.reserve_sparse(est);
    let mut node_tags = Vec::with_capacity(8);
    let mut read = 0;
    while read < n {
        let (mut kind, mut group, mut tag_count) = (0, 1, 0);
        if c.binary {
            kind = c.int("an element type")?;
            let count = c.int("an element count")?;
            tag_count = c.int("the number of element tags")?;
            group = usize::try_from(count)
                .ok()
                .filter(|&g| g > 0 && g <= n - read)
                .ok_or_else(|| c.fail(format!("element group of {count} elements")))?;
        }
        for _ in 0..group {
            let tag = c.pos_tag("an element tag")?;
            if !c.binary {
                kind = c.int("an element type")?;
                tag_count = c.int("the number of tags")?;
            }
            let mut physical = None;
            for k in 0..tag_count.max(0) {
                let t = c.int("an element tag")?;
                if k == 0 && t != 0 {
                    physical = Some(t.abs());
                }
            }
            let nc = node_count(c, kind)?;
            node_tags.clear();
            for _ in 0..nc {
                node_tags.push(c.pos_tag("a node tag")?);
            }
            faces.push_elem(c, nodes, kind, tag, &node_tags, physical)?;
            read += 1;
        }
    }
    Ok(())
}

/// Reads a mesh of triangles and quadrangles (first-order corners of
/// high-order ones); other elements are counted in `warnings`. Physical groups
/// are the face column `physical` (the group name, else its tag), node and
/// element data are `Float64` columns, one per component.
pub fn read(bytes: &[u8]) -> Result<Data> {
    let mut c = Cursor {
        s: Scanner::new(bytes),
        binary: false,
    };
    let mut v4: Option<bool> = None;
    let (mut names, mut entity_physical) = (FxHashMap::default(), FxHashMap::default());
    let mut several_groups = 0usize;
    let (mut nodes, mut faces) = (Nodes::default(), Faces::default());
    let (mut node_fields, mut face_fields) = (Fields::default(), Fields::default());
    let mut warnings = Vec::new();
    while let Some(marker) = c.line() {
        let Some(section) = marker.strip_prefix(b"$") else {
            return Err(c.fail(format!(
                "expected a $section, found {:?}",
                lossy(&marker[..marker.len().min(40)])
            )));
        };
        let section = lossy(section).into_owned();
        if v4.is_none() && section != "MeshFormat" {
            return Err(c.fail("a msh file starts with $MeshFormat"));
        }
        match section.as_str() {
            "MeshFormat" => {
                let version: String = c.text("the format version")?;
                let file_type: u8 = c.text("the file type")?;
                let size = c.text_usize("the data size")?;
                v4 = Some(match version.as_str() {
                    "4.1" => true,
                    v if v.starts_with("2.") => false,
                    v => {
                        return Err(unsup!(
                            "msh version {v} is not read; save it as version 4.1 or 2.2"
                        ));
                    }
                });
                if file_type == 1 {
                    c.s.rest_of_line(true);
                    if size != 8 {
                        return Err(unsup!(
                            "binary msh with {size}-byte sizes is not read; only 8 is"
                        ));
                    }
                    if c.bin::<i32>("the endianness check")? != 1 {
                        return Err(Error::Unsupported(
                            "big-endian binary msh is not read".into(),
                        ));
                    }
                    c.binary = true;
                }
            }
            "PhysicalNames" => {
                for _ in 0..c.text_usize("the number of physical names")? {
                    let (dim, tag) = (
                        c.text_i64("a physical dimension")?,
                        c.text_i64("a physical tag")?,
                    );
                    names.insert((dim, tag), unquote(c.s.rest_of_line(true)));
                }
            }
            "Entities" if v4 == Some(true) => {
                let counts = [
                    c.count("the number of points")?,
                    c.count("the number of curves")?,
                    c.count("the number of surfaces")?,
                    c.count("the number of volumes")?,
                ];
                for (dim, &n) in counts.iter().enumerate() {
                    for _ in 0..n {
                        let tag = c.int("an entity tag")?;
                        for _ in 0..if dim == 0 { 3 } else { 6 } {
                            c.val_f64("an entity bounding box")?;
                        }
                        let groups = c.count("the number of physical tags")?;
                        let mut first = None;
                        for _ in 0..groups {
                            let p = c.int("a physical tag")?;
                            first = first.or(Some(p.abs()));
                        }
                        several_groups += usize::from(groups > 1);
                        if let Some(p) = first {
                            entity_physical.insert((dim as i64, tag), p);
                        }
                        if dim > 0 {
                            for _ in 0..c.count("the number of bounding entities")? {
                                c.int("a bounding entity")?;
                            }
                        }
                    }
                }
            }
            "Nodes" if v4 == Some(true) => {
                let blocks = c.count("the number of node blocks")?;
                let num_nodes = c.count("a node count")?;
                let min_tag = c.val_u64("a node count")?;
                let max_tag = c.val_u64("a node count")?;
                let est = num_nodes.min(bytes.len() / 8);
                nodes.points.reserve(est);
                nodes.index.configure_dense(est, min_tag, max_tag);
                let mut tags = Vec::new();
                for _ in 0..blocks {
                    let dim = c.int("an entity dimension")?;
                    c.int("an entity tag")?;
                    let parametric = c.int("the parametric flag")?;
                    let n = c.count("the number of nodes in a block")?;
                    if c.binary
                        && parametric == 0
                        && let Some(need) = n.checked_mul(32)
                        && bytes.len() - c.s.pos >= need
                    {
                        let tag_bytes = &bytes[c.s.pos..c.s.pos + n * 8];
                        let coord_bytes = &bytes[c.s.pos + n * 8..c.s.pos + need];
                        let base_idx = nodes.points.len();
                        nodes.points.resize(base_idx + n, [0.0; 3]);
                        #[cfg(target_endian = "little")]
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                coord_bytes.as_ptr(),
                                nodes.points.as_mut_ptr().add(base_idx).cast::<u8>(),
                                n * 24,
                            );
                        }
                        #[cfg(not(target_endian = "little"))]
                        for (dst, ch) in nodes.points[base_idx..]
                            .iter_mut()
                            .zip(coord_bytes.chunks_exact(24))
                        {
                            dst[0] = f64::from_le_bytes(ch[0..8].try_into().unwrap());
                            dst[1] = f64::from_le_bytes(ch[8..16].try_into().unwrap());
                            dst[2] = f64::from_le_bytes(ch[16..24].try_into().unwrap());
                        }
                        let flat: &[f64] = unsafe {
                            std::slice::from_raw_parts(
                                nodes.points.as_ptr().add(base_idx).cast::<f64>(),
                                n * 3,
                            )
                        };
                        if !all_finite_f64(flat) {
                            let k = flat.iter().position(|x| !x.is_finite()).unwrap() / 3;
                            let tag =
                                u64::from_le_bytes(tag_bytes[k * 8..k * 8 + 8].try_into().unwrap());
                            return Err(
                                c.fail(format!("node {tag} has a coordinate that is not finite"))
                            );
                        }
                        for (k, ch) in tag_bytes.chunks_exact(8).enumerate() {
                            let tag = u64::from_le_bytes(ch.try_into().unwrap());
                            if nodes.index.insert(tag, (base_idx + k) as u32) {
                                return Err(c.fail(format!("node tag {tag} appears twice")));
                            }
                        }
                        c.s.pos += need;
                        continue;
                    }
                    tags.clear();
                    tags.reserve(n.min(bytes.len()));
                    for _ in 0..n {
                        tags.push(c.val_u64("a node tag")?);
                    }
                    for &tag in &tags {
                        let p = c.xyz()?;
                        if parametric == 1 {
                            for _ in 0..dim.clamp(0, 3) {
                                c.val_f64("a parametric coordinate")?;
                            }
                        }
                        nodes.push(&c, tag, p)?;
                    }
                }
            }
            "Nodes" => {
                let n = c.text_usize("the number of nodes")?;
                if c.binary {
                    c.s.rest_of_line(true);
                }
                let est = n.min(bytes.len() / 8);
                nodes.points.reserve(est);
                nodes.index.reserve_sparse(est);
                for _ in 0..n {
                    let (tag, p) = (c.pos_tag("a node tag")?, c.xyz()?);
                    nodes.push(&c, tag, p)?;
                }
            }
            "Elements" if v4 == Some(true) => {
                let blocks = c.count("the number of element blocks")?;
                let num_elems = c.count("an element count")?;
                let min_tag = c.val_u64("an element count")?;
                let max_tag = c.val_u64("an element count")?;
                let est = num_elems.min(bytes.len() / 8);
                faces.fan.tris.reserve(est);
                faces.fan.source.reserve(est);
                faces.physical.reserve(est);
                faces.tags.configure_dense(est, min_tag, max_tag);
                let mut node_tags = Vec::with_capacity(8);
                for _ in 0..blocks {
                    let (dim, entity, kind) = (
                        c.int("an entity dimension")?,
                        c.int("an entity tag")?,
                        c.int("an element type")?,
                    );
                    let n = c.count("the number of elements in a block")?;
                    let nc = node_count(&c, kind)?;
                    let physical = entity_physical.get(&(dim, entity)).copied();

                    if c.binary
                        && let Some(stride) = (1 + nc).checked_mul(8)
                        && let Some(need) = n.checked_mul(stride)
                        && bytes.len() - c.s.pos >= need
                    {
                        let blk = &bytes[c.s.pos..c.s.pos + need];
                        if let Some(cn) = corners(kind) {
                            for rec in blk.chunks_exact(stride) {
                                let tag = u64::from_le_bytes(rec[0..8].try_into().unwrap());
                                let mut ids = [0u32; 4];
                                for k in 0..cn {
                                    let nt = u64::from_le_bytes(
                                        rec[(k + 1) * 8..(k + 2) * 8].try_into().unwrap(),
                                    );
                                    ids[k] = nodes.get(&c, tag, nt)?;
                                }
                                let e = faces.physical.len() as u32;
                                if faces.tags.insert(tag, e) {
                                    return Err(c.fail(format!("element tag {tag} appears twice")));
                                }
                                faces.fan.push(&ids[..cn], e);
                                faces.physical.push(physical);
                            }
                        } else {
                            faces.skipped[dimension(kind)] += n;
                        }
                        c.s.pos += need;
                        continue;
                    }

                    node_tags.resize(nc, 0);
                    for _ in 0..n {
                        let tag = c.val_u64("an element tag")?;
                        for t in &mut node_tags {
                            *t = c.val_u64("a node tag")?;
                        }
                        faces.push_elem(&c, &nodes, kind, tag, &node_tags, physical)?;
                    }
                }
            }
            "Elements" => elements_v2(&mut c, &nodes, &mut faces)?,
            "NodeData" => read_data(&mut c, &mut node_fields, nodes.points.len(), &nodes.index)?,
            "ElementData" => {
                read_data(&mut c, &mut face_fields, faces.physical.len(), &faces.tags)?
            }
            "PartitionedEntities" | "ElementNodeData" | "InterpolationScheme" => {
                warnings.push(format!("skipped the ${section} section"));
            }
            _ => {}
        }
        c.end(&section)?;
    }
    if v4.is_none() {
        return Err(Error::format("empty msh file"));
    }
    let [points, lines, _, volumes] = faces.skipped;
    let skipped: Vec<String> = [(points, "point"), (lines, "line"), (volumes, "volume")]
        .into_iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, what)| format!("{n} {what}"))
        .collect();
    if !skipped.is_empty() {
        warnings.push(format!(
            "skipped {} elements; the mesh holds triangles and quadrangles",
            skipped.join(", ")
        ));
    }
    if several_groups > 0 {
        warnings.push(format!(
            "{several_groups} entities belong to several physical groups; the first one is kept"
        ));
    }
    let mut elem_ft = Table::new(faces.physical.len());
    if faces.physical.iter().any(Option::is_some) {
        let values = faces
            .physical
            .iter()
            .map(|p| {
                p.map_or(String::new(), |p| {
                    names.get(&(2, p)).cloned().unwrap_or_else(|| p.to_string())
                })
            })
            .collect();
        let named = faces.physical.iter().map(Option::is_some).collect();
        elem_ft = elem_ft.with_column("physical", Column::utf8(values).with_valid(named)?)?;
    }
    elem_ft = face_fields.add_to_table(elem_ft, &["physical", "polygon"], &mut warnings)?;
    let ft = if elem_ft.num_columns() == 0 {
        Table::new(faces.fan.tris.len())
    } else {
        elem_ft.take(&faces.fan.source)
    };
    let vt = node_fields.add_to_table(Table::new(nodes.points.len()), &[], &mut warnings)?;
    Ok(Data {
        mesh: Some(faces.fan.into_mesh(nodes.points, vt, ft)?),
        warnings,
        ..Data::default()
    })
}

enum DataCol<'a> {
    F64(&'a [f64], &'a Column),
    I64(&'a [i64], &'a Column),
    Bool(&'a [bool], &'a Column),
}

impl DataCol<'_> {
    #[inline]
    fn get(&self, row: usize) -> Option<f64> {
        match *self {
            DataCol::F64(v, c) => c.is_valid(row).then_some(v[row]),
            DataCol::I64(v, c) => c.is_valid(row).then_some(v[row] as f64),
            DataCol::Bool(v, c) => c.is_valid(row).then_some(f64::from(u8::from(v[row]))),
        }
    }

    fn count_valid(&self, len: usize) -> usize {
        let c = match *self {
            DataCol::F64(_, c) | DataCol::I64(_, c) | DataCol::Bool(_, c) => c,
        };
        len - c.null_count()
    }
}

struct Writer {
    out: Vec<u8>,
    binary: bool,
}

impl Writer {
    #[inline]
    fn size(&mut self, v: usize) {
        if self.binary {
            (v as u64).push_le(&mut self.out);
        } else {
            push_usize(&mut self.out, v);
            self.out.push(b' ');
        }
    }

    fn sizes(&mut self, vs: &[usize]) {
        vs.iter().for_each(|&v| self.size(v));
    }

    #[inline]
    fn int(&mut self, v: usize) -> Result<()> {
        let i = i32::try_from(v).map_err(|_| unsup!("msh stores {v} as a 32-bit int"))?;
        if self.binary {
            i.push_le(&mut self.out);
        } else {
            push_i64(&mut self.out, i as i64);
            self.out.push(b' ');
        }
        Ok(())
    }

    fn ints(&mut self, vs: &[usize]) -> Result<()> {
        vs.iter().try_for_each(|&v| self.int(v))
    }

    #[inline]
    fn double(&mut self, v: f64) {
        if self.binary {
            v.push_le(&mut self.out);
        } else {
            push_f64(&mut self.out, v);
            self.out.push(b' ');
        }
    }

    #[inline]
    fn newline(&mut self) {
        if !self.binary {
            if self.out.last() == Some(&b' ') {
                self.out.pop();
            }
            self.out.push(b'\n');
        }
    }

    fn section(&mut self, name: &str, f: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        self.out.push(b'$');
        self.out.extend_from_slice(name.as_bytes());
        self.out.push(b'\n');
        f(self)?;
        if self.binary {
            self.out.push(b'\n');
        }
        self.out.extend_from_slice(b"$End");
        self.out.extend_from_slice(name.as_bytes());
        self.out.push(b'\n');
        Ok(())
    }

    fn data_nodes(&mut self, name: &str, col: &DataCol<'_>, n: usize) -> Result<()> {
        let count = col.count_valid(n);
        self.section("NodeData", |w| {
            let _ = write!(w.out, "1\n\"{name}\"\n1\n0.0\n3\n0\n1\n{count}\n");
            if w.binary {
                w.out.reserve(count * 12);
                for i in 0..n {
                    if let Some(v) = col.get(i) {
                        w.int(i + 1)?;
                        v.push_le(&mut w.out);
                    }
                }
            } else {
                w.out.reserve(count * 24);
                for i in 0..n {
                    if let Some(v) = col.get(i) {
                        w.int(i + 1)?;
                        push_f64(&mut w.out, v);
                        w.out.push(b'\n');
                    }
                }
            }
            Ok(())
        })
    }

    fn data_elems(
        &mut self,
        name: &str,
        col: &DataCol<'_>,
        elements: &[(usize, [u32; 4], u8)],
    ) -> Result<()> {
        let count = elements
            .iter()
            .filter(|&&(f, _, _)| col.get(f).is_some())
            .count();
        self.section("ElementData", |w| {
            let _ = write!(w.out, "1\n\"{name}\"\n1\n0.0\n3\n0\n1\n{count}\n");
            if w.binary {
                w.out.reserve(count * 12);
                for (i, &(f, _, _)) in elements.iter().enumerate() {
                    if let Some(v) = col.get(f) {
                        w.int(i + 1)?;
                        v.push_le(&mut w.out);
                    }
                }
            } else {
                w.out.reserve(count * 24);
                for (i, &(f, _, _)) in elements.iter().enumerate() {
                    if let Some(v) = col.get(f) {
                        w.int(i + 1)?;
                        push_f64(&mut w.out, v);
                        w.out.push(b'\n');
                    }
                }
            }
            Ok(())
        })
    }
}

/// A name that reads back unchanged from a quoted string tag.
fn storable_name(name: &str) -> bool {
    !name.contains(['\n', '\r'])
}

/// Borrowed view of a numeric column as MSH data; None when MSH cannot store it.
fn data_col(c: &Column) -> Option<DataCol<'_>> {
    match &c.data {
        ColumnData::Float64(v) => Some(DataCol::F64(v, c)),
        ColumnData::Int64(v) if fits_exact_f64(c, v) => Some(DataCol::I64(v, c)),
        ColumnData::Bool(v) => Some(DataCol::Bool(v, c)),
        _ => None,
    }
}

fn unsupported(kind: &str, name: &str, why: &str, opts: &WriteOptions) -> Result<()> {
    unsupported_column("msh", kind, name, &format!(" ({why}){SKIP_HINT}"), opts)
}

/// Columns of `t` that MSH stores as data, checked before anything is written.
fn data_columns<'a>(
    t: &'a Table,
    kind: &str,
    reserved: &[&str],
    opts: &WriteOptions,
) -> Result<Vec<(&'a str, DataCol<'a>)>> {
    let mut out = Vec::new();
    for (name, c) in t.names().iter().zip(t.columns()) {
        if reserved.contains(&name.as_str()) {
            continue;
        }
        if !storable_name(name) {
            unsupported(kind, name, "its name has a line break", opts)?;
        } else if let Some(col) = data_col(c) {
            out.push((name.as_str(), col));
        } else {
            unsupported(kind, name, "msh data are numbers within 2^53", opts)?;
        }
    }
    Ok(out)
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    write_ref(data.as_ref(), opts)
}

/// MSH 4.1, binary unless `opts.ascii`. Each value of the face column
/// `physical` is a named physical group with a surface entity of its own;
/// faces without one share an entity with no group. Polygons of four corners
/// are quadrangles, longer ones their triangles. Numeric vertex and face
/// columns are node and element data, nulls left out.
pub(crate) fn write_ref(data: DataRef<'_>, opts: &WriteOptions) -> Result<Vec<u8>> {
    let m = mesh_only_ref(data, "msh")?;
    let m: &Mesh = &m;
    let ft = m.face_attributes();
    let mut physical: Option<(&[String], &Column)> = None;
    if let Some(c) = ft.column("physical") {
        match &c.data {
            ColumnData::Utf8(v) if (0..v.len()).all(|i| !c.is_valid(i) || storable_name(&v[i])) => {
                physical = Some((v, c));
            }
            ColumnData::Utf8(_) => {
                unsupported("face", "physical", "a group name has a line break", opts)?
            }
            _ => unsupported("face", "physical", "physical groups are text", opts)?,
        }
    }
    let node_data = data_columns(m.vertex_attributes(), "vertex", &[], opts)?;
    let face_data = data_columns(ft, "face", &["physical", "polygon"], opts)?;
    let has_poly = has_polygon_column(m)?;

    let fast_tris = !has_poly && physical.is_none();
    let elements = if fast_tris {
        Vec::new()
    } else {
        tris_and_quads(m)?
    };
    let mut names: Vec<&str> = Vec::new();
    let mut entity: Vec<usize> = Vec::new();
    let surfaces = if fast_tris {
        1
    } else {
        let mut name_map: FxHashMap<&str, usize> = fx_map_with_capacity(16);
        entity = elements
            .iter()
            .map(|&(f, _, _)| match physical {
                Some((v, c)) if c.is_valid(f) => {
                    let s = v[f].as_str();
                    *name_map.entry(s).or_insert_with(|| {
                        names.push(s);
                        names.len()
                    })
                }
                _ => 0,
            })
            .collect();
        let unnamed = names.len() + 1;
        let surfs = if entity.is_empty() || entity.contains(&0) {
            unnamed
        } else {
            names.len()
        };
        entity
            .iter_mut()
            .filter(|e| **e == 0)
            .for_each(|e| *e = unnamed);
        surfs
    };

    let ne = if fast_tris {
        m.n_faces()
    } else {
        elements.len()
    };
    let est = if opts.ascii {
        m.n_vertices() * 52 + ne * 32 + 256
    } else {
        m.n_vertices() * 32 + ne * 32 + 256
    };
    let mut w = Writer {
        out: Vec::with_capacity(est),
        binary: false,
    };
    w.section("MeshFormat", |w| {
        let _ = writeln!(w.out, "4.1 {} 8", u8::from(!opts.ascii));
        if !opts.ascii {
            1i32.push_le(&mut w.out);
            w.binary = true;
        }
        Ok(())
    })?;
    if !names.is_empty() {
        let _ = writeln!(w.out, "$PhysicalNames\n{}", names.len());
        for (i, name) in names.iter().enumerate() {
            let _ = writeln!(w.out, "2 {} \"{name}\"", i + 1);
        }
        w.out.extend_from_slice(b"$EndPhysicalNames\n");
    }
    let bounds = m.bounds().map_or([0.0; 6], |b| {
        [b.min[0], b.min[1], b.min[2], b.max[0], b.max[1], b.max[2]]
    });
    w.section("Entities", |w| {
        w.sizes(&[0, 0, surfaces, 0]);
        w.newline();
        for tag in 1..=surfaces {
            w.int(tag)?;
            bounds.into_iter().for_each(|x| w.double(x));
            let named = usize::from(tag <= names.len());
            w.size(named);
            if named == 1 {
                w.int(tag)?;
            }
            w.size(0);
            w.newline();
        }
        Ok(())
    })?;

    let verts = m.vertices();
    let (n, blocks) = (verts.len(), usize::from(!verts.is_empty()));
    w.section("Nodes", |w| {
        w.sizes(&[blocks, n, blocks, n]);
        w.newline();
        if n > 0 {
            w.ints(&[2, 1, 0])?;
            w.size(n);
            w.newline();
            if w.binary {
                w.out.reserve(n * 32);
                for i in 1..=n {
                    (i as u64).push_le(&mut w.out);
                }
                #[cfg(target_endian = "little")]
                {
                    let src =
                        unsafe { std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), n * 24) };
                    w.out.extend_from_slice(src);
                }
                #[cfg(not(target_endian = "little"))]
                for p in verts {
                    p[0].push_le(&mut w.out);
                    p[1].push_le(&mut w.out);
                    p[2].push_le(&mut w.out);
                }
            } else {
                par_format_into(&mut w.out, n, 4096, 8, |buf, range| {
                    for i in range {
                        push_usize(buf, i + 1);
                        buf.push(b'\n');
                    }
                });
                par_format_into(&mut w.out, n, 2048, 44, |buf, range| {
                    for p in &verts[range] {
                        push_xyz(buf, p);
                        buf.push(b'\n');
                    }
                });
            }
        }
        Ok(())
    })?;

    let first = usize::from(ne > 0);
    if fast_tris {
        let tris = m.triangles();
        w.section("Elements", |w| {
            let n_blocks = usize::from(ne > 0);
            w.sizes(&[n_blocks, ne, first, ne]);
            w.newline();
            if ne > 0 {
                w.ints(&[2, 1, 2])?;
                w.size(ne);
                w.newline();
                if w.binary {
                    let start = w.out.len();
                    w.out.resize(start + ne * 32, 0);
                    let dst = &mut w.out[start..];
                    for (e, (slot, &[a, b, c])) in dst.chunks_exact_mut(32).zip(tris).enumerate() {
                        slot[0..8].copy_from_slice(&((e + 1) as u64).to_le_bytes());
                        slot[8..16].copy_from_slice(&((a as u64) + 1).to_le_bytes());
                        slot[16..24].copy_from_slice(&((b as u64) + 1).to_le_bytes());
                        slot[24..32].copy_from_slice(&((c as u64) + 1).to_le_bytes());
                    }
                } else {
                    par_format_into(&mut w.out, ne, 4096, 28, |buf, range| {
                        for e in range {
                            let [a, b, c] = tris[e];
                            push_usize(buf, e + 1);
                            buf.push(b' ');
                            push_usize(buf, a as usize + 1);
                            buf.push(b' ');
                            push_usize(buf, b as usize + 1);
                            buf.push(b' ');
                            push_usize(buf, c as usize + 1);
                            buf.push(b'\n');
                        }
                    });
                }
            }
            Ok(())
        })?;
    } else {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for e in 0..elements.len() {
            match runs.last_mut() {
                Some(r) if entity[r.0] == entity[e] && elements[r.0].2 == elements[e].2 => {
                    r.1 = e + 1;
                }
                _ => runs.push((e, e + 1)),
            }
        }
        w.section("Elements", |w| {
            w.sizes(&[runs.len(), ne, first, ne]);
            w.newline();
            for &(start, stop) in &runs {
                let kind = if elements[start].2 == 4 { 3 } else { 2 };
                w.ints(&[2, entity[start], kind])?;
                w.size(stop - start);
                w.newline();
                if w.binary {
                    let stride = (1 + elements[start].2 as usize) * 8;
                    w.out.reserve((stop - start) * stride);
                    for (e, &(_, ids, len)) in elements[start..stop].iter().enumerate() {
                        ((start + e + 1) as u64).push_le(&mut w.out);
                        for &v in &ids[..len as usize] {
                            ((v as u64) + 1).push_le(&mut w.out);
                        }
                    }
                } else {
                    for (e, &(_, ids, len)) in elements[start..stop].iter().enumerate() {
                        push_usize(&mut w.out, start + e + 1);
                        for &v in &ids[..len as usize] {
                            w.out.push(b' ');
                            push_usize(&mut w.out, v as usize + 1);
                        }
                        w.out.push(b'\n');
                    }
                }
            }
            Ok(())
        })?;
    }

    for (name, col) in &node_data {
        w.data_nodes(name, col, n)?;
    }
    if !face_data.is_empty() {
        if fast_tris {
            for (name, col) in &face_data {
                let count = col.count_valid(ne);
                w.section("ElementData", |w| {
                    let _ = write!(w.out, "1\n\"{name}\"\n1\n0.0\n3\n0\n1\n{count}\n");
                    if w.binary {
                        w.out.reserve(count * 12);
                        for i in 0..ne {
                            if let Some(v) = col.get(i) {
                                w.int(i + 1)?;
                                v.push_le(&mut w.out);
                            }
                        }
                    } else {
                        w.out.reserve(count * 24);
                        for i in 0..ne {
                            if let Some(v) = col.get(i) {
                                w.int(i + 1)?;
                                push_f64(&mut w.out, v);
                                w.out.push(b'\n');
                            }
                        }
                    }
                    Ok(())
                })?;
            }
        } else {
            for (name, col) in &face_data {
                w.data_elems(name, col, &elements)?;
            }
        }
    }
    Ok(w.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_and_triangle() -> Mesh {
        Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [1.5, 1.0, 1e-7],
                [0.0, 1.0, 0.0],
                [3.0, 0.5, -2.0],
            ],
            vec![[0, 1, 2], [0, 2, 3], [1, 4, 2]],
        )
        .unwrap()
        .with_face_column("polygon", Column::i64(vec![0, 0, 1]))
        .unwrap()
        .with_face_column(
            "physical",
            Column::utf8(vec![
                "lid \"top\"".into(),
                "lid \"top\"".into(),
                String::new(),
            ])
            .with_valid(vec![true, true, false])
            .unwrap(),
        )
        .unwrap()
        .with_face_column("w", Column::f64(vec![2.5, 2.5, f64::NAN]))
        .unwrap()
        .with_vertex_column(
            "grade",
            Column::f64(vec![0.25, 0.0, 2.0, -1.0, 7.0])
                .with_valid(vec![true, false, true, true, true])
                .unwrap(),
        )
        .unwrap()
    }

    fn data(m: Mesh) -> Data {
        Data {
            mesh: Some(m),
            ..Data::default()
        }
    }

    fn opts(ascii: bool) -> WriteOptions {
        WriteOptions {
            ascii,
            ..WriteOptions::default()
        }
    }

    #[test]
    fn ascii_and_binary_round_trip_groups_quads_and_data() {
        let m = quad_and_triangle();
        for ascii in [true, false] {
            let back = read(&write(&data(m.clone()), &opts(ascii)).unwrap()).unwrap();
            assert!(back.warnings.is_empty(), "{:?}", back.warnings);
            let b = back.mesh.unwrap();
            assert_eq!(b.vertices(), m.vertices());
            assert_eq!(b.triangles(), m.triangles());
            let (got, want) = (b.face_attributes(), m.face_attributes());
            assert_eq!(got.names(), ["physical", "w", "polygon"]);
            assert_eq!(got.column("physical"), want.column("physical"));
            assert_eq!(got.column("w"), want.column("w"));
            assert_eq!(got.column("polygon"), want.column("polygon"));
            assert_eq!(b.vertex_attributes(), m.vertex_attributes());
        }
    }

    #[test]
    fn integer_and_bool_columns_read_back_as_floats_and_text_is_refused() {
        let m = Mesh::new(
            vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0, 1, 2]],
        )
        .unwrap()
        .with_face_column("domain", Column::i64(vec![7]))
        .unwrap()
        .with_vertex_column("ok", Column::bool(vec![true, false, true]))
        .unwrap();
        let b = read(&write(&data(m.clone()), &opts(false)).unwrap())
            .unwrap()
            .mesh
            .unwrap();
        let domain = &b.face_attributes().column("domain").unwrap().data;
        assert_eq!(*domain, ColumnData::Float64(vec![7.0]));
        let ok = &b.vertex_attributes().column("ok").unwrap().data;
        assert_eq!(*ok, ColumnData::Float64(vec![1.0, 0.0, 1.0]));
        let text = m
            .with_face_column("rock", Column::utf8(vec!["ox".into()]))
            .unwrap();
        let e = write(&data(text.clone()), &opts(false)).unwrap_err();
        assert!(matches!(e, Error::Unsupported(_)), "{e}");
        let skip = WriteOptions {
            skip_unsupported_columns: true,
            ..WriteOptions::default()
        };
        let b = read(&write(&data(text), &skip).unwrap())
            .unwrap()
            .mesh
            .unwrap();
        assert!(b.face_attributes().column("rock").is_none());
    }

    #[test]
    fn version_2_ascii_with_quads_lines_points_and_vector_data() {
        let text = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n\
            $PhysicalNames\n1\n2 7 \"top\"\n$EndPhysicalNames\n\
            $Nodes\n4\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n$EndNodes\n\
            $Elements\n4\n1 1 2 0 1 1 2\n2 3 2 7 1 1 2 3 4\n3 15 1 0 4\n5 2 2 9 1 2 3 4\n$EndElements\n\
            $ElementData\n1\n\"v\"\n1\n0.5\n3\n0\n2\n1\n2 1.5 -2\n$EndElementData\n\
            $Comments\nanything\n$EndComments\n";
        let d = read(text.as_bytes()).unwrap();
        assert_eq!(
            d.warnings,
            ["skipped 1 point, 1 line elements; the mesh holds triangles and quadrangles"]
        );
        let m = d.mesh.unwrap();
        assert_eq!(m.triangles(), &[[0, 1, 2], [0, 2, 3], [1, 2, 3]]);
        let p = m.face_attributes().column("physical").unwrap();
        let want = vec!["top".to_string(), "top".into(), "9".into()];
        assert_eq!(p.data, ColumnData::Utf8(want));
        let v1 = m.face_attributes().column("v_1").unwrap();
        assert_eq!(v1.data, ColumnData::Float64(vec![-2.0, -2.0, f64::NAN]));
        assert_eq!(v1.valid, Some(vec![true, true, false]));
        let bad = text.replace("1 2 3 4\n$EndElements", "1 2 3 9\n$EndElements");
        let e = read(bad.as_bytes()).unwrap_err().to_string();
        assert!(e.contains("element 5 uses unknown node 9"), "{e}");
        for components in ["0", "10"] {
            let data = text.replace("3\n0\n2\n1\n", &format!("3\n0\n{components}\n1\n"));
            let e = read(data.as_bytes()).unwrap_err().to_string();
            assert!(e.contains("from 1 to 9"), "{e}");
        }
    }

    #[test]
    fn version_2_binary_reads_like_its_ascii_twin() {
        let mut b = b"$MeshFormat\n2.2 1 8\n".to_vec();
        b.extend(1i32.to_le_bytes());
        b.extend(b"\n$EndMeshFormat\n$Nodes\n4\n");
        let nodes = [
            (10i32, [0.0, 0.0, 0.0]),
            (20, [1.0, 0.0, 0.0]),
            (30, [1.0, 1.0, 0.0]),
            (40, [0.0, 1.0, 0.0]),
        ];
        for (tag, p) in nodes {
            b.extend(tag.to_le_bytes());
            p.iter().for_each(|x: &f64| b.extend(x.to_le_bytes()));
        }
        b.extend(b"\n$EndNodes\n$Elements\n3\n");
        let groups: [(i32, &[&[i32]]); 2] = [
            (2, &[&[1, 5, 1, 10, 20, 30], &[2, 0, 1, 10, 30, 40]]),
            (3, &[&[3, 6, 2, 10, 20, 30, 40]]),
        ];
        for (kind, elements) in groups {
            for v in [kind, elements.len() as i32, 2] {
                b.extend(v.to_le_bytes());
            }
            for e in elements {
                e.iter().for_each(|v| b.extend(v.to_le_bytes()));
            }
        }
        b.extend(b"\n$EndElements\n");
        let ascii = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n\
            $Nodes\n4\n10 0 0 0\n20 1 0 0\n30 1 1 0\n40 0 1 0\n$EndNodes\n\
            $Elements\n3\n1 2 2 5 1 10 20 30\n2 2 2 0 1 10 30 40\n3 3 2 6 2 10 20 30 40\n$EndElements\n";
        let d = read(&b).unwrap();
        assert_eq!(d, read(ascii.as_bytes()).unwrap());
        let m = d.mesh.unwrap();
        assert_eq!(m.n_faces(), 4);
        let p = m.face_attributes().column("physical").unwrap();
        assert_eq!(p.valid, Some(vec![true, false, true, true]));
    }

    #[test]
    fn version_4_1_entities_carry_physical_groups() {
        let text = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n\
            $PhysicalNames\n1\n2 3 \"pit floor\"\n$EndPhysicalNames\n\
            $Entities\n1 0 1 0\n1 0 0 0 1 4\n2 0 0 0 1 1 0 1 -3 0\n$EndEntities\n\
            $Nodes\n2 4 1 4\n0 1 0 1\n4\n0 1 0\n2 2 1 3\n1\n2\n3\n\
            0 0 0 0.1 0.1\n1 0 0 0.9 0.1\n1 1 0 0.9 0.9\n$EndNodes\n\
            $Elements\n2 2 1 2\n0 1 15 1\n1 4\n2 2 2 1\n2 1 2 4\n$EndElements\n\
            $NodeData\n1\n\"t\"\n1\n0.0\n3\n0\n1\n2\n4 -1\n2 3.5\n$EndNodeData\n";
        let d = read(text.as_bytes()).unwrap();
        assert_eq!(d.warnings.len(), 1, "{:?}", d.warnings);
        let m = d.mesh.unwrap();
        assert_eq!(m.vertices()[0], [0.0, 1.0, 0.0]);
        assert_eq!(m.triangles(), &[[1, 2, 0]]);
        let p = &m.face_attributes().column("physical").unwrap().data;
        assert_eq!(*p, ColumnData::Utf8(vec!["pit floor".into()]));
        let t = m.vertex_attributes().column("t").unwrap();
        assert_eq!(t.valid, Some(vec![true, false, true, false]));
    }

    #[test]
    fn unsupported_versions_and_damaged_files_error() {
        let e = read(b"$MeshFormat\n4.0 0 8\n$EndMeshFormat\n").unwrap_err();
        assert!(
            matches!(e, Error::Unsupported(ref m) if m.contains("4.0")),
            "{e}"
        );
        assert!(matches!(read(b"garbage"), Err(Error::Format { .. })));
        assert!(matches!(read(b""), Err(Error::Format { .. })));
        let cut = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n3\n1 0 0 0\n2 1 0";
        let e = read(cut.as_bytes()).unwrap_err().to_string();
        assert_eq!(e, "line 7: file ends before z");
        let full = write(&data(quad_and_triangle()), &opts(false)).unwrap();
        for at in [10, full.len() / 2, full.len() - 3] {
            assert!(read(&full[..at]).is_err(), "cut at {at}");
        }
    }

    #[test]
    fn an_empty_mesh_and_a_mesh_without_faces_round_trip() {
        let lone = Mesh::new(vec![[1.0, 2.0, 3.0]], vec![]).unwrap();
        for m in [Mesh::empty(), lone] {
            for ascii in [true, false] {
                let back = read(&write(&data(m.clone()), &opts(ascii)).unwrap()).unwrap();
                assert_eq!(back.mesh.unwrap(), m);
            }
        }
    }
}
