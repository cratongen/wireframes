//! Gmsh MSH. Reads 4.1 and 2.x, ASCII and little-endian binary; writes 4.1.

use std::collections::HashMap;
use std::io::Write;

use wireframes_core::{Column, ColumnData, Error, Mesh, Result, Table};

use crate::common::polygon_groups;
use crate::obj::push_f64;
use crate::ply::F64_EXACT_INT;
use crate::{Data, WriteOptions};

/// Nodes of each Gmsh element type up to fourth order; type 0 does not exist.
const NODES: [usize; 32] = [
    0, 2, 3, 4, 4, 8, 6, 5, 3, 6, 9, 10, 27, 18, 14, 1, 8, 20, 15, 13, 9, 10, 12, 15, 15, 21, 4, 5,
    6, 20, 35, 56,
];

/// Corner nodes of a surface element type; high-order elements list their
/// corners first.
fn corners(kind: i64) -> Option<usize> {
    match kind {
        2 | 9 | 20..=25 => Some(3),
        3 | 10 | 16 => Some(4),
        _ => None,
    }
}

fn dimension(kind: i64) -> usize {
    match kind {
        15 => 0,
        1 | 8 | 26..=28 => 1,
        k if corners(k).is_some() => 2,
        _ => 3,
    }
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
    binary: bool,
}

impl<'a> Cursor<'a> {
    fn fail(&self, message: impl Into<String>) -> Error {
        if self.binary {
            Error::format(format!("byte {}: {}", self.at, message.into()))
        } else {
            let line = self.b[..self.at].iter().filter(|&&c| c == b'\n').count() as u64 + 1;
            Error::format_at(line, message)
        }
    }

    fn skip_space(&mut self) {
        while self.b.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
    }

    /// The next non-blank line, trimmed.
    fn line(&mut self) -> Option<&'a [u8]> {
        self.skip_space();
        if self.at == self.b.len() {
            return None;
        }
        Some(self.rest_of_line())
    }

    fn rest_of_line(&mut self) -> &'a [u8] {
        let start = self.at;
        while self.b.get(self.at).is_some_and(|&c| c != b'\n') {
            self.at += 1;
        }
        let rest = self.b[start..self.at].trim_ascii();
        self.at = (self.at + 1).min(self.b.len());
        rest
    }

    /// A whitespace-separated text token, in both ASCII and binary files.
    fn text<T: std::str::FromStr>(&mut self, what: &str) -> Result<T> {
        self.skip_space();
        let start = self.at;
        while self
            .b
            .get(self.at)
            .is_some_and(|c| !c.is_ascii_whitespace())
        {
            self.at += 1;
        }
        if start == self.at {
            return Err(self.fail(format!("file ends before {what}")));
        }
        let tok = &self.b[start..self.at];
        std::str::from_utf8(tok)
            .ok()
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| {
                self.fail(format!(
                    "expected {what}, found {:?}",
                    String::from_utf8_lossy(tok)
                ))
            })
    }

    fn take<const N: usize>(&mut self, what: &str) -> Result<[u8; N]> {
        let Some(b) = self.b.get(self.at..self.at + N) else {
            return Err(self.fail(format!("file ends before {what}")));
        };
        self.at += N;
        Ok(b.try_into().expect("N bytes"))
    }

    /// An 8-byte unsigned size in binary files.
    fn size(&mut self, what: &str) -> Result<u64> {
        if self.binary {
            Ok(u64::from_le_bytes(self.take(what)?))
        } else {
            self.text(what)
        }
    }

    /// A 4-byte signed int in binary files.
    fn int(&mut self, what: &str) -> Result<i64> {
        if self.binary {
            Ok(i32::from_le_bytes(self.take(what)?).into())
        } else {
            self.text(what)
        }
    }

    fn double(&mut self, what: &str) -> Result<f64> {
        if self.binary {
            Ok(f64::from_le_bytes(self.take(what)?))
        } else {
            self.text(what)
        }
    }

    fn count(&mut self, what: &str) -> Result<usize> {
        let n = self.size(what)?;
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
}

/// Reads one data section; `row(tag)` is the row a tag's values go to.
fn read_data(
    c: &mut Cursor,
    fields: &mut Fields,
    rows: usize,
    row: impl Fn(u64) -> Option<usize>,
) -> Result<()> {
    let strings: usize = c.text("the number of string tags")?;
    let mut name = "data".to_string();
    for k in 0..strings {
        let line = c
            .line()
            .ok_or_else(|| c.fail("file ends before a string tag"))?;
        if k == 0 {
            name = unquote(line);
        }
    }
    let reals: usize = c.text("the number of real tags")?;
    for _ in 0..reals {
        c.text::<f64>("a real tag")?;
    }
    let ints: usize = c.text("the number of integer tags")?;
    let ints = (0..ints)
        .map(|_| c.text::<i64>("an integer tag"))
        .collect::<Result<Vec<_>>>()?;
    let components = ints.get(1).copied().unwrap_or(1);
    let count = ints.get(2).copied().unwrap_or(0);
    if !(1..=9).contains(&components) {
        return Err(Error::Unsupported(format!(
            "msh data {name:?} has {components} components; from 1 to 9 are read"
        )));
    }
    let count =
        usize::try_from(count).map_err(|_| c.fail(format!("data {name:?} has {count} values")))?;
    if c.binary {
        c.rest_of_line();
    }
    let components = components as usize;
    let mut values = vec![(vec![f64::NAN; rows], vec![false; rows]); components];
    for _ in 0..count {
        let tag = c.int("a data tag")?;
        let at = u64::try_from(tag)
            .ok()
            .and_then(&row)
            .ok_or_else(|| c.fail(format!("data {name:?} names unknown tag {tag}")))?;
        for (v, ok) in &mut values {
            v[at] = c.double("a data value")?;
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
    String::from_utf8_lossy(inner).into_owned()
}

#[derive(Default)]
struct Faces {
    tris: Vec<[u32; 3]>,
    /// Source element of each triangle, as an index into `physical`.
    element: Vec<u32>,
    wide: bool,
    /// Physical tag of each element.
    physical: Vec<Option<i64>>,
    /// Element tag to element index.
    tags: HashMap<u64, u32>,
    /// Elements skipped by dimension.
    skipped: [usize; 4],
}

impl Faces {
    fn push(&mut self, c: &Cursor, tag: u64, ids: &[u32], physical: Option<i64>) -> Result<()> {
        let e = self.physical.len() as u32;
        if self.tags.insert(tag, e).is_some() {
            return Err(c.fail(format!("element tag {tag} appears twice")));
        }
        for k in 1..ids.len() - 1 {
            self.tris.push([ids[0], ids[k], ids[k + 1]]);
            self.element.push(e);
        }
        self.wide |= ids.len() > 3;
        self.physical.push(physical);
        Ok(())
    }
}

struct Nodes {
    points: Vec<[f64; 3]>,
    index: HashMap<u64, u32>,
}

impl Nodes {
    fn push(&mut self, c: &Cursor, tag: u64, p: [f64; 3]) -> Result<()> {
        if p.iter().any(|x| !x.is_finite()) {
            return Err(c.fail(format!("node {tag} has a coordinate that is not finite")));
        }
        if self.index.insert(tag, self.points.len() as u32).is_some() {
            return Err(c.fail(format!("node tag {tag} appears twice")));
        }
        self.points.push(p);
        Ok(())
    }

    fn get(&self, c: &Cursor, element: u64, tag: u64) -> Result<u32> {
        self.index
            .get(&tag)
            .copied()
            .ok_or_else(|| c.fail(format!("element {element} uses unknown node {tag}")))
    }
}

/// Keeps a surface element and counts any other.
fn element(
    c: &Cursor,
    nodes: &Nodes,
    faces: &mut Faces,
    kind: i64,
    tag: u64,
    node_tags: &[u64],
    physical: Option<i64>,
) -> Result<()> {
    match corners(kind) {
        Some(n) => {
            let ids = node_tags[..n]
                .iter()
                .map(|&t| nodes.get(c, tag, t))
                .collect::<Result<Vec<_>>>()?;
            faces.push(c, tag, &ids, physical)
        }
        None => {
            faces.skipped[dimension(kind)] += 1;
            Ok(())
        }
    }
}

fn node_count(c: &Cursor, kind: i64) -> Result<usize> {
    usize::try_from(kind)
        .ok()
        .and_then(|k| NODES.get(k).copied())
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            let at = c.fail(format!("element type {kind}"));
            Error::Unsupported(format!(
                "{at} is not read; wireframes reads gmsh element types 1 to 31"
            ))
        })
}

fn node_tag(c: &Cursor, t: i64) -> Result<u64> {
    u64::try_from(t).map_err(|_| c.fail(format!("tag {t} is negative")))
}

/// Reads `$Elements` of a 2.x file.
fn elements_v2(c: &mut Cursor, nodes: &Nodes, faces: &mut Faces) -> Result<()> {
    let n: usize = c.text("the number of elements")?;
    if c.binary {
        c.rest_of_line();
    }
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
            let tag = c.int("an element tag")?;
            let tag = node_tag(c, tag)?;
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
            let node_tags = (0..node_count(c, kind)?)
                .map(|_| {
                    let t = c.int("a node tag")?;
                    node_tag(c, t)
                })
                .collect::<Result<Vec<_>>>()?;
            element(c, nodes, faces, kind, tag, &node_tags, physical)?;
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
        b: bytes,
        at: 0,
        binary: false,
    };
    let mut v4: Option<bool> = None;
    let mut names: HashMap<(i64, i64), String> = HashMap::new();
    let mut entity_physical: HashMap<(i64, i64), i64> = HashMap::new();
    let mut several_groups = 0usize;
    let mut nodes = Nodes {
        points: Vec::new(),
        index: HashMap::new(),
    };
    let mut faces = Faces::default();
    let (mut node_fields, mut face_fields) = (Fields::default(), Fields::default());
    let mut warnings = Vec::new();
    while let Some(marker) = c.line() {
        let Some(section) = marker.strip_prefix(b"$") else {
            return Err(c.fail(format!(
                "expected a $section, found {:?}",
                String::from_utf8_lossy(&marker[..marker.len().min(40)])
            )));
        };
        let section = String::from_utf8_lossy(section).into_owned();
        if v4.is_none() && section != "MeshFormat" {
            return Err(c.fail("a msh file starts with $MeshFormat"));
        }
        match section.as_str() {
            "MeshFormat" => {
                let version: String = c.text("the format version")?;
                let file_type: u8 = c.text("the file type")?;
                let size: usize = c.text("the data size")?;
                v4 = Some(match version.as_str() {
                    "4.1" => true,
                    v if v.starts_with("2.") => false,
                    v => {
                        return Err(Error::Unsupported(format!(
                            "msh version {v} is not read; save it as version 4.1 or 2.2"
                        )));
                    }
                });
                if file_type == 1 {
                    c.rest_of_line();
                    if size != 8 {
                        return Err(Error::Unsupported(format!(
                            "binary msh with {size}-byte sizes is not read; only 8 is"
                        )));
                    }
                    if i32::from_le_bytes(c.take::<4>("the endianness check")?) != 1 {
                        return Err(Error::Unsupported(
                            "big-endian binary msh is not read".into(),
                        ));
                    }
                    c.binary = true;
                }
            }
            "PhysicalNames" => {
                let n: usize = c.text("the number of physical names")?;
                for _ in 0..n {
                    let dim: i64 = c.text("a physical dimension")?;
                    let tag: i64 = c.text("a physical tag")?;
                    names.insert((dim, tag), unquote(c.rest_of_line()));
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
                            c.double("an entity bounding box")?;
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
                for _ in 0..3 {
                    c.size("a node count")?;
                }
                for _ in 0..blocks {
                    let dim = c.int("an entity dimension")?;
                    c.int("an entity tag")?;
                    let parametric = c.int("the parametric flag")?;
                    let n = c.count("the number of nodes in a block")?;
                    let mut tags = Vec::with_capacity(n.min(bytes.len()));
                    for _ in 0..n {
                        tags.push(c.size("a node tag")?);
                    }
                    for tag in tags {
                        let p = [c.double("x")?, c.double("y")?, c.double("z")?];
                        if parametric == 1 {
                            for _ in 0..dim.clamp(0, 3) {
                                c.double("a parametric coordinate")?;
                            }
                        }
                        nodes.push(&c, tag, p)?;
                    }
                }
            }
            "Nodes" => {
                let n: usize = c.text("the number of nodes")?;
                if c.binary {
                    c.rest_of_line();
                }
                for _ in 0..n {
                    let tag = c.int("a node tag")?;
                    let tag = node_tag(&c, tag)?;
                    let p = [c.double("x")?, c.double("y")?, c.double("z")?];
                    nodes.push(&c, tag, p)?;
                }
            }
            "Elements" if v4 == Some(true) => {
                let blocks = c.count("the number of element blocks")?;
                for _ in 0..3 {
                    c.size("an element count")?;
                }
                for _ in 0..blocks {
                    let dim = c.int("an entity dimension")?;
                    let entity = c.int("an entity tag")?;
                    let kind = c.int("an element type")?;
                    let n = c.count("the number of elements in a block")?;
                    let mut node_tags = vec![0; node_count(&c, kind)?];
                    let physical = entity_physical.get(&(dim, entity)).copied();
                    for _ in 0..n {
                        let tag = c.size("an element tag")?;
                        for t in node_tags.iter_mut() {
                            *t = c.size("a node tag")?;
                        }
                        element(&c, &nodes, &mut faces, kind, tag, &node_tags, physical)?;
                    }
                }
            }
            "Elements" => elements_v2(&mut c, &nodes, &mut faces)?,
            "NodeData" => {
                let index = &nodes.index;
                read_data(&mut c, &mut node_fields, nodes.points.len(), |t| {
                    index.get(&t).map(|&i| i as usize)
                })?;
            }
            "ElementData" => {
                let tags = &faces.tags;
                read_data(&mut c, &mut face_fields, faces.physical.len(), |t| {
                    tags.get(&t).map(|&i| i as usize)
                })?;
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
        .iter()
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
    let element = &faces.element;
    let per_face = |v: &[bool]| element.iter().map(|&e| v[e as usize]).collect::<Vec<_>>();
    let mut ft = Table::new(faces.tris.len());
    if faces.physical.iter().any(Option::is_some) {
        let group: Vec<String> = faces
            .physical
            .iter()
            .map(|p| {
                p.map_or(String::new(), |p| {
                    names.get(&(2, p)).cloned().unwrap_or_else(|| p.to_string())
                })
            })
            .collect();
        let named: Vec<bool> = faces.physical.iter().map(Option::is_some).collect();
        let values = element.iter().map(|&e| group[e as usize].clone()).collect();
        ft = ft.with_column(
            "physical",
            Column::utf8(values).with_valid(per_face(&named))?,
        )?;
    }
    for (name, values, valid) in face_fields.columns {
        if name == "physical" || name == "polygon" {
            warnings.push(format!(
                "skipped element data {name:?}, which would replace the face column of that name"
            ));
            continue;
        }
        let values = element.iter().map(|&e| values[e as usize]).collect();
        ft = ft.with_column(&name, Column::f64(values).with_valid(per_face(&valid))?)?;
    }
    if faces.wide {
        let polygon = element.iter().map(|&e| i64::from(e)).collect();
        ft = ft.with_column("polygon", Column::i64(polygon))?;
    }
    let mut vt = Table::new(nodes.points.len());
    for (name, values, valid) in node_fields.columns {
        vt = vt.with_column(&name, Column::f64(values).with_valid(valid)?)?;
    }
    let mesh = Mesh::new(nodes.points, faces.tris)?.with_attributes(vt, ft)?;
    Ok(Data {
        mesh: Some(mesh),
        warnings,
        ..Data::default()
    })
}

struct Writer {
    out: Vec<u8>,
    binary: bool,
}

impl Writer {
    fn text(&mut self, s: &str) {
        self.out.extend_from_slice(s.as_bytes());
    }

    fn size(&mut self, v: usize) -> Result<()> {
        if self.binary {
            self.out.extend((v as u64).to_le_bytes());
        } else {
            write!(self.out, "{v} ")?;
        }
        Ok(())
    }

    fn int(&mut self, v: usize) -> Result<()> {
        let i = i32::try_from(v)
            .map_err(|_| Error::Unsupported(format!("msh stores {v} as a 32-bit int")))?;
        if self.binary {
            self.out.extend(i.to_le_bytes());
        } else {
            write!(self.out, "{i} ")?;
        }
        Ok(())
    }

    fn double(&mut self, v: f64) -> Result<()> {
        if self.binary {
            self.out.extend(v.to_le_bytes());
        } else {
            push_f64(&mut self.out, v)?;
            self.out.push(b' ');
        }
        Ok(())
    }

    fn newline(&mut self) {
        if !self.binary {
            if self.out.last() == Some(&b' ') {
                self.out.pop();
            }
            self.out.push(b'\n');
        }
    }

    fn end(&mut self, section: &str) {
        if self.binary {
            self.out.push(b'\n');
        }
        self.text(&format!("$End{section}\n"));
    }

    fn data(&mut self, section: &str, name: &str, values: &[Option<f64>]) -> Result<()> {
        let count = values.iter().flatten().count();
        self.text(&format!(
            "${section}\n1\n\"{name}\"\n1\n0.0\n3\n0\n1\n{count}\n"
        ));
        for (i, v) in values.iter().enumerate() {
            if let Some(v) = v {
                self.int(i + 1)?;
                self.double(*v)?;
                self.newline();
            }
        }
        self.end(section);
        Ok(())
    }
}

/// A name that reads back unchanged from a quoted string tag.
fn storable_name(name: &str) -> bool {
    !name.contains(['\n', '\r'])
}

/// The values of a numeric column as MSH data; None when MSH cannot store it.
fn data_values(c: &Column) -> Option<Vec<Option<f64>>> {
    let values: Vec<f64> = match &c.data {
        ColumnData::Float64(v) => v.clone(),
        ColumnData::Int64(v) => {
            let exact = |i: usize| !c.is_valid(i) || v[i].unsigned_abs() <= F64_EXACT_INT as u64;
            if !(0..v.len()).all(exact) {
                return None;
            }
            v.iter().map(|&x| x as f64).collect()
        }
        ColumnData::Bool(v) => v.iter().map(|&b| f64::from(u8::from(b))).collect(),
        ColumnData::Utf8(_) => return None,
    };
    Some(
        (0..values.len())
            .map(|i| c.is_valid(i).then_some(values[i]))
            .collect(),
    )
}

fn unsupported(kind: &str, name: &str, why: &str, opts: &WriteOptions) -> Result<()> {
    if opts.skip_unsupported_columns {
        Ok(())
    } else {
        Err(Error::Unsupported(format!(
            "msh cannot store {kind} column {name:?} ({why}); set skip_unsupported_columns to drop it"
        )))
    }
}

/// Columns of `t` that MSH stores as data, checked before anything is written.
fn data_columns(
    t: &Table,
    kind: &str,
    reserved: &[&str],
    opts: &WriteOptions,
) -> Result<Vec<(String, Vec<Option<f64>>)>> {
    let mut out = Vec::new();
    for (name, c) in t.names().iter().zip(t.columns()) {
        if reserved.contains(&name.as_str()) {
            continue;
        }
        if !storable_name(name) {
            unsupported(kind, name, "its name has a line break", opts)?;
            continue;
        }
        match data_values(c) {
            Some(v) => out.push((name.clone(), v)),
            None => unsupported(kind, name, "msh data are numbers within 2^53", opts)?,
        }
    }
    Ok(out)
}

/// MSH 4.1, binary unless `opts.ascii`. Each value of the face column
/// `physical` is a named physical group with a surface entity of its own;
/// faces without one share an entity with no group. Polygons of four corners
/// are quadrangles, longer ones their triangles. Numeric vertex and face
/// columns are node and element data, nulls left out.
pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    if data.polylines.is_some() || data.points.is_some() || data.grid.is_some() {
        return Err(Error::Unsupported(
            "msh stores only a mesh, not polylines, points or a grid".into(),
        ));
    }
    let empty = Mesh::empty();
    let m = data.mesh.as_ref().unwrap_or(&empty);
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

    let tris = m.triangles();
    // (first face, corners) of each element, in face order.
    let mut elements: Vec<(usize, Vec<u32>)> = Vec::with_capacity(tris.len());
    for g in polygon_groups(m)? {
        if g.len() == 2 {
            let (a, b) = (tris[g.start], tris[g.start + 1]);
            elements.push((g.start, vec![a[0], a[1], a[2], b[2]]));
        } else {
            elements.extend(g.map(|f| (f, tris[f].to_vec())));
        }
    }
    let mut names: Vec<&str> = Vec::new();
    let mut entity: Vec<usize> = Vec::with_capacity(elements.len());
    for (f, _) in &elements {
        entity.push(match physical {
            Some((v, c)) if c.is_valid(*f) => match names.iter().position(|n| *n == v[*f]) {
                Some(i) => i + 1,
                None => {
                    names.push(&v[*f]);
                    names.len()
                }
            },
            _ => 0,
        });
    }
    let unnamed = names.len() + 1;
    let surfaces = if entity.is_empty() || entity.contains(&0) {
        unnamed
    } else {
        names.len()
    };
    for e in entity.iter_mut().filter(|e| **e == 0) {
        *e = unnamed;
    }

    let mut w = Writer {
        out: Vec::with_capacity(m.n_vertices() * 32 + elements.len() * 40 + 256),
        binary: false,
    };
    w.text(&format!("$MeshFormat\n4.1 {} 8\n", u8::from(!opts.ascii)));
    if !opts.ascii {
        w.out.extend(1i32.to_le_bytes());
        w.binary = true;
    }
    w.end("MeshFormat");
    if !names.is_empty() {
        w.text(&format!("$PhysicalNames\n{}\n", names.len()));
        for (i, name) in names.iter().enumerate() {
            w.text(&format!("2 {} \"{name}\"\n", i + 1));
        }
        w.text("$EndPhysicalNames\n");
    }
    let bounds = m.bounds().map_or([0.0; 6], |b| {
        [b.min[0], b.min[1], b.min[2], b.max[0], b.max[1], b.max[2]]
    });
    w.text("$Entities\n");
    for v in [0, 0, surfaces, 0] {
        w.size(v)?;
    }
    w.newline();
    for tag in 1..=surfaces {
        w.int(tag)?;
        for x in bounds {
            w.double(x)?;
        }
        let named = usize::from(tag <= names.len());
        w.size(named)?;
        if named == 1 {
            w.int(tag)?;
        }
        w.size(0)?;
        w.newline();
    }
    w.end("Entities");

    let n = m.n_vertices();
    let blocks = usize::from(n > 0);
    w.text("$Nodes\n");
    for v in [blocks, n, blocks, n] {
        w.size(v)?;
    }
    w.newline();
    if n > 0 {
        for v in [2, 1, 0] {
            w.int(v)?;
        }
        w.size(n)?;
        w.newline();
        for i in 1..=n {
            w.size(i)?;
            w.newline();
        }
        for p in m.vertices() {
            for &x in p {
                w.double(x)?;
            }
            w.newline();
        }
    }
    w.end("Nodes");

    let mut runs: Vec<(usize, usize)> = Vec::new();
    for e in 0..elements.len() {
        match runs.last_mut() {
            Some(r) if entity[r.0] == entity[e] && elements[r.0].1.len() == elements[e].1.len() => {
                r.1 = e + 1;
            }
            _ => runs.push((e, e + 1)),
        }
    }
    let ne = elements.len();
    let first = usize::from(ne > 0);
    w.text("$Elements\n");
    for v in [runs.len(), ne, first, ne] {
        w.size(v)?;
    }
    w.newline();
    for (start, stop) in runs {
        let kind = if elements[start].1.len() == 4 { 3 } else { 2 };
        for v in [2, entity[start], kind] {
            w.int(v)?;
        }
        w.size(stop - start)?;
        w.newline();
        for e in start..stop {
            w.size(e + 1)?;
            for &v in &elements[e].1 {
                w.size(v as usize + 1)?;
            }
            w.newline();
        }
    }
    w.end("Elements");
    for (name, values) in &node_data {
        w.data("NodeData", name, values)?;
    }
    for (name, values) in &face_data {
        let per_element: Vec<Option<f64>> = elements.iter().map(|(f, _)| values[*f]).collect();
        w.data("ElementData", name, &per_element)?;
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
