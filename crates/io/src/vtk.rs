//! VTK legacy files, plus the cell and array model that `vtu` shares.

use std::fmt::Write as _;
use std::io::Write as _;

use wireframes_core::{Column, ColumnData, Error, Mesh, PointSet, Polylines, Result, Table};

use crate::common::{
    FromBytes, PolygonFan, Scanner, Ty, compact_mesh_vertices, decode_slice, f64_to_i64, fmt_at,
    fmt_err, fmt_f64, lossy, percent_decode, polygons, strip_ring, unsup,
};
use crate::{Data, UnstructuredGrid, WriteOptions};

pub(crate) struct Cells {
    /// `cells + 1` long, starting at 0.
    pub offsets: Vec<i64>,
    pub conn: Vec<i64>,
}

impl Cells {
    pub(crate) fn new() -> Cells {
        Cells {
            offsets: vec![0],
            conn: Vec::new(),
        }
    }

    pub(crate) fn from_ends(ends: Vec<i64>, conn: Vec<i64>) -> Cells {
        Cells {
            offsets: std::iter::once(0).chain(ends).collect(),
            conn,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub(crate) fn push(&mut self, ids: impl IntoIterator<Item = i64>) {
        self.conn.extend(ids);
        self.offsets.push(self.conn.len() as i64);
    }

    pub(crate) fn extend_shifted(&mut self, other: &Cells, point_base: i64) {
        let cbase = self.conn.len() as i64;
        self.offsets
            .extend(other.offsets[1..].iter().map(|o| o + cbase));
        self.conn.extend(other.conn.iter().map(|i| i + point_base));
    }

    /// Valid only after `check`.
    pub(crate) fn cell(&self, i: usize) -> &[i64] {
        &self.conn[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    pub(crate) fn check(&self, what: &str, n_points: usize) -> Result<()> {
        match offsets_problem(&self.offsets, &self.conn, n_points) {
            Some(m) => Err(fmt_err!("{what}: {m}")),
            None => Ok(()),
        }
    }
}

pub(crate) fn offsets_problem(offsets: &[i64], conn: &[i64], n_points: usize) -> Option<String> {
    let Some(&first) = offsets.first() else {
        return Some("offsets are empty".into());
    };
    if first != 0 {
        return Some("offsets must start at 0".into());
    }
    if offsets.windows(2).any(|w| w[1] < w[0]) {
        return Some("offsets must not decrease".into());
    }
    let last = offsets[offsets.len() - 1];
    if last != conn.len() as i64 {
        return Some(format!(
            "offsets end at {last} but connectivity has {} ids",
            conn.len()
        ));
    }
    if let Some(id) = conn.iter().find(|&&id| id < 0 || id >= n_points as i64) {
        return Some(format!("point id {id} out of range for {n_points} points"));
    }
    None
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Values {
    F64(Vec<f64>),
    I64(Vec<i64>),
    U8(Vec<u8>),
}

fn parse_all<T>(tokens: &[&str], f: impl Fn(&str) -> Option<T>) -> Result<Vec<T>> {
    tokens
        .iter()
        .map(|t| f(t).ok_or_else(|| fmt_err!("cannot parse {t:?} as a number")))
        .collect()
}

impl Values {
    pub(crate) fn len(&self) -> usize {
        match self {
            Values::F64(v) => v.len(),
            Values::I64(v) => v.len(),
            Values::U8(v) => v.len(),
        }
    }

    pub(crate) fn to_f64(&self) -> Vec<f64> {
        match self {
            Values::F64(v) => v.clone(),
            Values::I64(v) => v.iter().map(|&x| x as f64).collect(),
            Values::U8(v) => v.iter().map(|&x| x as f64).collect(),
        }
    }

    pub(crate) fn to_i64(&self, what: &str) -> Result<Vec<i64>> {
        match self {
            Values::I64(v) => Ok(v.clone()),
            Values::U8(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            Values::F64(v) => v
                .iter()
                .map(|&x| f64_to_i64(x).ok_or_else(|| fmt_err!("{what} holds a non-integer {x}")))
                .collect(),
        }
    }

    pub(crate) fn decode(ty: Ty, b: &[u8], big: bool) -> Result<Values> {
        if !b.len().is_multiple_of(ty.size()) {
            return Err(fmt_err!(
                "binary array of {} bytes is not a whole number of {}-byte values",
                b.len(),
                ty.size()
            ));
        }
        macro_rules! dec {
            ($t:ty => $v:ident, $conv:expr) => {
                Values::$v(decode_slice::<$t>(b, big).map($conv).collect())
            };
        }
        Ok(match ty {
            Ty::I8 => dec!(i8 => I64, i64::from),
            Ty::U8 => Values::U8(b.to_vec()),
            Ty::I16 => dec!(i16 => I64, i64::from),
            Ty::U16 => dec!(u16 => I64, i64::from),
            Ty::I32 => dec!(i32 => I64, i64::from),
            Ty::U32 => dec!(u32 => I64, i64::from),
            Ty::I64 => dec!(i64 => I64, |x| x),
            Ty::U64 => Values::I64(
                decode_slice::<u64>(b, big)
                    .map(|x| {
                        i64::try_from(x)
                            .map_err(|_| fmt_err!("unsigned 64-bit value {x} exceeds i64"))
                    })
                    .collect::<Result<_>>()?,
            ),
            Ty::F32 => dec!(f32 => F64, f64::from),
            Ty::F64 => dec!(f64 => F64, |x| x),
        })
    }

    pub(crate) fn parse_text(ty: Ty, tokens: &[&str]) -> Result<Values> {
        Ok(match ty {
            Ty::F32 | Ty::F64 => Values::F64(parse_all(tokens, |t| t.parse().ok())?),
            Ty::U8 => Values::U8(parse_all(tokens, |t| t.parse().ok())?),
            Ty::U64 => Values::I64(parse_all(tokens, |t| {
                t.parse::<u64>().ok().and_then(|x| i64::try_from(x).ok())
            })?),
            _ => Values::I64(parse_all(tokens, |t| t.parse().ok())?),
        })
    }

    pub(crate) fn encode(&self, big: bool, int32: bool, out: &mut Vec<u8>) {
        match self {
            Values::F64(v) => v.iter().for_each(|&x| x.push_endian(out, big)),
            Values::I64(v) if int32 => v.iter().for_each(|&x| (x as i32).push_endian(out, big)),
            Values::I64(v) => v.iter().for_each(|&x| x.push_endian(out, big)),
            Values::U8(v) => out.extend_from_slice(v),
        }
    }

    fn component(&self, c: usize, n: usize) -> Values {
        match self {
            Values::F64(v) => Values::F64(v.iter().skip(c).step_by(n).copied().collect()),
            Values::I64(v) => Values::I64(v.iter().skip(c).step_by(n).copied().collect()),
            Values::U8(v) => Values::U8(v.iter().skip(c).step_by(n).copied().collect()),
        }
    }

    fn into_column(self) -> Column {
        match self {
            Values::F64(v) => Column::f64(v),
            Values::I64(v) => Column::i64(v),
            Values::U8(v) => Column::i64(v.into_iter().map(i64::from).collect()),
        }
    }
}

pub(crate) struct Array {
    pub name: String,
    pub ncomp: usize,
    pub values: Values,
}

pub(crate) fn parse_cell_types(types: &[i64]) -> Result<Vec<u8>> {
    types
        .iter()
        .map(|&t| u8::try_from(t).map_err(|_| fmt_err!("bad cell type {t}")))
        .collect()
}

/// Columns as arrays; a column with nulls gets a `<name>_valid` UInt8 companion.
pub(crate) fn flatten(table: &Table, opts: &WriteOptions, format: &str) -> Result<Vec<Array>> {
    let mut out = Vec::new();
    for (name, col) in table.names().iter().zip(table.columns()) {
        let companion = format!("{name}_valid");
        let is_companion = matches!(col.data, ColumnData::Bool(_))
            && name
                .strip_suffix("_valid")
                .is_some_and(|base| table.column(base).is_some());
        if is_companion || (col.null_count() > 0 && table.column(&companion).is_some()) {
            return Err(unsup!(
                "{format} stores the nulls of a column x in a UInt8 column x_valid, so column {name:?} would be ambiguous; rename it"
            ));
        }
        let values = match &col.data {
            ColumnData::Float64(v) => Values::F64(v.clone()),
            ColumnData::Int64(v) => Values::I64(v.clone()),
            ColumnData::Bool(v) => Values::U8(v.iter().map(|&b| b as u8).collect()),
            ColumnData::Utf8(_) if opts.skip_unsupported_columns => continue,
            ColumnData::Utf8(_) => {
                return Err(unsup!(
                    "{format} cannot store utf8 column {name:?}; drop it or set skip_unsupported_columns"
                ));
            }
        };
        out.push(Array {
            name: name.clone(),
            ncomp: 1,
            values,
        });
        if col.null_count() > 0 {
            let valid = (0..col.len()).map(|i| col.is_valid(i) as u8).collect();
            out.push(Array {
                name: companion,
                ncomp: 1,
                values: Values::U8(valid),
            });
        }
    }
    Ok(out)
}

/// Arrays as columns: components split into `<name>_0..`, UInt8 `<name>_valid`
/// companions applied as validity. A multi-component array over zero rows adds
/// no columns, so the column count stays bounded by the input size.
pub(crate) fn unflatten(arrays: Vec<Array>, rows: usize, what: &str) -> Result<Table> {
    let mut t = Table::new(rows);
    let mut companions = Vec::new();
    for a in arrays {
        if a.ncomp == 0 || rows.checked_mul(a.ncomp) != Some(a.values.len()) {
            return Err(fmt_err!(
                "{what} array {:?} has {} values for {rows} rows of {} components",
                a.name,
                a.values.len(),
                a.ncomp
            ));
        }
        if a.ncomp == 1 {
            if let Values::U8(v) = &a.values
                && v.iter().all(|&f| f <= 1)
                && let Some(base) = a.name.strip_suffix("_valid")
            {
                companions.push((base.to_string(), v.iter().map(|&f| f == 1).collect()));
            }
            t = t.with_column(&a.name, a.values.into_column())?;
        } else if rows > 0 {
            for c in 0..a.ncomp {
                t = t.with_column(
                    &format!("{}_{c}", a.name),
                    a.values.component(c, a.ncomp).into_column(),
                )?;
            }
        }
    }
    for (base, valid) in companions {
        let Some(col) = t.column(&base) else { continue };
        let col = col.clone().with_valid(valid)?;
        t = t
            .with_column(&base, col)?
            .without_column(&format!("{base}_valid"));
    }
    Ok(t)
}

/// Drops the validity mask of columns without nulls and, when `drop_all_null`,
/// columns that are null on every row.
pub(crate) fn tidy(t: Table, drop_all_null: bool) -> Table {
    t.names()
        .iter()
        .zip(t.columns())
        .fold(Table::new(t.rows()), |out, (name, col)| {
            let nulls = col.null_count();
            if drop_all_null && nulls == t.rows() {
                return out;
            }
            let mut col = col.clone();
            if nulls == 0 {
                col.valid = None;
            }
            out.with_column(name, col).expect("same row count")
        })
}

pub(crate) fn concat_tables(tables: &[Table]) -> Result<Table> {
    let mut it = tables.iter();
    let Some(first) = it.next() else {
        return Ok(Table::new(0));
    };
    it.try_fold(first.clone(), |a, b| Table::concat(&a, b))
}

pub(crate) struct PolyData {
    pub points: Vec<[f64; 3]>,
    pub point_data: Table,
    pub verts: Cells,
    pub lines: Cells,
    pub polys: Cells,
    pub strips: Cells,
    /// Rows in cell order: verts, lines, polys, strips.
    pub cell_data: Table,
}

impl PolyData {
    pub(crate) fn sections(&self) -> [&Cells; 4] {
        [&self.verts, &self.lines, &self.polys, &self.strips]
    }
}

const FEATURE: &str = "wireframes_feature";

/// Splits poly data into points (verts), polylines (lines) and a mesh (polys
/// and strips). The mesh keeps the points that faces use or that no cell uses.
/// Columns null on every row of a section are dropped when the file mixes kinds.
pub(crate) fn poly_to_data(pd: PolyData) -> Result<Data> {
    let n = pd.points.len();
    for (c, what) in pd
        .sections()
        .iter()
        .zip(["verts", "lines", "polys", "strips"])
    {
        c.check(what, n)?;
    }
    let [nv, nl, np, ns] = pd.sections().map(Cells::len);
    if pd.cell_data.rows() != nv + nl + np + ns {
        return Err(fmt_err!(
            "cell data has {} rows for {} cells",
            pd.cell_data.rows(),
            nv + nl + np + ns
        ));
    }
    if pd.point_data.rows() != n {
        return Err(fmt_err!(
            "point data has {} rows for {n} points",
            pd.point_data.rows()
        ));
    }
    let multi = [nv > 0, nl > 0, np + ns > 0]
        .into_iter()
        .filter(|&b| b)
        .count()
        > 1;
    let mut data = Data::default();
    if nv > 0 {
        let (ids, cell): (Vec<u32>, Vec<u32>) = (0..nv)
            .flat_map(|c| {
                pd.verts
                    .cell(c)
                    .iter()
                    .map(move |&id| (id as u32, c as u32))
            })
            .unzip();
        let coords = ids.iter().map(|&i| pd.points[i as usize]).collect();
        let mut attrs = tidy(pd.point_data.take(&ids), multi);
        let cells = tidy(pd.cell_data.take(&cell), multi);
        for (name, col) in cells.names().iter().zip(cells.columns()) {
            let col_name = if attrs.column(name).is_some() {
                format!("{name}_cell")
            } else {
                name.clone()
            };
            attrs = attrs.with_column(&col_name, col.clone())?;
        }
        data.points = Some(PointSet::new(coords)?.with_attributes(attrs)?);
    }
    if nl > 0 {
        let rows: Vec<u32> = (nv as u32..(nv + nl) as u32).collect();
        let mut table = tidy(pd.cell_data.take(&rows), multi);
        let feature_of_cell: Vec<i64> = match table.column(FEATURE).map(|c| &c.data) {
            Some(ColumnData::Int64(v)) => {
                let f = v.clone();
                table = table.without_column(FEATURE);
                f
            }
            _ => (0..nl as i64).collect(),
        };
        let (mut vertices, mut vids, mut closed, mut firsts) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut parts, mut features) = (vec![0u32], vec![0u32]);
        for c in 0..nl {
            let f = feature_of_cell[c];
            match c.checked_sub(1).map(|p| feature_of_cell[p]) {
                None if f == 0 => firsts.push(c as u32),
                Some(q) if f == q => {}
                Some(q) if Some(f) == q.checked_add(1) => {
                    features.push(parts.len() as u32 - 1);
                    firsts.push(c as u32);
                }
                _ => {
                    return Err(fmt_err!(
                        "{FEATURE} must start at 0 and increase by at most 1 per line cell"
                    ));
                }
            }
            let ids = pd.lines.cell(c);
            if ids.is_empty() {
                continue;
            }
            let (used, is_closed) = strip_ring(ids);
            vertices.extend(used.iter().map(|&i| pd.points[i as usize]));
            vids.extend(used.iter().map(|&i| i as u32));
            parts.push(vertices.len() as u32);
            closed.push(is_closed);
        }
        features.push(parts.len() as u32 - 1);
        let pl = Polylines::new(vertices, parts, features, closed, table.take(&firsts))
            .map_err(|e| Error::format(e.to_string()))?
            .with_vertex_attributes(tidy(pd.point_data.take(&vids), multi))?;
        data.polylines = Some(pl);
    }
    if np + ns > 0 || nv + nl == 0 {
        let (keep, remap) = if nv + nl == 0 {
            ((0..n as u32).collect(), (0..n as u32).collect())
        } else {
            compact_mesh_vertices(
                n,
                pd.verts
                    .conn
                    .iter()
                    .chain(&pd.lines.conn)
                    .map(|&i| i as usize),
                pd.polys
                    .conn
                    .iter()
                    .chain(&pd.strips.conn)
                    .map(|&i| i as usize),
            )
        };
        let mut fan = PolygonFan::default();
        let base = (nv + nl) as u32;
        for (sec, cells, start) in [
            ("polygon", &pd.polys, base),
            ("strip", &pd.strips, base + np as u32),
        ] {
            for c in 0..cells.len() {
                let ids: Vec<u32> = cells.cell(c).iter().map(|&i| remap[i as usize]).collect();
                if ids.len() < 3 {
                    return Err(fmt_err!(
                        "{sec} cell {c} has {} points, needs at least 3",
                        ids.len()
                    ));
                }
                if sec == "polygon" {
                    fan.push(&ids, start + c as u32);
                } else {
                    fan.strip(&ids, start + c as u32, false);
                }
            }
        }
        let vertices = keep.iter().map(|&i| pd.points[i as usize]).collect();
        let vt = tidy(pd.point_data.take(&keep), multi);
        let ft = tidy(pd.cell_data.take(&fan.source), multi);
        data.mesh = Some(fan.into_mesh(vertices, vt, ft)?);
    }
    Ok(data)
}

/// Mesh vertices, then polyline vertices, then points; cells as verts (one per
/// point), lines (closed parts repeat their first id) and polygons. Features
/// with several parts carry a `wireframes_feature` line column.
pub(crate) fn data_to_poly(data: &Data) -> Result<PolyData> {
    let mut points: Vec<[f64; 3]> = Vec::new();
    let mut vtables = Vec::new();
    let (mut verts, mut lines, mut polys) = (Cells::new(), Cells::new(), Cells::new());
    if let Some(m) = &data.mesh {
        points.extend_from_slice(m.vertices());
        vtables.push(m.vertex_attributes().clone());
    }
    let pl_base = points.len() as i64;
    if let Some(pl) = &data.polylines {
        points.extend_from_slice(pl.vertices());
        vtables.push(pl.vertex_attributes().clone());
    }
    if let Some(ps) = &data.points {
        let base = points.len() as i64;
        points.extend_from_slice(ps.coords());
        vtables.push(ps.attributes().clone());
        for i in 0..ps.len() {
            verts.push([base + i as i64]);
        }
    }
    let mut ctables = vec![Table::new(verts.len())];
    if let Some(pl) = &data.polylines {
        if [
            Some(pl.attributes()),
            data.mesh.as_ref().map(Mesh::face_attributes),
        ]
        .into_iter()
        .flatten()
        .any(|t| t.column(FEATURE).is_some())
        {
            return Err(unsup!(
                "column {FEATURE:?} is reserved for the feature of each polyline part; rename it"
            ));
        }
        let (mut feature, mut rows, mut multipart) = (Vec::new(), Vec::new(), false);
        let mut push_line = |ids: Vec<i64>, f: usize| {
            lines.push(ids);
            feature.push(f as i64);
            rows.push(f as u32);
        };
        for f in 0..pl.len() {
            let parts = pl.feature_parts(f);
            multipart |= parts.len() > 1;
            if parts.is_empty() {
                push_line(Vec::new(), f);
            }
            for p in parts {
                let mut ids: Vec<i64> = pl.part_range(p).map(|i| pl_base + i as i64).collect();
                if pl.closed()[p] {
                    ids.push(ids[0]);
                }
                push_line(ids, f);
            }
        }
        let mut t = pl.attributes().take(&rows);
        if multipart {
            t = t.with_column(FEATURE, Column::i64(feature))?;
        }
        ctables.push(t);
    }
    if let Some(m) = &data.mesh {
        let (ps, t) = polygons(m)?;
        for p in ps {
            polys.push(p.into_iter().map(i64::from));
        }
        ctables.push(t);
    }
    Ok(PolyData {
        point_data: concat_tables(&vtables)?,
        cell_data: concat_tables(&ctables)?,
        points,
        verts,
        lines,
        polys,
        strips: Cells::new(),
    })
}

pub(crate) fn grid_problem(g: &UnstructuredGrid) -> Option<String> {
    let n = g.cell_types.len();
    if g.offsets.len() != n + 1 {
        return Some(format!(
            "grid offsets have {} values for {n} cells; expected {}",
            g.offsets.len(),
            n + 1
        ));
    }
    if let Some(m) = offsets_problem(&g.offsets, &g.connectivity, g.points.len()) {
        return Some(format!("grid cells: {m}"));
    }
    if g.point_data.rows() != g.points.len() {
        return Some(format!(
            "grid point data has {} rows for {} points",
            g.point_data.rows(),
            g.points.len()
        ));
    }
    if g.cell_data.rows() != n {
        return Some(format!(
            "grid cell data has {} rows for {n} cells",
            g.cell_data.rows()
        ));
    }
    if let Some((fo, _)) = &g.faces
        && fo.len() != n
    {
        return Some(format!(
            "grid face offsets have {} values for {n} cells",
            fo.len()
        ));
    }
    None
}

/// A grid of only triangle, polygon and quad cells becomes a mesh; anything
/// else stays a grid.
pub(crate) fn grid_to_data(g: UnstructuredGrid) -> Result<Data> {
    if let Some(m) = grid_problem(&g) {
        return Err(Error::format(m));
    }
    if !(g.faces.is_none() && g.cell_types.iter().all(|t| matches!(t, 5 | 7 | 9))) {
        let grid = UnstructuredGrid {
            point_data: tidy(g.point_data, false),
            cell_data: tidy(g.cell_data, false),
            ..g
        };
        return Ok(Data {
            grid: Some(grid),
            ..Data::default()
        });
    }
    let mut fan = PolygonFan::default();
    for c in 0..g.cell_types.len() {
        let ids: Vec<u32> = g.connectivity[g.offsets[c] as usize..g.offsets[c + 1] as usize]
            .iter()
            .map(|&i| i as u32)
            .collect();
        if ids.len() < 3 {
            return Err(fmt_err!(
                "cell {c} has {} points, needs at least 3",
                ids.len()
            ));
        }
        fan.push(&ids, c as u32);
    }
    let ft = tidy(g.cell_data.take(&fan.source), false);
    let mesh = fan.into_mesh(g.points, tidy(g.point_data, false), ft)?;
    Ok(Data {
        mesh: Some(mesh),
        ..Data::default()
    })
}

/// Triangles as VTK_TRIANGLE (5), rebuilt polygons as VTK_POLYGON (7).
pub(crate) fn mesh_to_grid(m: &Mesh) -> Result<UnstructuredGrid> {
    let (ps, cell_data) = polygons(m)?;
    let mut cells = Cells::new();
    let mut cell_types = Vec::with_capacity(ps.len());
    for p in ps {
        cell_types.push(if p.len() == 3 { 5 } else { 7 });
        cells.push(p.into_iter().map(i64::from));
    }
    Ok(UnstructuredGrid {
        points: m.vertices().to_vec(),
        cell_types,
        offsets: cells.offsets,
        connectivity: cells.conn,
        faces: None,
        point_data: m.vertex_attributes().clone(),
        cell_data,
    })
}

pub(crate) fn to_points(v: Vec<f64>) -> Vec<[f64; 3]> {
    v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

struct Legacy<'a> {
    s: Scanner<'a>,
    binary: bool,
}

impl<'a> Legacy<'a> {
    fn err(&self, m: impl Into<String>) -> Error {
        Error::format_at(self.s.line, m)
    }

    fn line_tokens(&mut self) -> Option<Vec<String>> {
        while let Some(l) = self.s.raw_line() {
            let toks: Vec<String> = lossy(l).split_whitespace().map(String::from).collect();
            if !toks.is_empty() {
                return Some(toks);
            }
        }
        None
    }

    fn peek_tokens(&mut self) -> Option<Vec<String>> {
        let saved = self.s;
        let t = self.line_tokens();
        self.s = saved;
        t
    }

    /// Locates the `k`-th value of an array whose data starts at `pos`. `line`
    /// counts the newlines before `pos`, so a token is on `self.s.line + 1`.
    fn not_finite(&mut self, pos: usize, line: u64, k: usize, size: usize) -> Error {
        let m = format!("point {} coordinate {} is not finite", k / 3, k % 3);
        if self.binary {
            return fmt_err!("{m} (at byte {})", pos + k * size);
        }
        (self.s.pos, self.s.line) = (pos, line);
        for _ in 0..=k {
            self.s.next_token();
        }
        Error::format_at(self.s.line + 1, m)
    }

    fn need_line(&mut self, what: &str) -> Result<Vec<String>> {
        self.line_tokens()
            .ok_or_else(|| self.err(format!("file ends before {what}")))
    }

    fn values(&mut self, n: usize, ty: Ty) -> Result<Values> {
        if self.binary {
            let slice = n
                .checked_mul(ty.size())
                .and_then(|sz| self.s.take(sz))
                .ok_or_else(|| self.err(format!("binary data for {n} values ends early")))?;
            return Values::decode(ty, slice, true);
        }
        let mut toks = Vec::with_capacity(n.min(self.s.b.len() / 2 + 1));
        for _ in 0..n {
            let t = self
                .s
                .next_token()
                .ok_or_else(|| self.err(format!("file ends before {n} values")))?;
            toks.push(std::str::from_utf8(t).map_err(|_| self.err("non-text value"))?);
        }
        Values::parse_text(ty, &toks).map_err(|e| self.err(e.to_string()))
    }

    fn read_attr_array(
        &mut self,
        name: String,
        rows: usize,
        ncomp: usize,
        ty: Ty,
    ) -> Result<Array> {
        let n = rows
            .checked_mul(ncomp)
            .ok_or_else(|| self.err("array too large"))?;
        Ok(Array {
            name,
            ncomp,
            values: self.values(n, ty)?,
        })
    }

    fn cells(&mut self, a: usize, b: usize) -> Result<Cells> {
        if self
            .peek_tokens()
            .is_some_and(|t| t[0].eq_ignore_ascii_case("OFFSETS"))
        {
            let t = self.need_line("OFFSETS")?;
            let offsets = self
                .values(a, legacy_ty(&t, 1, self.s.line)?)?
                .to_i64("offsets")?;
            let t = self.need_line("CONNECTIVITY")?;
            if !t[0].eq_ignore_ascii_case("CONNECTIVITY") {
                return Err(self.err(format!("expected CONNECTIVITY, found {:?}", t[0])));
            }
            let conn = self
                .values(b, legacy_ty(&t, 1, self.s.line)?)?
                .to_i64("connectivity")?;
            let offsets = if offsets.is_empty() { vec![0] } else { offsets };
            return Ok(Cells { offsets, conn });
        }
        let v = self.values(b, Ty::I32)?.to_i64("cells")?;
        let mut cells = Cells::new();
        let mut i = 0;
        for k in 0..a {
            let short = || fmt_err!("cell list ends inside cell {k}");
            let n = usize::try_from(*v.get(i).ok_or_else(short)?).map_err(|_| short())?;
            let end = i
                .checked_add(1)
                .and_then(|x| x.checked_add(n))
                .filter(|&e| e <= v.len())
                .ok_or_else(short)?;
            cells.push(v[i + 1..end].iter().copied());
            i = end;
        }
        if i != v.len() {
            return Err(self.err(format!(
                "cell list size {} does not match its {a} cells ({i} values)",
                v.len()
            )));
        }
        Ok(cells)
    }

    fn skip_metadata(&mut self) {
        while let Some(l) = self.s.raw_line() {
            if l.iter().all(|c| c.is_ascii_whitespace()) {
                break;
            }
        }
    }
}

fn legacy_ty(t: &[String], i: usize, line: u64) -> Result<Ty> {
    let name = t
        .get(i)
        .ok_or_else(|| Error::format_at(line, "missing data type"))?;
    Ok(match name.to_ascii_lowercase().as_str() {
        "char" | "vtktypeint8" => Ty::I8,
        "unsigned_char" | "vtktypeuint8" => Ty::U8,
        "short" | "vtktypeint16" => Ty::I16,
        "unsigned_short" | "vtktypeuint16" => Ty::U16,
        "int" | "vtktypeint32" => Ty::I32,
        "unsigned_int" | "vtktypeuint32" => Ty::U32,
        "long" | "vtktypeint64" | "vtkidtype" => Ty::I64,
        "unsigned_long" | "vtktypeuint64" => Ty::U64,
        "float" | "vtktypefloat32" => Ty::F32,
        "double" | "vtktypefloat64" => Ty::F64,
        "bit" => {
            return Err(Error::Unsupported(
                "vtk bit arrays are not supported".into(),
            ));
        }
        other => return Err(fmt_at!(line, "unknown data type {other:?}")),
    })
}

fn count(t: &[String], i: usize, line: u64) -> Result<usize> {
    t.get(i)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| fmt_at!(line, "{} needs a count", t[0]))
}

fn check_row_count(
    declared: Option<usize>,
    actual: usize,
    section: &str,
    what: &str,
) -> Result<()> {
    if let Some(r) = declared
        && r != actual
    {
        return Err(fmt_err!("{section} has {r} rows for {actual} {what}"));
    }
    Ok(())
}

fn encode_name(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_whitespace() || c == '%' || c.is_control() {
            for b in c.encode_utf8(&mut [0u8; 4]).bytes() {
                let _ = write!(out, "%{b:02X}");
            }
        } else {
            out.push(c);
        }
    }
    out
}

pub fn read(r: &[u8]) -> Result<Data> {
    let mut c = Legacy {
        s: Scanner::at(r, 0, 0),
        binary: false,
    };
    if !lossy(c.s.raw_line().unwrap_or_default())
        .to_ascii_lowercase()
        .starts_with("# vtk datafile version")
    {
        return Err(Error::format_at(1, "not a vtk legacy file"));
    }
    c.s.raw_line();
    let mode = c.need_line("ASCII or BINARY")?;
    c.binary = match mode[0].to_ascii_uppercase().as_str() {
        "ASCII" => false,
        "BINARY" => true,
        other => return Err(c.err(format!("expected ASCII or BINARY, found {other:?}"))),
    };
    let mut kind: Option<String> = None;
    let mut points = Vec::new();
    let mut sections: [Option<Cells>; 4] = Default::default();
    let mut cells = None;
    let mut types = None;
    let (mut point_arrays, mut cell_arrays) = (Vec::new(), Vec::new());
    let (mut point_rows, mut cell_rows, mut target) = (None, None, None);
    while let Some(t) = c.line_tokens() {
        let line = c.s.line;
        let key = t[0].to_ascii_uppercase();
        let rows = match target {
            Some(true) => point_rows.unwrap_or(0),
            Some(false) => cell_rows.unwrap_or(0),
            None => 0,
        };
        let mut push = |a: Array, c: &Legacy| -> Result<()> {
            match target {
                Some(true) => point_arrays.push(a),
                Some(false) => cell_arrays.push(a),
                None => return Err(c.err("attribute data before POINT_DATA or CELL_DATA")),
            }
            Ok(())
        };
        match key.as_str() {
            "DATASET" => {
                kind = Some(
                    t.get(1)
                        .ok_or_else(|| c.err("DATASET needs a type"))?
                        .to_ascii_uppercase(),
                );
            }
            "POINTS" => {
                let (n, ty) = (count(&t, 1, line)?, legacy_ty(&t, 2, line)?);
                let n3 = n.checked_mul(3).ok_or_else(|| c.err("too many points"))?;
                let (pos, at) = (c.s.pos, c.s.line);
                points = to_points(c.values(n3, ty)?.to_f64());
                if let Some(k) = points.iter().flatten().position(|x| !x.is_finite()) {
                    return Err(c.not_finite(pos, at, k, ty.size()));
                }
            }
            "VERTICES" | "LINES" | "POLYGONS" | "TRIANGLE_STRIPS" | "CELLS" => {
                let cs = c.cells(count(&t, 1, line)?, count(&t, 2, line)?)?;
                if let Some(i) = ["VERTICES", "LINES", "POLYGONS", "TRIANGLE_STRIPS"]
                    .iter()
                    .position(|&k| k == key)
                {
                    sections[i] = Some(cs);
                } else {
                    cells = Some(cs);
                }
            }
            "CELL_TYPES" => {
                types = Some(
                    c.values(count(&t, 1, line)?, Ty::I32)?
                        .to_i64("cell types")?,
                )
            }
            "POINT_DATA" | "CELL_DATA" => {
                let (n, is_point) = (count(&t, 1, line)?, key == "POINT_DATA");
                let slot = if is_point {
                    &mut point_rows
                } else {
                    &mut cell_rows
                };
                if slot.is_some_and(|r| r != n) {
                    return Err(c.err(format!("{key} {n} repeats with a different count")));
                }
                *slot = Some(n);
                target = Some(is_point);
            }
            "SCALARS"
            | "COLOR_SCALARS"
            | "VECTORS"
            | "NORMALS"
            | "TENSORS"
            | "TENSORS6"
            | "TEXTURE_COORDINATES" => {
                let name = t
                    .get(1)
                    .map(|s| percent_decode(s.as_bytes()))
                    .ok_or_else(|| c.err(format!("{key} needs a name")))?;
                let (ncomp, ty) = match key.as_str() {
                    "SCALARS" => {
                        let ty = legacy_ty(&t, 2, line)?;
                        let ncomp = t
                            .get(3)
                            .map(|s| s.parse().map_err(|_| c.err("bad component count")))
                            .transpose()?
                            .unwrap_or(1);
                        if c.peek_tokens()
                            .is_some_and(|p| p[0].eq_ignore_ascii_case("LOOKUP_TABLE"))
                        {
                            c.line_tokens();
                        }
                        (ncomp, ty)
                    }
                    "COLOR_SCALARS" => {
                        (count(&t, 2, line)?, if c.binary { Ty::U8 } else { Ty::F64 })
                    }
                    "VECTORS" | "NORMALS" => (3, legacy_ty(&t, 2, line)?),
                    "TENSORS" => (9, legacy_ty(&t, 2, line)?),
                    "TENSORS6" => (6, legacy_ty(&t, 2, line)?),
                    _ => (count(&t, 2, line)?, legacy_ty(&t, 3, line)?),
                };
                let mut a = c.read_attr_array(name, rows, ncomp, ty)?;
                if key == "COLOR_SCALARS" && c.binary {
                    a.values = Values::F64(a.values.to_f64().iter().map(|v| v / 255.0).collect());
                }
                push(a, &c)?;
            }
            "LOOKUP_TABLE" => {
                let n = count(&t, 2, line)?
                    .checked_mul(4)
                    .ok_or_else(|| c.err("table too large"))?;
                c.values(n, if c.binary { Ty::U8 } else { Ty::F64 })?;
            }
            "FIELD" => {
                for _ in 0..count(&t, 2, line)? {
                    let mut a = c.need_line("a field array")?;
                    if a[0].eq_ignore_ascii_case("METADATA") {
                        c.skip_metadata();
                        a = c.need_line("a field array")?;
                    }
                    let line = c.s.line;
                    let (ncomp, ntuples, ty) = (
                        count(&a, 1, line)?,
                        count(&a, 2, line)?,
                        legacy_ty(&a, 3, line)?,
                    );
                    let arr =
                        c.read_attr_array(percent_decode(a[0].as_bytes()), ntuples, ncomp, ty)?;
                    if target.is_some() {
                        if ntuples != rows {
                            return Err(c.err(format!(
                                "field array {:?} has {ntuples} tuples for {rows} rows",
                                a[0]
                            )));
                        }
                        push(arr, &c)?;
                    }
                }
            }
            "METADATA" => c.skip_metadata(),
            other => return Err(c.err(format!("unknown keyword {other:?}"))),
        }
    }
    check_row_count(point_rows, points.len(), "POINT_DATA", "points")?;
    let point_data = unflatten(point_arrays, points.len(), "point")?;
    match kind.as_deref() {
        Some("POLYDATA") => {
            let [verts, lines, polys, strips] = sections.map(|c| c.unwrap_or_else(Cells::new));
            let n_cells = verts.len() + lines.len() + polys.len() + strips.len();
            check_row_count(cell_rows, n_cells, "CELL_DATA", "cells")?;
            let cell_data = unflatten(cell_arrays, n_cells, "cell")?;
            poly_to_data(PolyData {
                points,
                point_data,
                verts,
                lines,
                polys,
                strips,
                cell_data,
            })
        }
        Some("UNSTRUCTURED_GRID") => {
            let cells = cells.unwrap_or_else(Cells::new);
            let types = types.unwrap_or_default();
            if types.len() != cells.len() {
                return Err(fmt_err!(
                    "CELL_TYPES has {} values for {} cells",
                    types.len(),
                    cells.len()
                ));
            }
            let n_cells = cells.len();
            check_row_count(cell_rows, n_cells, "CELL_DATA", "cells")?;
            grid_to_data(UnstructuredGrid {
                points,
                cell_types: parse_cell_types(&types)?,
                offsets: cells.offsets,
                connectivity: cells.conn,
                faces: None,
                point_data,
                cell_data: unflatten(cell_arrays, n_cells, "cell")?,
            })
        }
        Some(other) => Err(unsup!(
            "vtk dataset {other} is not supported; use POLYDATA or UNSTRUCTURED_GRID"
        )),
        None => Err(Error::format("vtk file has no DATASET")),
    }
}

struct LegacyWriter {
    out: Vec<u8>,
    binary: bool,
}

fn write_ascii_vals<T>(out: &mut Vec<u8>, xs: &[T], mut fmt: impl FnMut(&mut Vec<u8>, &T)) {
    for chunk in xs.chunks(9) {
        for (i, x) in chunk.iter().enumerate() {
            if i > 0 {
                out.push(b' ');
            }
            fmt(out, x);
        }
        out.push(b'\n');
    }
}

impl LegacyWriter {
    fn values(&mut self, v: &Values, int32: bool) {
        if self.binary {
            v.encode(true, int32, &mut self.out);
            self.out.push(b'\n');
            return;
        }
        match v {
            Values::F64(v) => write_ascii_vals(&mut self.out, v, |o, &x| {
                o.extend_from_slice(fmt_f64(x).as_bytes())
            }),
            Values::I64(v) => write_ascii_vals(&mut self.out, v, |o, x| {
                let _ = write!(o, "{x}");
            }),
            Values::U8(v) => write_ascii_vals(&mut self.out, v, |o, x| {
                let _ = write!(o, "{x}");
            }),
        }
    }

    fn cells(&mut self, key: &str, offsets: &[i64], conn: &[i64]) {
        let _ = write!(
            self.out,
            "{key} {} {}\nOFFSETS vtktypeint64\n",
            offsets.len(),
            conn.len()
        );
        self.values(&Values::I64(offsets.to_vec()), false);
        self.out.extend_from_slice(b"CONNECTIVITY vtktypeint64\n");
        self.values(&Values::I64(conn.to_vec()), false);
    }

    fn arrays(&mut self, key: &str, rows: usize, arrays: &[Array]) {
        if arrays.is_empty() {
            return;
        }
        let _ = write!(self.out, "{key} {rows}\nFIELD FieldData {}\n", arrays.len());
        for a in arrays {
            let ty = match a.values {
                Values::F64(_) => "double",
                Values::I64(_) => "vtktypeint64",
                Values::U8(_) => "unsigned_char",
            };
            let _ = writeln!(self.out, "{} {} {rows} {ty}", encode_name(&a.name), a.ncomp);
            self.values(&a.values, false);
        }
    }

    fn points(&mut self, p: &[[f64; 3]]) {
        let _ = writeln!(self.out, "POINTS {} double", p.len());
        self.values(&Values::F64(p.iter().flatten().copied().collect()), false);
    }
}

pub fn write(data: &Data, opts: &WriteOptions) -> Result<Vec<u8>> {
    let mut w = LegacyWriter {
        out: Vec::new(),
        binary: !opts.ascii,
    };
    let _ = writeln!(
        w.out,
        "# vtk DataFile Version 5.1\nwireframes\n{}",
        if w.binary { "BINARY" } else { "ASCII" }
    );
    let (pa, ca, n_pts, n_cells) = if let Some(g) = &data.grid {
        if data.mesh.is_some() || data.polylines.is_some() || data.points.is_some() {
            return Err(Error::Unsupported(
                "a vtk file holds either a grid or surface data, not both".into(),
            ));
        }
        if let Some(m) = grid_problem(g) {
            return Err(Error::invalid(m));
        }
        if g.faces.is_some() {
            return Err(Error::Unsupported(
                "legacy vtk cannot store polyhedron faces; write .vtu".into(),
            ));
        }
        let (pa, ca) = (
            flatten(&g.point_data, opts, "vtk")?,
            flatten(&g.cell_data, opts, "vtk")?,
        );
        w.out.extend_from_slice(b"DATASET UNSTRUCTURED_GRID\n");
        w.points(&g.points);
        w.cells("CELLS", &g.offsets, &g.connectivity);
        let _ = writeln!(w.out, "CELL_TYPES {}", g.cell_types.len());
        w.values(
            &Values::I64(g.cell_types.iter().map(|&t| t as i64).collect()),
            true,
        );
        (pa, ca, g.points.len(), g.cell_types.len())
    } else {
        let pd = data_to_poly(data)?;
        let (pa, ca) = (
            flatten(&pd.point_data, opts, "vtk")?,
            flatten(&pd.cell_data, opts, "vtk")?,
        );
        w.out.extend_from_slice(b"DATASET POLYDATA\n");
        w.points(&pd.points);
        for (key, c) in [
            ("VERTICES", &pd.verts),
            ("LINES", &pd.lines),
            ("POLYGONS", &pd.polys),
        ] {
            if c.len() > 0 {
                w.cells(key, &c.offsets, &c.conn);
            }
        }
        (pa, ca, pd.points.len(), pd.cell_data.rows())
    };
    w.arrays("POINT_DATA", n_pts, &pa);
    w.arrays("CELL_DATA", n_cells, &ca);
    Ok(w.out)
}
