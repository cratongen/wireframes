# Booleans and cutting

| Operator | Function | Keeps |
|---|---|---|
| `a \| b` | `wf.union(a, b)` | Inside `a` or `b` |
| `a & b` | `wf.intersection(a, b)` | Inside both `a` and `b` |
| `a - b` | `wf.difference(a, b)` | Inside `a` and outside `b` |
| `a ^ b` | `wf.symmetric_difference(a, b)` | Inside one solid only |

The methods `a.union(b)`, `a.intersection(b)`, `a.difference(b)` and `a.symmetric_difference(b)` match the module
functions. Both inputs must be valid solids (`is_solid`); otherwise the call raises `wf.InvalidMesh` with the
validation report. Pass `repair=True` to repair both inputs before running the boolean; the call then returns
`(mesh, (report_a, report_b))`.

The arrangement splits every crossing triangle pair along exact implicit intersection points using exact
orientation predicates. Output coordinates round to float64 only when the result mesh is constructed. Face columns
travel with the triangles they came from, so a `source` column identifies which input produced each output face.

Volumes satisfy inclusion-exclusion identities to floating-point rounding:

- `vol(a | b) + vol(a & b) == vol(a) + vol(b)`
- `vol(a - b) == vol(a) - vol(a & b)`
- `vol(a ^ b) == vol(a | b) - vol(a & b) == vol(a) + vol(b) - 2 * vol(a & b)`

## Touching shells

A valid solid may contain multiple closed shells that touch along edges or at vertices as long as their interiors
do not overlap. Two stopes meeting at a corner, or `a - b` and `b - a` meeting along an intersection curve in
`a ^ b`, form one valid solid that chains directly into further booleans.

```python
import wireframes as wf

a = wf.datasets.box([0, 0, 0], [1, 1, 1])
b = wf.datasets.box([1, 1, 0], [2, 2, 1])
two = a | b
two.validate().summary["touching_shell_edges"]
two.is_solid
(two | wf.datasets.box([0.5, 0.5, 0], [1.5, 1.5, 1])).volume
```

Each shell in a boolean output keeps its own vertices along contacts, and `validate` reports those contacts in
`touching_shell_edges` and `touching_shell_vertices`. Inputs may share contact vertices by index instead; both
representations validate cleanly. One shell may also touch itself along an edge or vertex, such as a ring of
stopes around a pillar, so a stope-by-stope union does not depend on stope order.

Validation refuses contacts that are not exact closed-shell contacts: duplicate vertices inside one shell, a
vertex lying inside another shell's face, coplanar overlapping faces, and overlapping interiors.

## Rounding

Exact predicates decide every crossing, and the arrangement stays exact until output vertices round to float64.
Where two inputs agree only to the last bit, exact results can contain slivers thinner than float64 can represent.
Booleans, `clip_by_surface` and `split_by_plane` therefore apply exact rounding checks: vertices that round to the
same point merge, vertices within rounding distance of a non-incident face insert into that face, and zero-volume
rounded shells drop. Where two inputs agree to rounding with different triangulations, such as two pits clipped by
one topography, each input's vertices insert into the other's faces and edges flip until both triangulations match
before the arrangement runs.

No vertex moves more than four ulps of its largest coordinate from its exact position, and the result volume stays
within a proven bound of the exact volume. Every boolean validates its output before returning.

```python
topography = wf.datasets.topography()
sky = topography.translate([0, 0, 200])
closed1 = wf.datasets.pit(sky, radius=60).close_to_elevation(600)
closed2 = wf.datasets.pit(sky, radius=90).close_to_elevation(600)
pit1 = closed1.clip_by_surface(topography)[0]
pit2 = closed2.clip_by_surface(topography)[0]
pushback, rounding = wf.difference(pit2, pit1, rounding_report=True)
pushback.is_solid
rounding.moved_input_vertices, rounding.volume_bound
```

Pass `rounding_report=True` on any boolean, `clip_by_surface` or `split_by_plane` to receive a
`wf.RoundingReport` as the last return item. It records moved vertex counts, `max_move`, `move_bound`, operation
counts and `volume_bound`.

Subtracting unclipped closed solids and clipping once produces the same pushback solid:

```python
pushback = (closed2 - closed1).clip_by_surface(topography)[0]
pushback.is_solid
```

When rounding cannot certify an output, the call raises `wf.KernelError` starting with `uncertified`. Its
`.report` holds the `MeshReport` and `.mesh` holds the uncertified mesh. Do not report uncertified meshes in
tonnage balances. Non-finite exact coordinates outside the float64 range raise `wf.KernelError` with `non-finite`.

Two habits keep moved vertex counts low in long boolean chains. Stack disjoint solids with `wf.concat` so one
boolean processes them together instead of chaining one boolean per piece, and compute each reported quantity from
original solids rather than from intermediate boolean outputs.

```python
drive = wf.datasets.box([0, 0, 0], [100, 5, 4])
crosscuts = [wf.datasets.box([x, 2, 0.5], [x + 4, 30, 3.5]) for x in range(10, 100, 20)]
stopes = wf.concat([wf.datasets.box([x - 3, 20, 0], [x + 7, 40, 20]) for x in range(10, 100, 20)])
orebody = wf.datasets.box([0, 25, 0], [100, 45, 20])

development = drive | wf.concat(crosscuts)
dilution = (stopes - orebody).volume - ((stopes & development) - orebody).volume
```

## Cutting with surfaces and planes

```python
solid = wf.datasets.orebody()
fault = wf.datasets.topography().translate([0, 0, solid.centroid[2] - 300])
origin, normal = solid.centroid, [1, 0, 0]

below, above = solid.clip_by_surface(fault)
negative, positive = solid.split_by_plane(origin, normal)
lines = solid.slice_by_plane(origin, normal, offsets=[0, 10, 20])
```

`clip_by_surface` caps both sides of the split with triangles from the cutting surface, placing the side the
surface normals point toward second (`above`). The cutting surface boundary must extend outside the solid; a
surface ending inside the solid raises `wf.InvalidInput`. Cap faces inherit the cutting surface's face columns.

`split_by_plane` uses exact orientation tests and assigns on-plane points to the positive side. `slice_by_plane`
returns one polyline feature per section line with an `offset` column and the crossed face columns; lines split
where face attribute values change.

## Cut and fill

Call `wf.cut_fill(base, design, boundary=None)` to overlay two height-field surfaces in plan and integrate
`design - base` exactly on each overlay cell. It returns a dict with `cut`, `fill`, `net`, `cut_area`, `fill_area`
and `area` in the inputs' length units. Swapping `base` and `design` swaps `cut` and `fill`.

The integration domain is the plan overlap of both surfaces, restricted to the closed rings of `boundary` when
provided. Overhanging surfaces with two faces over one plan point raise `wf.InvalidInput`. Over one domain, nets
add linearly: `net(a, c) == net(a, b) + net(b, c)` to rounding.

## Example and case studies

![Sections of the orebody against a mining block](../examples/03-booleans/booleans.png)

See [Booleans, clipping and cut and fill](../examples/03-booleans/README.md) for the standalone example.
[Open pit topography to reconciliation](../examples/06-open-pit/README.md) demonstrates both pit clipping orders
and `RoundingReport`, and [Underground orebody to tonnage report](../examples/07-underground/README.md) runs a
twelve-step union chain alongside concatenated development unions.
