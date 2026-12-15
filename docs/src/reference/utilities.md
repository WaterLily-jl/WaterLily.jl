```@meta
CurrentModule = WaterLily
```

# Utilities

Supporting functions that do not belong to one layer of the solver.

- `interp` samples a grid field at an arbitrary position, which is what you need for probes,
  pathlines, or coupling to another solver.
- `sgs!` adds an explicit sub-grid-scale model for large-eddy simulation, with the `smagorinsky`,
  `vreman` or `wale` eddy viscosity, or your own.
- `spread!` extrudes a 2D field into a 3D one, so a cheap 2D run can initialise a 3D one.

```@autodocs
Modules = [WaterLily]
Pages   = ["util.jl", "les.jl"]
Order   = [:type, :function, :macro, :constant]
```
