```@meta
CurrentModule = WaterLily
```

# Parallel (MPI)

With `using MPI`, a simulation runs on many ranks: `@distributed Simulation(...)` splits the
global grid, and the hooks below exchange halos and reduce across ranks. In serial they
reduce to the single-rank result.

```@autodocs
Modules = [WaterLily]
Pages   = ["parallel.jl"]
Order   = [:type, :function, :macro, :constant]
```
