```@meta
CurrentModule = WaterLily
```

# Flow metrics

These are the functions that turn a flow field into a number. Most are *cell-wise*: they take a
`CartesianIndex` and the velocity field and return the value at that cell, so they are used
inside an [`@inside`](@ref) loop writing into a scratch array (usually `sim.flow.σ`).

The forces and moments are the exception: they integrate over the immersed surface and return a
vector directly.

## Forces and moments

Surface integrals over the immersed body, computed from the same kernel moments the solver uses
to apply the no-slip condition. `pressure_force(sim)` and friends take the force on the whole of
`sim.body`; pass a flow and a sub-body to get the force on one part of a composite geometry.
`total_force` and `total_moment` instead sum the momentum the body gives the cells within `sim.ϵ` of
it, so they include the wall shear that the band integrals of the stress underestimate.

```@autodocs
Modules = [WaterLily]
Pages   = ["Metrics.jl"]
Filter  = f -> nameof(f) in (:pressure_force, :viscous_force, :total_force,
    :pressure_moment, :viscous_moment, :total_moment, :total_force_and_moment, :nds, :τ,
    :sumdims)
Order   = [:function]
```

## Velocity gradients, vorticity and vortex criteria

Cell-wise quantities derived from the velocity field and its gradient.

```@autodocs
Modules = [WaterLily]
Pages   = ["Metrics.jl"]
Filter  = f -> nameof(f) in (:ke, :∂, :S, :curl, :ω, :ω_mag, :ω_θ, :λ₂, :helicity, :shiftDir)
Order   = [:function]
```

## Time averaging

A [`MeanFlow`](@ref) accumulates the running mean of the pressure and the velocity as the
simulation steps and, with `uu_stats=true`, of the velocity products ``u_i u_j`` too, from which
`uu` returns the Reynolds stresses. Both tensors are symmetric and stored packed, one field per
distinct component, indexed by [`sym`](@ref) and placed on the grid by [`uu_at`](@ref).

```@autodocs
Modules = [WaterLily]
Pages   = ["Metrics.jl"]
Filter  = f -> !(f isa Function) || !(nameof(f) in (:pressure_force, :viscous_force,
    :total_force, :pressure_moment, :viscous_moment, :total_moment, :total_force_and_moment,
    :nds, :τ, :sumdims, :ke, :∂, :S, :curl, :ω, :ω_mag, :ω_θ, :λ₂, :helicity, :shiftDir))
Order   = [:type, :function, :macro, :constant]
```
