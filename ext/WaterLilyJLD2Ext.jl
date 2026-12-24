module WaterLilyJLD2Ext

using JLD2, WaterLily
import WaterLily: save!, load!
using WaterLily: SVector, loc, interp, CFL, nghost

"""
    save!(fname, sim::AbstractSimulation; dir="./")

Save the flow pressure and velocity arrays, the time `t` and the number of time steps `it` into a JLD2-formatted binary file (HDF5 compatible).
"""
save!(fname::String, sim::AbstractSimulation; dir="./") = jldsave(
    joinpath(dir, fname);
    p=Array(sim.flow.p),
    u=Array(sim.flow.u),
    t=sim.clock.t,
    it=sim.clock.it,
    nghost
)

"""
    save!(fname, meanflow::MeanFlow; dir="./")

Save the `meanflow::MeanFlow` time-averaged pressure, velocity, velocity-squared, and time arrays into a JLD2-formatted binary file (HDF5 compatible).
"""
save!(fname, meanflow::MeanFlow; dir="./") = jldsave(
    joinpath(dir, fname);
    P=Array(meanflow.P),
    U=Array(meanflow.U),
    UU=isnothing(meanflow.UU) ? nothing : Array(meanflow.UU),
    t=meanflow.t,
    nghost
)

"""
    load!(sim::AbstractSimulation; fname="WaterLily.jld2", dir="./", scale=1)

Load pressure, velocity, time and number of time steps from a JLD2-formatted binary file, interpolated
onto the grid of `sim.flow` when its resolution is `scale` times the stored one or its domain is larger.
"""
function load!(sim::AbstractSimulation, ::Val{:jld2}; fname="WaterLily.jld2", dir="./", scale=1, kwargs...)
    flow = sim.flow
    jldopen(joinpath(dir, fname)) do obj
        check_ghosts(obj)
        sz, p = size(flow.p), obj["p"]
        check_sizes(sz, size(p), scale)
        regrid!(flow.p, p, sz, scale)
        regrid!(flow.u, obj["u"], sz, scale)
        Δt = CFL(flow)
        sim.clock = typeof(sim.clock)(scale*obj["t"], obj["it"], Δt, Δt)
    end
    sim
end

"""
    load!(meanflow::MeanFlow; fname="WaterLilyMean.jld2", dir="./", scale=1)

Load time-averaged pressure, velocity, velocity-square, and time arrays from a JLD2-formatted binary file,
interpolated as in `load!(flow::AbstractFlow)`.
"""
function load!(meanflow::MeanFlow; fname="WaterLilyMean.jld2", dir="./", scale=1, kwargs...)
    jldopen(joinpath(dir, fname)) do obj
        check_ghosts(obj)
        sz, P = size(meanflow.P), obj["P"]
        check_sizes(sz, size(P), scale)
        regrid!(meanflow.P, P, sz, scale)
        regrid!(meanflow.U, obj["U"], sz, scale)
        isnothing(meanflow.UU) || regrid!(meanflow.UU, obj["UU"], sz, scale)
        empty!(meanflow.t)
        push!(meanflow.t, (scale .* obj["t"])...)
    end
    meanflow
end
function check_ghosts(obj) # files from before v2.0 have no `nghost` and one ghost
    n = haskey(obj, "nghost") ? obj["nghost"] : 1
    n == nghost || error("This file has $n ghost cell(s) per side and WaterLily $(pkgversion(WaterLily)) uses $nghost: load it with the WaterLily version that wrote it.")
end
check_sizes(a, b, s) = s == 1 && a != b && @warn "Saved grid size $b differs from request size $a; interpolating."

function regrid!(a, b, sz, scale)
    size(a) == size(b) && scale == 1 && return copyto!(a, b)
    T, N = eltype(a), length(sz)
    b = copyto!(similar(a, size(b)), b)
    for c in CartesianIndices(size(b)[N+1:end])
        s, r = SVector{N,T}(count(==(d), Tuple(c))/2max(1, length(c)) for d in 1:N), inv(T(scale))
        x(I) = (loc(0, I, eltype(s)) - s) * r + s
        view(a, ntuple(_ -> :, N)..., c) .= interp.(x.(CartesianIndices(sz)), Ref(view(b, ntuple(_ -> :, N)..., c)))
    end
    a
end

end # module
