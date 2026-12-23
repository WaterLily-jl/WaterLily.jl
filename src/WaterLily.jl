module WaterLily

using DocStringExtensions, Printf

abstract type AbstractSimulation end

include("core.jl")
export BC!,@inside,inside,δ,loc,@log,set_backend,backend

using Reexport
@reexport using KernelAbstractions: @kernel,@index,get_backend

include("Poisson.jl")
export AbstractPoisson,Poisson,solver!,mult!,L₂

include("MultiLevelPoisson.jl")
export MultiLevelPoisson,solver!,mult!

include("Flow.jl")
export AbstractFlow,Flow,mom_step!,quick,cds,apply!

include("Body.jl")
export AbstractBody,measure_sdf!

include("AutoBody.jl")
export AutoBody,measure,sdf,+,-

include("Metrics.jl")
export MeanFlow,update!,uu!,uu

include("util.jl")

include("les.jl")
export sgs!,smagorinsky,vreman,wale,wall_slip!,wall_stress!

include("RigidMap.jl")
export RigidMap,setmap

"""
    check_fn(f,N,T,nargs)

Check a user-supplied BC/IC function `f(i,x)` or `f(i,x,t)` has `nargs`
arguments and is type-stable, returning `T` for every `i in 1:N`. No-op if
`f` is not a `Function`.
"""
check_fn(f,N,T,nargs) = nothing
function check_fn(f::Function,N,T,nargs)
    @assert first(methods(f)).nargs==nargs+1 "$f signature needs $nargs arguments"
    @assert all(typeof.(ntuple(i->f(i,xtargs(Val{}(nargs),N,T)...),N)).==T) "$f is not type stable"
end
xtargs(::Val{2},N,T) = (zeros(SVector{N,T}),)
xtargs(::Val{3},N,T) = (zeros(SVector{N,T}),zero(T))

"""
    Clock{T,Tt}

Time of a simulation: `t` (current time, accumulated in `Tt = promote_type(Float64,T)`), `it` (number of
time steps taken), `Δt` (size of the next time step) and `Δt⁰` (size of the last one), with `T` the element
type of the flow. `tick(clock,Δt)` returns the clock after one more step of size `Δt`,
and `time(clock)` returns `t` converted to `T`.
"""
struct Clock{T,Tt}
    t  :: Tt  # current time, accumulated in promote_type(Float64,T)
    it :: Int # number of time steps taken
    Δt :: T   # next time step
    Δt⁰:: T   # last time step
end
Clock(Δt::T) where T = Clock(zero(promote_type(Float64,T)),0,Δt,Δt)
tick(c::Clock{T},Δt) where T = Clock(c.t+c.Δt,c.it+1,convert(T,Δt),c.Δt)
time(c::Clock{T}) where T = convert(T,c.t)

"""
    Simulation(dims::NTuple, uBC::Union{NTuple,Function}, L::Number;
               U=nothing, Δt=0.25, ν=0., ϵ=1, g=nothing,
               u0=nothing, perdir=(), exitBC=false, λ=quick,
               body::AbstractBody=NoBody(),
               T=Float32, mem=Array,
               flow_ctor=(dims,uBC;kw...)->Flow(dims,uBC;kw...),
               pois_ctor=flow->MultiLevelPoisson(flow.p,flow.μ₀,flow.σ;perdir))

Constructor for a WaterLily.jl simulation:

  - `dims`: Simulation domain dimensions.
  - `uBC`: Velocity field applied to boundary and acceleration conditions.
        Define a `Tuple` for constant BCs, or a `Function` for space and time varying BCs `uBC(i,x,t)`.
  - `L`: Simulation length scale.
  - `U`: Simulation velocity scale. Required if using `uBC::Function`.
  - `Δt`: Initial time step.
  - `ν`: Scaled viscosity (`Re=UL/ν`).
  - `g`: Domain acceleration, `g(i,x,t)=duᵢ/dt`
  - `ϵ`: BDIM kernel width.
  - `perdir`: Domain periodic boundary condition in the `(i,)` direction.
  - `λ`: Convective interpolation scheme `λ(u,c,d)` (upstream, central, downstream), e.g. `quick` (default),
        `cds`, or `vanLeer`.
  - `u0`: Velocity field applied to the initial condition.
        Define a Tuple for homogeneous (per direction) IC, or a `Function` for space varying IC `u0(i,x)`.
  - `exitBC`: Convective exit boundary condition in the `i=1` direction.
  - `body`: Immersed geometry.
  - `T`: Array element type.
  - `mem`: memory location. `Array`, `CuArray`, `ROCm` to run on CPU, NVIDIA, or AMD devices, respectively.
  - `flow_ctor`: Factory callable `(dims, uBC; kw...) -> AbstractFlow` to substitute a custom flow type.
        Used by downstream packages (e.g. LilyPad.jl) to inject a custom `AbstractFlow` subtype.
  - `pois_ctor`: Factory callable `flow -> AbstractPoisson` to substitute a custom Poisson solver.
        Called after `flow_ctor` with the constructed flow as argument.
        Used by downstream packages (e.g. BiotSavartBCs.jl) to inject a custom `AbstractPoisson` subtype.

The `Simulation` type is parametric in the types of its fields, so a field can only be reassigned in place
(e.g. `sim.body = setmap(sim.body; θ)`) with a value of the same type. To swap a field for one of a different
type, such as a `flow` with a new `uBC` function, use `sim = WaterLily.setproperties(sim; flow)`, which does not copy the arrays.
The `Simulation` keeps the time in `sim.clock`, a [`Clock`](@ref) that `sim_step!` replaces after each step.

See the repository [WaterLily-Examples](https://github.com/WaterLily-jl/WaterLily-Examples) for more examples.
"""
mutable struct Simulation{F<:AbstractFlow, B<:AbstractBody, P<:AbstractPoisson, TU<:Number, TL<:Number, Tϵ<:Number, C<:Clock} <: AbstractSimulation
    U :: TU # velocity scale
    L :: TL # length scale
    ϵ :: Tϵ # kernel width
    flow :: F
    body :: B
    pois :: P
    clock :: C
    function Simulation(dims::NTuple{N}, uBC, L::Number;
                        Δt=0.25, ν=0., g=nothing, U=nothing, ϵ=1, perdir=(),
                        u0=nothing, exitBC=false, λ=quick, body::AbstractBody=NoBody(),
                        flow_ctor=(dims,uBC;kw...)->Flow(dims,uBC;kw...),
                        pois_ctor=flow->MultiLevelPoisson(flow.p,flow.μ₀,flow.σ;perdir),
                        T=Float32, mem=Array) where N
        @assert !(isnothing(U) && isa(uBC,Function)) "`U` (velocity scale) must be specified if boundary conditions `uBC` is a `Function`"
        isnothing(U) && (U = √sum(abs2,uBC))
        check_fn(uBC,N,T,3); check_fn(g,N,T,3); check_fn(u0,N,T,2)
        flow = flow_ctor(dims,uBC;u0,ν,g,λ,T,mem,perdir,exitBC)
        ϵ = T(ϵ); measure!(flow,body;ϵ)
        Simulation(U,L,ϵ,flow,body,pois_ctor(flow),Clock(T(Δt)))
    end
    # field-wise constructor: lets `setproperties(sim; flow)` swap a field for one of a different type
    Simulation(U::Number,L::Number,ϵ::Number,flow::AbstractFlow,body::AbstractBody,pois::AbstractPoisson,clock::Clock) =
        new{typeof(flow),typeof(body),typeof(pois),typeof(U),typeof(L),typeof(ϵ),typeof(clock)}(U,L,ϵ,flow,body,pois,clock)
end

"""
    time(sim::AbstractSimulation)

Current simulation time, converted to the element type of the flow (`sim.clock.t` holds it in `promote_type(Float64,T)`).
"""
time(sim::AbstractSimulation) = time(sim.clock)
"""
    sim_time(sim::AbstractSimulation)

Return the current dimensionless time of the simulation `tU/L`
where `t` is the flow time, and `U`,`L` are the simulation velocity and length
scales.
"""
sim_time(sim::AbstractSimulation) = time(sim)*sim.U/sim.L

"""
    sim_step!(sim::AbstractSimulation,t_end;remeasure=true,max_steps=typemax(Int),verbose=false,
        udf=nothing,poisson_kwargs=(;),kwargs...)

Integrate the simulation `sim` up to dimensionless time `t_end`.
If `remeasure=true`, the body is remeasured at every time step. Can be set to `false` for static geometries to speed up simulation.
`remeasure` can also be a function `f(sim,t)`, called before every step in place of `measure!(sim,t)`, with `t` the end of the step.
Use it to update the body, for example from the fluid forces, and then call `measure!(sim,t)`.
A user-defined function `udf` can be passed to arbitrarily modify the `::AbstractFlow` during the predictor and corrector steps.
Keyword arguments of `udf` are passed through `sim_step!`, while `poisson_kwargs` (e.g. `(;tol=1e-4,itmx=10)`) go to the pressure `solver!`.
"""
function sim_step!(sim::AbstractSimulation,t_end;remeasure=true,max_steps=typemax(Int),verbose=false,
        udf=nothing,poisson_kwargs=(;),kwargs...)
    it₀ = sim.clock.it
    while sim_time(sim) < t_end && sim.clock.it - it₀ < max_steps
        sim_step!(sim; remeasure, udf, poisson_kwargs, kwargs...)
        verbose && sim_info(sim)
    end
end
function sim_step!(sim::AbstractSimulation;remeasure=true,udf=nothing,poisson_kwargs=(;),kwargs...)
    remeasure!(sim,remeasure,time(sim)+sim.clock.Δt)
    Δt = mom_step!(sim.flow, sim.pois, sim.clock.t, sim.clock.Δt; udf, poisson_kwargs, kwargs...)
    sim.clock = tick(sim.clock, Δt)
    nothing
end
remeasure!(sim,remeasure::Bool,t) = remeasure && measure!(sim,t)
remeasure!(sim,f,t) = f(sim,t)

"""
    measure!(sim::AbstractSimulation,t=time(sim)+sim.clock.Δt)

Measure a dynamic `body` to update the `flow` and `pois` coefficients. The default `t` is the end of the next time step.
"""
function measure!(sim::AbstractSimulation,t=time(sim)+sim.clock.Δt)
    measure!(sim.flow,sim.body;t,ϵ=sim.ϵ)
    update!(sim.pois)
end

"""
    sim_info(sim::AbstractSimulation)
Prints information on the current state of a simulation.
"""
sim_info(sim::AbstractSimulation) = @printf "tU/L=%.4f, Δt=%.3f\n" sim_time(sim) sim.clock.Δt

"""
    perturb!(sim::AbstractSimulation; noise=0.1)
Perturb the velocity field of a simulation with `noise` level with respect to velocity scale `U`,
then reapply the boundary conditions.
"""
function perturb!(sim::AbstractSimulation; noise=0.1)
    (;u,f,uBC,exitBC,perdir) = sim.flow; T = eltype(u)
    copyto!(f,randn(T,size(u)))
    u .+= T(noise*sim.U).*f
    BC!(u,uBC,exitBC,perdir,time(sim))
end

export AbstractSimulation,Simulation,sim_step!,sim_time,measure!,sim_info,perturb!

# defaults JLD2 and VTK I/O functions
function load!(sim::AbstractSimulation; kwargs...)
    fname = get(Dict(kwargs), :fname, "WaterLily.jld2")
    ext = split(fname, ".")[end] |> Symbol
    vtk_loaded = !isnothing(Base.get_extension(WaterLily, :WaterLilyReadVTKExt))
    jld2_loaded = !isnothing(Base.get_extension(WaterLily, :WaterLilyJLD2Ext))
    ext == :pvd && (@assert vtk_loaded "WriteVTK must be loaded to save .pvd data.")
    ext == :jdl2 && (@assert jld2_loaded "JLD2 must be loaded to save .jld2 data.")
    load!(sim, Val{ext}(); kwargs...)
end
function save! end
function vtkWriter end
function default_attrib end
function pvd_collection end
export load!, save!, vtkWriter, default_attrib

# default Plots functions
function flood end
function addbody end
function body_plot! end
function sim_gif! end
function plot_logger end
# export
export flood,addbody,body_plot!,sim_gif!,plot_logger

# default Makie functions
function viz! end
function viz_step! end
function get_body end
function plot_body_obs! end
function isosurface_mesh end
# hook set by Pathlines.jl in its __init__, so viz! draws pathlines when Pathlines is loaded
const _pathlines_viz_hook = Ref{Union{Nothing,Function}}(nothing)
# export
export viz!, viz_step!, get_body, plot_body_obs!

# Check number of threads when loading WaterLily
"""
    check_nthreads()

Check the number of threads available for the Julia session that loads WaterLily.
Called from `__init__`; skipped during package precompilation (which always runs with one thread).
A warning is shown when running in serial (JULIA_NUM_THREADS=1) with KernelAbstractions enabled.
"""
function check_nthreads()
    Base.generating_output() && return nothing
    if backend == "KernelAbstractions" && Threads.nthreads() == 1
        @warn """
        Using WaterLily in serial (ie. JULIA_NUM_THREADS=1) is not recommended because it defaults to serial CPU execution.
        Use JULIA_NUM_THREADS=auto, or any number of threads greater than 1, to allow multi-threading in CPU backends.
        For a low-overhead single-threaded CPU only backend set: WaterLily.set_backend("SIMD")
        """
    end
end

__init__() = check_nthreads()

end # module
