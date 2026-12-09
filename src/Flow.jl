@inline ∂(a,I::CartesianIndex{d},f::AbstractArray{T,d}) where {T,d} = @inbounds f[I]-f[I-δ(a,I)]
@inline ∂(a,I::CartesianIndex{m},u::AbstractArray{T,n}) where {T,n,m} = @inbounds u[I+δ(a,I),a]-u[I,a]
@inline ϕ(a,I,f) = @inbounds (f[I]+f[I-δ(a,I)])/2
@fastmath @inline quick(u,c,d) = median((5c+2d-u)/6,c,median(10c-9u,c,d))
@fastmath @inline vanLeer(u,c,d) = (c≤min(u,d) || c≥max(u,d)) ? c : c+(d-c)*(c-u)/(d-u)
@fastmath @inline cds(u,c,d) = (c+d)/2

@inline ϕu(a,I,f,u,λ) = (p = u>0; @inbounds u*λ(ifelse(p,f[I-2δ(a,I)],f[I+δ(a,I)]),ifelse(p,f[I-δ(a,I)],f[I]),ifelse(p,f[I],f[I-δ(a,I)])))
@inline ϕuP(a,Ip,I,f,u,λ) = (p = u>0; @inbounds u*λ(ifelse(p,f[Ip],f[I+δ(a,I)]),ifelse(p,f[I-δ(a,I)],f[I]),ifelse(p,f[I],f[I-δ(a,I)])))
@inline ϕuL(a,I,f,u,λ) = @inbounds u*ifelse(u>0,ϕ(a,I,f),λ(f[I+δ(a,I)],f[I],f[I-δ(a,I)]))
@inline ϕuR(a,I,f,u,λ) = @inbounds u*ifelse(u<0,ϕ(a,I,f),λ(f[I-2δ(a,I)],f[I-δ(a,I)],f[I]))

@fastmath @inline function div(I::CartesianIndex{m},u) where {m}
    init=zero(eltype(u))
    for i in 1:m
     init += @inbounds ∂(i,I,u)
    end
    return init
end
@fastmath @inline function μddn(I::CartesianIndex{np1},μ,f) where np1
    s = zero(eltype(f))
    for j ∈ 1:np1-1
        s+= @inbounds μ[I,j]*(f[I+δ(j,I)]-f[I-δ(j,I)])
    end
    return s/2
end
@fastmath @inline median(a,b,c) = max(min(a,b),min(max(a,b),c))

"""
    conv_diff!(r,u,Φ,λ;ν=0.1,perdir=())

Accumulate the convective and diffusive momentum flux of the Navier-Stokes equations

    r = (u⋅∇)u - ν∇²u

for the velocity field `u` into `r`.

- `r`: convective and viscous force vector, overwritten.
- `u`: velocity field to take the fluxes of.
- `Φ`: dummy work array.
- `λ`: convective interpolation scheme `λ(u,c,d)`, e.g. `quick`, `cds` or `vanLeer`.
- `ν`: kinematic viscosity.
- `perdir`: tuple of periodic directions.
"""
function conv_diff!(r,u,Φ,λ::F;ν=0.1,perdir=()) where {F}
    fill!(r,zero(eltype(r)))
    N,n = size_u(u)
    for j ∈ 1:n
        for i ∈ 1:n # inner cells
            @loop (Φ[I] = flux(j,CI(I,i),u,ν,λ); r[I,i] += Φ[I]) over I ∈ inside_u(N,j)
            @loop r[I-δ(j,I),i] -= Φ[I] over I ∈ inside_u(N,j)
        end
        boundaries!(r,u,ν,j,N,λ,boundary_type(j,perdir))
    end
end
@fastmath @inline function flux(j,Ii,u,ν,λ,c=ϕu,Ip...)
    I,i = Base.front(Ii),last(Ii)
    c(j,Ip...,Ii,u,ϕ(i,CI(I,j),u),λ) - ν*∂(j,Ii,u)
end

# Boundary types of the fluxes on the domain faces normal to `j`
struct Neumann end
struct Periodic end
boundary_type(j,perdir) = j in perdir ? Periodic() : Neumann()

# Fluxes on domain boundaries normal to `j`
function boundaries!(r,u,ν,j,N,λ,bc)
    R = CartesianIndices((ntuple(k -> k==j ? (2:2) : (2:N[k]), length(N))...,1:length(N)))
    Nj = N[j]
    @loop boundary!(r,Ii,u,ν,j,Nj,λ,bc) over Ii ∈ face(R,j)
end
@fastmath @inline function boundary!(r,Ii,u,ν,j,N,λ,bc)
    @inbounds r[Ii] += face_flux(j,Ii,u,ν,λ,N,bc)
    @inbounds r[CIj(j,Ii,N-1)] -= face_flux(j,CIj(j,Ii,N),u,ν,λ,N,bc)
end
# The flux through face `j` of `Ii` that `conv_diff!` uses, with the domain forms on faces 2 and N
@inline face_flux(j,Ii,u,ν,λ,N,::Neumann) = Ii[j]==2 ? flux(j,Ii,u,ν,λ,ϕuL) : Ii[j]==N ? flux(j,Ii,u,ν,λ,ϕuR) : flux(j,Ii,u,ν,λ)
@inline function face_flux(j,Ii,u,ν,λ,N,::Periodic)
    Ii = Ii[j]==N ? CIj(j,Ii,2) : Ii
    Ii[j]==2 ? flux(j,Ii,u,ν,λ,ϕuP,CIj(j,Ii,N-2)) : flux(j,Ii,u,ν,λ)
end

"""
    accelerate!(r,t,g,U)

Accounts for applied and reference-frame acceleration using `rᵢ += g(i,x,t)+dU(i,x,t)/dt`
"""
accelerate!(r,t,g,U) = accelerate!(r,t,acceleration(g,U))
accelerate!(r,t,::Nothing) = nothing
accelerate!(r,t,f::Function) = @loop r[Ii] += f(last(Ii),loc(Ii,eltype(r)),t) over Ii ∈ CartesianIndices(r)
acceleration(::Nothing,::Union{Nothing,Tuple}) = nothing
acceleration(g::Function,::Union{Nothing,Tuple}) = g
acceleration(::Nothing,U::Function) = (i,x,t)->derivative(τ->U(i,x,τ),t)
acceleration(g::Function,U::Function) = (i,x,t)->g(i,x,t)+derivative(τ->U(i,x,τ),t)

"""
    apply!(f, c)

Apply a vector function `f(i,x)` to the faces of a uniform staggered array `c` or
a function `f(x)` to the center of a uniform array `c`.
"""
apply!(f,c) = hasmethod(f,Tuple{Int,CartesianIndex}) ? applyV!(f,c) : applyS!(f,c)
applyV!(f,c) = @loop c[Ii] = f(last(Ii),loc(Ii,eltype(c))) over Ii ∈ CartesianIndices(c)
applyS!(f,c) = @loop c[I] = f(loc(0,I,eltype(c))) over I ∈ CartesianIndices(c)

ic_function(uBC::Function) = (i,x)->uBC(i,x,0)
ic_function(uBC) = (i,x)->uBC[i]

"""
    ic_kwarg(u0, uλ)

Resolve the initial-condition keyword argument. `uλ` is the deprecated name for `u0`:
if it is supplied a deprecation warning is emitted and its value is used only when `u0`
is not given. Returns the effective initial condition (possibly `nothing`).

Remove this function in WL 2.0
"""
function ic_kwarg(u0, uλ)
    isnothing(uλ) && return u0
    @warn "The `uλ` keyword argument is deprecated and will be removed in a future release. Use `u0` instead." maxlog=1
    isnothing(u0) ? uλ : u0
end

abstract type AbstractFlow{D,T} end
"""
    Flow{D::Int, T::Float, Sf<:AbstractArray{T,D}, Vf<:AbstractArray{T,D+1}, Tf<:AbstractArray{T,D+2}, Lf, P<:NTuple, UBC<:Union{NTuple{D,Number},Function}, G<:Union{Function,Nothing}, Tt}

Composite type for a multidimensional immersed boundary flow simulation.

Flow solves the unsteady incompressible [Navier-Stokes equations](https://en.wikipedia.org/wiki/Navier%E2%80%93Stokes_equations) on a Cartesian grid.
Solid boundaries are modelled using the [Boundary Data Immersion Method](https://eprints.soton.ac.uk/369635/).
The primary variables are the scalar pressure `p` (an array of dimension `D`)
and the velocity vector field `u` (an array of dimension `D+1`).
The time is kept in the scalars `t` (current time), `it` (number of time steps taken),
`Δt` (size of the next time step) and `Δt⁰` (size of the last time step), which `mom_step!` updates;
they are the only fields that can be reassigned, all others are `const`.
`t` is accumulated in `Tt = promote_type(Float64,T)` (`Float64` for `T=Float32`, a `Float64`-valued
`Dual` for a `Dual` `T`), and `time(flow)` converts it back to `T` for the kernels.
"""
mutable struct Flow{D, T, Sf<:AbstractArray{T}, Vf<:AbstractArray{T}, Tf<:AbstractArray{T}, Lf, P<:NTuple, UBC<:Union{NTuple{D,Number},Function}, G<:Union{Function,Nothing}, Tt} <: AbstractFlow{D,T}
    # Fluid fields
    const u :: Vf # velocity vector field
    const u⁰:: Vf # previous velocity
    const f :: Vf # force vector
    const p :: Sf # pressure scalar field
    const σ :: Sf # divergence scalar
    # BDIM fields
    const V :: Vf # body velocity vector
    const μ₀:: Vf # zeroth-moment vector
    const μ₁:: Tf # first-moment tensor field
    # Non-fields
    const uBC :: UBC # domain boundary values/function
    Δt :: T # next time step
    Δt⁰:: T # last time step
    t :: Tt # current time, accumulated in promote_type(Float64,T)
    it :: Int # number of time steps taken
    const ν :: T # kinematic viscosity
    const g :: G # acceleration field function
    const exitBC :: Bool # Convection exit
    const perdir :: P # tuple of periodic direction
    const λ :: Lf # convective scheme λ(u,c,d); a type parameter so conv_diff!'s kernel specializes on it
    function Flow(N::NTuple{D}, uBC; mem=Array, Δt=0.25, ν=0., g=nothing,
            u0=nothing, uλ=nothing, perdir=(), exitBC=false, λ=quick, T=Float32) where D
        u0 = ic_kwarg(u0, uλ) # to be removed in v2.0
        uBC isa Tuple && (uBC = T.(uBC)) # same type for all components: `uBC[i]` must be type-stable in GPU kernels
        Ng = N .+ 2
        Nd = (Ng..., D)
        isnothing(u0) && (u0 = ic_function(uBC))
        b = get_backend(mem([zero(T)])) # the device of `mem`; the fields are allocated with `zeros_on`
        u = zeros_on(b,T,Nd)
        isa(u0, Function) ? apply!(u0, u) : apply!(ic_function(T.(u0)), u)
        BC!(u,uBC,exitBC,perdir); exitBC!(u,u,zero(T))
        u⁰ = copyto!(zeros_on(b,T,Nd),u)
        fv, p, σ = zeros_on(b,T,Nd), zeros_on(b,T,Ng), zeros_on(b,T,Ng)
        V, μ₀, μ₁ = zeros_on(b,T,Nd), ones_on(b,T,Nd), zeros_on(b,T,(Ng...,D,D))
        BC!(μ₀,ntuple(zero, D),false,perdir)
        Tt = promote_type(Float64,T)
        new{D,T,typeof(p),typeof(u),typeof(μ₁),typeof(λ),typeof(perdir),typeof(uBC),typeof(g),Tt}(u,u⁰,fv,p,σ,V,μ₀,μ₁,uBC,T(Δt),T(Δt),zero(Tt),0,T(ν),g,exitBC,perdir,λ)
    end
    # field-wise constructor: lets `setproperties(flow; uBC)` swap non-field values without reallocating the fields
    function Flow(u,u⁰,f,p,σ,V,μ₀,μ₁,uBC,Δt,Δt⁰,t,it,ν,g,exitBC,perdir,λ)
        uBC isa Tuple && (uBC = eltype(p).(uBC)) # same type-stability requirement as above
        new{ndims(p),eltype(p),typeof(p),typeof(u),typeof(μ₁),typeof(λ),typeof(perdir),typeof(uBC),typeof(g),typeof(t)}(u,u⁰,f,p,σ,V,μ₀,μ₁,uBC,Δt,Δt⁰,t,it,ν,g,exitBC,perdir,λ)
    end
end

"""
    mom_step!(a::AbstractFlow,b::AbstractPoisson;udf=nothing,kwargs...)

Integrate the `Flow` one time step using the [Boundary Data Immersion Method](https://eprints.soton.ac.uk/369635/)
and the `AbstractPoisson` pressure solver to project the velocity onto an incompressible flow.
`kwargs` are passed to `udf` and `poisson_kwargs` to `solver!`.
"""
@fastmath function mom_step!(a::AbstractFlow,b::AbstractPoisson;udf=nothing,poisson_kwargs=(;),kwargs...)
    copyto!(a.u⁰,a.u); fill!(a.u,0); t₀ = time(a); t₁ = t₀+a.Δt
    # predictor u → u'
    @log "p"
    mom_predict!(a,t₀,t₁;udf,kwargs...)
    mom_project!(a,b,1,t₁;poisson_kwargs...)
    # corrector u → u¹
    @log "c"
    mom_correct!(a,t₁;udf,kwargs...)
    mom_project!(a,b,2,t₁;poisson_kwargs...)
    a.t, a.it, a.Δt⁰ = a.t+a.Δt, a.it+1, a.Δt
    a.Δt = CFL(a)
end

"""
    time(a::AbstractFlow{D,T})

Current flow time, converted to `T` (`a.t` holds it in `promote_type(Float64,T)`).
"""
time(a::AbstractFlow{D,T}) where {D,T} = convert(T,a.t)

function BDIM!(a::AbstractFlow,s=1)
    @loop a.f[Ii] = a.u⁰[Ii]+a.Δt*a.f[Ii]-a.V[Ii] over Ii in CartesianIndices(a.f)
    @loop a.u[Ii] = (a.u[Ii]+(μddn(Ii,a.μ₁,a.f)+a.V[Ii]+a.μ₀[Ii]*a.f[Ii]))/s over Ii ∈ inside_u(size(a.p))
end

"""
    mom_predict!(a::AbstractFlow, t₀, t₁; udf=nothing, kwargs...)

Predictor phase of `mom_step!`: advect under `u⁰` with the convective scheme `a.λ` and apply BDIM.
`t₀` and `t₁` are the start and end times of the step; the domain BCs are enforced at `t₁`
by `mom_project!`.
"""
function mom_predict!(a::AbstractFlow, t₀, t₁; udf=nothing, kwargs...)
    conv_diff!(a.f,a.u⁰,a.σ,a.λ;ν=a.ν,perdir=a.perdir)
    udf!(a,udf,a.u⁰,t₀; kwargs...) # advect with u⁰
    accelerate!(a.f,t₀,a.g,a.uBC)
    BDIM!(a)
end

"""
    mom_correct!(a::AbstractFlow, t; udf=nothing, kwargs...)

Corrector phase of `mom_step!`: advect under the projected `u` with the convective scheme `a.λ`,
apply BDIM and blend with the trapezoidal weight.
"""
function mom_correct!(a::AbstractFlow, t; udf=nothing, kwargs...)
    conv_diff!(a.f,a.u,a.σ,a.λ;ν=a.ν,perdir=a.perdir)
    udf!(a,udf,a.u,t; kwargs...) # advect with projected a.u
    accelerate!(a.f,t,a.g,a.uBC)
    BDIM!(a,2)
end
scale_u!(a::AbstractFlow{D,T},s) where {D,T} = (s=T(s); @loop a.u[Ii] *= s over Ii ∈ inside_u(size(a.p)))

"""
    mom_project!(a::AbstractFlow, b::AbstractPoisson, w::Int, t; kwargs...)

Projection phase of `mom_step!`: solve the pressure Poisson equation, correct
the velocity by `Δt/w·∇p`, and enforce BCs at time `t`. `w=1` in the predictor and `w=2`
in the corrector. On return `a.u` is divergence-free and BC-consistent. `kwargs` are passed to `solver!`.
"""
function mom_project!(a::AbstractFlow, b::AbstractPoisson, w::Int, t; kwargs...)
    BC!(a.u,a.uBC,a.exitBC,a.perdir,t)             # BC MUST be at t₁
    w==1 && a.exitBC && exitBC!(a.u,a.u⁰,a.Δt)     # convective exit, predictor (w=1) only
    dt = a.Δt/w; b.x .*= dt                        # initial pressure solution
    @inside b.z[I] = project_source(I,a.u,a.V,b.L)
    solver!(b; kwargs...)
    for i ∈ 1:ndims(a.p)  # apply solution and unscale to recover pressure
        @loop a.u[I,i] -= b.L[I,i]*∂(i,I,b.x) over I ∈ inside(b.x)
    end
    b.x ./= dt
    BC!(a.u,a.uBC,a.exitBC,a.perdir,t)
end

function CFL(a::AbstractFlow;Δt_max=10)
    fill!(a.σ,0) # the ghosts hold scratch values (such as the fluxes of conv_diff!)
    @inside a.σ[I] = flux_out(I,a.u)
    min(Δt_max,inv(maximum(a.σ)+5a.ν))
end
@fastmath @inline function flux_out(I::CartesianIndex{d},u) where {d}
    s = z = zero(eltype(u))
    for i in 1:d
        s += @inbounds(max(z,u[I+δ(i,I),i])+max(z,-u[I,i]))
    end
    return s
end

"""
    udf!(flow::AbstractFlow,udf::Function,u,t)

User defined function using `udf::Function` to operate on `flow::AbstractFlow` during the
predictor and corrector step, in sync with time `t`. `u` is the velocity field the convective
flux is evaluated on in that phase (`a.u⁰` in the predictor, `a.u` in the corrector).
A `udf` that needs the advecting velocity (eg. SGS) should use `force!(flow,u,t; kwargs...)`.
Keyword arguments must be passed to `sim_step!` for them to be carried over the actual call.
"""
udf!(flow,::Nothing,u,t; kwargs...) = nothing
udf!(flow,force!::Function,u,t; kwargs...) =
    applicable(force!,flow,u,t) ? force!(flow,u,t; kwargs...) : force!(flow,t; kwargs...)
