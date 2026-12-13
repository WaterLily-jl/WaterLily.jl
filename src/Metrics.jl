using StaticArrays

# utilities
# Each f(i) gets a call-site @inline, which ntuple's internal calls cannot take
Base.@propagate_inbounds @inline _tuple_inl(f,::Val{0}) = ()
Base.@propagate_inbounds @inline _tuple_inl(f,::Val{N}) where N = (_tuple_inl(f,Val(N-1))...,@inline f(N))
Base.@propagate_inbounds @inline fSV(f,n) = SVector(_tuple_inl(f,Val(n)))
Base.@propagate_inbounds @inline @fastmath fsum(f,n) = sum(ntuple(f,n))
norm2(x) = √(x'*x)
"""
    shiftDir(d,D,i)

Shift the index of direction `d` to `i` steps away in dimension space of `D`.
So `shiftDir(1,3,2) = 3`, `shiftDir(1,4,-1) = 4`
"""
shiftDir(d,D,i) = mod(d+i-1,D)+1
Base.@propagate_inbounds @fastmath function permute(f,i)
    j,k = shiftDir(i,3,1), shiftDir(i,3,2)
    @inline f(j,k)-f(k,j)
end
×(a,b) = fSV(i->permute((j,k)->a[j]*b[k],i),3)
@fastmath @inline function dot(a,b)
    init=zero(eltype(a))
    @inbounds for ij in eachindex(a)
     init += a[ij] * b[ij]
    end
    return init
end

"""
    ke(I::CartesianIndex,u,U=0)

Compute ``½∥𝐮-𝐔∥²`` at center of cell `I` where `U` can be used
to subtract a background flow (by default, `U=0`).
"""
ke(I::CartesianIndex{m},u,U=fSV(zero,m)) where m = fsum(m) do i
    abs2(@inbounds(u[I,i]+u[I+δ(i,I),i]-2U[i]))/8
end
"""
    ∂(i,j,I,u)

Compute ``∂uᵢ/∂xⱼ`` at center of cell `I`. Cross terms are computed
less accurately than inline terms because of the staggered grid.
"""
@fastmath @inline ∂(i,j,I,u) = (i==j ? ∂(i,I,u) :
        @inbounds(u[I+δ(j,I),i]+u[I+δ(j,I)+δ(i,I),i]
                 -u[I-δ(j,I),i]-u[I-δ(j,I)+δ(i,I),i])/4)

"""
    ∇u(I::CartesianIndex,u)

Velocity gradient tensor `A[i,j] = ∂uᵢ/∂xⱼ` at the center of cell `I`.
"""
@inline ∇u(I::CartesianIndex{D},u) where D = SMatrix{D,D}(∂(i,j,I,u) for i ∈ 1:D, j ∈ 1:D)

using LinearAlgebra: eigvals, Hermitian
"""
    λ₂(I::CartesianIndex{3},u)

λ₂ is a deformation tensor metric to identify vortex cores.
See [https://en.wikipedia.org/wiki/Lambda2_method](https://en.wikipedia.org/wiki/Lambda2_method) and
Jeong, J., & Hussain, F., doi:[10.1017/S0022112095000462](https://doi.org/10.1017/S0022112095000462)
"""
function λ₂(I::CartesianIndex{3},u)
    J = ∇u(I,u)
    S,Ω = (J+J')/2,(J-J')/2
    eigvals(Hermitian(S^2+Ω^2))[2]
end

"""
    curl(i,I,u)

Compute component `i` of ``𝛁×𝐮`` at the __edge__ of cell `I`.
For example `curl(3,CartesianIndex(2,2,2),u)` will compute
`ω₃(x=1.5,y=1.5,z=2)` as this edge produces the highest
accuracy for this mix of cross derivatives on a staggered grid.
"""
curl(i,I,u) = permute((j,k)->∂(j,CI(I,k),u), i)
"""
    ω(I::CartesianIndex{3},u)

Compute 3-vector ``𝛚=𝛁×𝐮`` at the center of cell `I`.
"""
@inline ω(I::CartesianIndex{3},u) = fSV(i->permute((j,k)->∂(k,j,I,u),i),3)
"""
    ω(I::CartesianIndex{2},u)

Compute the scalar out-of-plane vorticity ``ω₃=∂u₂/∂x₁-∂u₁/∂x₂`` at the center of cell `I`.
"""
@inline ω(I::CartesianIndex{2},u) = permute((j,k)->∂(k,j,I,u),3)
"""
    ω_mag(I::CartesianIndex{3},u)

Compute ``∥𝛚∥`` at the center of cell `I`.
"""
@inline ω_mag(I::CartesianIndex{3},u) = norm2(ω(I,u))
"""
    ω_θ(I::CartesianIndex{3},z,center,u)

Compute ``𝛚⋅𝛉`` at the center of cell `I` where ``𝛉`` is the azimuth
direction around vector `z` passing through `center`.
`z` and `center` are converted to the element type of `u`.
"""
@inline function ω_θ(I::CartesianIndex{3},z,center,u)
    T = eltype(u)
    θ = SVector{3,T}(z) × (loc(0,I,T)-SVector{3,T}(center))
    n = norm2(θ)
    n<=eps(n) ? zero(n) : θ'*ω(I,u) / n
end

"""
    helicity(I,u,ω)

Compute the helicity density at collocated cell `I` from dot product of velocity `u` and vorticity `ω`.
`u` and `ω` should all be average to the collocated cell in each directional operation.
"""
function helicity(I::CartesianIndex{3},u::AbstractArray{T},ω) where T
    s = zero(T)
    for d∈1:3
        dir1,dir2 = shiftDir.(d,3,1:2)
        umid = u[I,d]+u[I+δ(d,I),d]
        for id1∈0:1,id2∈0:1
            s+=umid*ω[I+id1*δ(dir1,I)+id2*δ(dir2,I),d]
        end
    end
    s/8
end

"""
    nds(body,x,t)

BDIM-masked surface normal.
"""
@inline function nds(body,x::AbstractVector{T},t) where T
    d,n,_ = measure(body,x,t,fastd²=one(T))
    n*WaterLily.kern(clamp(d,-1,1))
end

"""
    sumdims(df)

Sum the workspace `df` over the domain in its own element type, returning one value per component.
"""
sumdims(df) = sum(df,dims=ntuple(i->i,ndims(df)-1))[:] |> Array

"""
    pressure_force(sim)

Compute the pressure force on an immersed body.
"""
pressure_force(sim) = pressure_force(sim.flow,sim.body,sim.ϵ)
pressure_force(flow::AbstractFlow,body,ϵ=1) = pressure_force(flow.p,flow.f,body,time(flow),ϵ)
function pressure_force(p::AbstractArray{T},df,body,t=0,ϵ=1) where T
    fill!(df,zero(T)); R = bbox(body,inside(p))
    @loop df[I,:] .= p[I]*∇μ₀(body,I,t,T(ϵ),R,size(p)) over I ∈ R
    sumdims(df)
end
@inline ∇μ₀(body,I::CartesianIndex{D},t,ϵ,R,N) where D = fSV(i->μ₀ᵢ(body,I+δ(i,I),i,t,ϵ,R,N)-μ₀ᵢ(body,I,i,t,ϵ,R,N),D)
@inline μ₀ᵢ(body,I,i,t,ϵ::T,R,N) where T = # μ₀=1 outside bbox, but domain faces are measured
    I∈R || I[i]==N[i] ? μ₀(T(sdf(body,loc(i,I,T),t;fastd²=(1+ϵ)^2)),ϵ) : one(T)

"""
    S(I::CartesianIndex,u)

Rate-of-strain tensor.
"""
@inline S(I::CartesianIndex,u) = (A = ∇u(I,u); (A+A')/2)

"""
    viscous_force(sim)

Deprecated: Computes `total_force - pressure_force`. Call them separately instead.
"""
viscous_force(sim) = viscous_force(sim.flow,sim.body,sim.ϵ)
function viscous_force(flow,body,ϵ=1)
    Base.depwarn("`viscous_force = total_force - pressure_force`. Call them seperately instead.",:viscous_force)
    total_force(flow,body,ϵ)-pressure_force(flow,body,ϵ)
end

"""
    τ(I,p,u,ν)

Total stress tensor (pressure and viscous) acting on the body surface, so that `τ⋅nds` is the force density.
"""
@inline τ(I::CartesianIndex{D},p,u,ν) where D = (s = S(I,u); p[I]*one(s)-2ν*s)

"""
    total_force(sim)

Compute the total force on an immersed body from the momentum balance of the cells within `sim.ϵ` of it.
"""
total_force(sim) = total_force(sim.flow,sim.body,sim.ϵ)
total_force(flow,body,ϵ=1) = -sumdims(boxed(flow.f,body_momentum!(flow,body,ϵ)))
function body_momentum!(a,body,ϵ,x₀=nothing)
    T,N,R = eltype(a.p),size(a.p),bbox(body,inside(a.p))
    ϵ,t,Δt,g = T(ϵ),time(a),a.Δt[max(end-1,1)],acceleration(a.g,a.uBC)
    moving = Val(any(!iszero,a.V))
    @loop a.f[I,:] .= lever(I,x₀,body_momentum(I,a.u,a.u⁰,a.p,a.μ₀,a.V,a.ν,a.λ,a.perdir,N,Δt,g,body,ϵ,t,moving)) over I ∈ R
    R
end
lever!(f,R,x₀) = @loop f[I,:] .= lever(I,x₀,faces(f,I)) over I ∈ R
@inline faces(f,I::CartesianIndex{D}) where D = fSV(i->f[I,i],D)
@inline lever(I::CartesianIndex,::Nothing,m) = m
@inline lever(I::CartesianIndex{D},x₀,m) where D = sum(ntuple(i->cross(loc(i,I,eltype(m))-x₀,fSV(j->ifelse(j==i,m[i],zero(eltype(m))),D)),D))
boxed(f,R) = @view f[R.indices...,:]
@inline body_momentum(I::CartesianIndex{D},args...) where D = fSV(i->face_momentum(CI(I,i),args...),D)
@inline function face_momentum(Ii,u,u⁰,p,μ₀,V,ν,λ,perdir,N,Δt,g,body,ϵ,t,moving)
    (I,i),x = splitn(Ii),loc(Ii,eltype(p))
    (d = sdf(body,x,t;fastd²=ϵ^2))<ϵ || return zero(eltype(p))
    r = sum(ntuple(j->(bc = boundary_type(j,perdir); face_flux(j,Ii,u,ν,λ,N[j],bc)-face_flux(j,Ii+δ(j,Ii),u,ν,λ,N[j],bc)),length(N)))
    r-∂(i,I,p)-fluid_rate(Ii,d,u,u⁰,μ₀,V,Δt,body,x,t,ϵ,moving)+μ₀[Ii]*gᵢ(g,i,x,t)
end
@inline fluid_rate(Ii,d,u::AbstractArray{T},u⁰,μ₀,V,Δt,body,x,t,ϵ,::Val{false}) where T = d≤-ϵ ? zero(T) : (u[Ii]-u⁰[Ii])/Δt
@inline function fluid_rate(Ii,d,u::AbstractArray{T},u⁰,μ₀,V,Δt,body,x,t,ϵ,::Val{true}) where T
    d≤-ϵ && return zero(T)
    i,m,Vₜ,d² = last(Ii),μ₀[Ii],V[Ii],(2+ϵ)^2
    if abs(WaterLily.μ₀(d,ϵ)-m)>√eps(m) # μ₀ and V measured at another time
        d,_,v = measure(body,x,t;fastd²=d²); m,Vₜ = WaterLily.μ₀(d,ϵ),v[i]
    end
    T((u[Ii]-u⁰[Ii]-(1-m)*(Vₜ-measure(body,x,t-Δt;fastd²=d²)[3][i]))/Δt)
end
gᵢ(::Nothing,i,x,t) = zero(eltype(x))
gᵢ(g,i,x,t) = g(i,x,t)

using LinearAlgebra: cross
"""
    pressure_moment(x₀,sim)

Computes the pressure moment on an immersed body relative to point x₀.
`x₀` is converted to the element type of the pressure field.
"""
pressure_moment(x₀,sim) = pressure_moment(x₀,sim.flow,sim.body,sim.ϵ)
pressure_moment(x₀,flow::AbstractFlow,body,ϵ=1) = pressure_moment(x₀,flow.p,flow.f,body,time(flow),ϵ)
function pressure_moment(x₀,p::AbstractArray{T},df,body,t=0,ϵ=1) where T
    fill!(df,zero(T)); x₀ = T.(x₀); R = bbox(body,inside(p))
    @loop df[I,:] .= p[I]*cross(loc(0,I,T)-x₀,∇μ₀(body,I,t,T(ϵ),R,size(p))) over I ∈ R
    sumdims(df)
end

"""
    viscous_moment(x₀,sim)

Deprecated: `viscous_moment = total_moment - pressure_moment`. Call them seperately instead.
"""
viscous_moment(x₀,sim) = viscous_moment(x₀,sim.flow,sim.body,sim.ϵ)
function viscous_moment(x₀,flow,body,ϵ=1)
    Base.depwarn("`viscous_moment = total_moment - pressure_moment`. Call them seperately instead.",:viscous_moment)
    total_moment(x₀,flow,body,ϵ)-pressure_moment(x₀,flow,body,ϵ)
end

"""
    total_moment(x₀,sim)

Compute the total moment on an immersed body relative to point x₀.
"""
total_moment(x₀,sim) = total_moment(x₀,sim.flow,sim.body,sim.ϵ)
total_moment(x₀,flow,body,ϵ=1) = -sumdims(boxed(flow.f,body_momentum!(flow,body,ϵ,eltype(flow.p).(x₀))))

"""
    total_force_and_moment(x₀,sim)

Compute the total force and the total moment relative to point x₀.
"""
total_force_and_moment(x₀,sim) = total_force_and_moment(x₀,sim.flow,sim.body,sim.ϵ)
function total_force_and_moment(x₀,flow,body,ϵ=1)
    R = body_momentum!(flow,body,ϵ); F = -sumdims(boxed(flow.f,R))
    lever!(flow.f,R,eltype(flow.p).(x₀))
    F,-sumdims(boxed(flow.f,R))
end

"""
    sym(i,j,D)

Index of the component `(i,j)` of a symmetric `D×D` tensor stored packed in its `D(D+1)/2`
distinct components, row by row over `j ≥ i`: `(1,1),(1,2),…,(1,D),(2,2),…,(D,D)`. Symmetric
in `i` and `j`, and `sym(1,k,D) == k`.
"""
sym(i,j,D) = i ≤ j ? (i-1)*D - (i-1)*i÷2 + j : sym(j,i,D)

"""
    MeanFlow{T, Sf<:AbstractArray{T}, Vf<:AbstractArray{T}, Mf<:AbstractArray{T}}

Holds temporal averages of pressure, velocity, and squared-velocity tensor.

With `uu_stats=true`, `UU` holds the mean of ``u_i u_j`` packed in its `D(D+1)/2` distinct
components: the `(i,j)` component is `UU[I,WaterLily.sym(i,j,D)]`, at the location
[`uu_at`](@ref)`(i,j)` of cell `I`. The lowest layer of ghost cells of `UU` is not filled.
"""
struct MeanFlow{T, Sf<:AbstractArray{T}, Vf<:AbstractArray{T}, Mf}
    P :: Sf # pressure scalar field
    U :: Vf # velocity vector field
    UU :: Mf # squared-velocity tensor, u⊗u, packed symmetric
    t :: Vector{T} # time steps vector
    uu_stats :: Bool # flag to compute UU on-the-fly temporal averages
    function MeanFlow(flow::AbstractFlow{D,T}; t_init=time(flow), uu_stats=false) where {D,T}
        b = get_backend(flow.u)
        P = zeros_on(b, T, size(flow.p))
        U = zeros_on(b, T, size(flow.u))
        UU = uu_stats ? zeros_on(b, T, (size(flow.p)..., D*(D+1)÷2)) : nothing
        new{T,typeof(P),typeof(U),typeof(UU)}(P,U,UU,T[t_init],uu_stats)
    end
    function MeanFlow(N::NTuple{D}; mem=Array, T=Float32, t_init=0, uu_stats=false) where {D}
        Ng, b = N .+ 2, get_backend(mem([zero(T)]))
        P = zeros_on(b, T, Ng)
        U = zeros_on(b, T, (Ng..., D))
        UU = uu_stats ? zeros_on(b, T, (Ng..., D*(D+1)÷2)) : nothing
        new{T,typeof(P),typeof(U),typeof(UU)}(P,U,UU,T[t_init],uu_stats)
    end
end

time(meanflow::MeanFlow) = meanflow.t[end]-meanflow.t[1]

"""
    uu_at(i,j)

Location (see [`stagger`](@ref)) of the `(i,j)` component of `MeanFlow.UU` and of the Reynolds
stresses: face `i` on the diagonal, otherwise the edge along the third axis, where `uᵢ` and `uⱼ`
are averaged to second order (the corner in 2D, the location of `curl`).
"""
uu_at(i,j) = i==j ? (:face,i) : (:edge,6-i-j)
@inline uᵢuⱼ(i,j,I,u) = i==j ? u[I,i]^2 : (u[I,i]+u[I-δ(j,I),i])*(u[I,j]+u[I-δ(i,I),j])/4

function reset!(meanflow::MeanFlow; t_init=0.0)
    fill!(meanflow.P, 0); fill!(meanflow.U, 0)
    !isnothing(meanflow.UU) && fill!(meanflow.UU, 0)
    deleteat!(meanflow.t, collect(1:length(meanflow.t)))
    push!(meanflow.t, t_init)
end

function update!(meanflow::MeanFlow, flow::AbstractFlow)
    dt = time(flow) - meanflow.t[end]
    ε = dt / (dt + time(meanflow) + eps(eltype(flow.p)))
    length(meanflow.t) == 1 && (ε = 1) # if it's the first update, we just take the instantaneous flow field
    @loop meanflow.P[I] = ε * flow.p[I] + (1 - ε) * meanflow.P[I] over I in CartesianIndices(flow.p)
    @loop meanflow.U[Ii] = ε * flow.u[Ii] + (1 - ε) * meanflow.U[Ii] over Ii in CartesianIndices(flow.u)
    if meanflow.uu_stats
        D = ndims(flow.p)
        for i in 1:D, j in i:D
            k = sym(i,j,D)
            @loop meanflow.UU[I,k] = ε * uᵢuⱼ(i,j,I,flow.u) + (1 - ε) * meanflow.UU[I,k] over I in CartesianIndices(map(n -> 2:n, size(flow.p)))
        end
    end
    push!(meanflow.t, meanflow.t[end] + dt)
end

"""
    uu!(τ,a::MeanFlow)
    uu(a::MeanFlow)

Reynolds stresses `⟨uᵢuⱼ⟩ - ⟨uᵢ⟩⟨uⱼ⟩` of a `MeanFlow` with `uu_stats=true`, packed as its
`UU`: the `(i,j)` component is `τ[I,WaterLily.sym(i,j,D)]`, at [`uu_at`](@ref)`(i,j)`. `uu!` fills
`τ`, an array of the size of `a.UU`, and `uu` allocates it.
"""
function uu!(τ,a::MeanFlow)
    size(τ) == size(a.UU) || throw(DimensionMismatch("τ has size $(size(τ)), but the packed a.UU has size $(size(a.UU))"))
    D = ndims(a.P)
    for i in 1:D, j in i:D
        k = sym(i,j,D)
        @loop τ[I,k] = a.UU[I,k] - uᵢuⱼ(i,j,I,a.U) over I in CartesianIndices(map(n -> 2:n, size(a.P)))
    end
    τ
end
uu(a::MeanFlow) = uu!(zeros_on(get_backend(a.UU), eltype(a.UU), size(a.UU)), a)

function copy!(a::AbstractFlow, b::MeanFlow)
    a.u .= b.U
    a.p .= b.P
end
