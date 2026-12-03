@inline _interp_clamp(x::SVector{D,T}, sz::NTuple{D,Int}) where {D,T} =
    SVector{D,T}(clamp(x[d], zero(T), T(sz[d] - 2)) for d in 1:D)

"""
    interp(x::SVector, arr::AbstractArray)

Linear interpolation from array `arr` at Cartesian-coordinate `x`. Interpolation queries are clamped to the computational domain.
Note: This routine works for any number of dimensions.

To interpolate from an `arr<:GPUArray`, the call for `interp` should be broadcasted over the coordinates `x` as follows:
```julia
p = CUDA.rand(10,18)
u = CUDA.rand(10,18,2)
x = CuArray([SA_F32[i-1.5, 2i+0.5] for i in 1:8])
WaterLily.interp.(x, Ref(p)) # Broadcast
WaterLily.interp.(x, Ref(u)) # Broadcast (x=[-0.5,2.5] is shifted to [0,2.5] because we are in a vector field)
```
"""
function interp(x::SVector{D,T}, varr::AbstractArray{T}) where {D,T}
    # Each component is stored on a staggered face, so shift query for that
    # component and then clamp to the valid scalar interpolation domain.
    @inline shift(i) = SVector{D,T}(ifelse(i==j,0.5,0.) for j in 1:D)
    return SVector{D,T}(_interp(_interp_clamp(x + shift(i), size(varr)[1:D]), varr, i) for i in 1:D)
end
interp(x::SVector{D,T}, arr::AbstractArray{T,D}) where {D,T} = _interp(_interp_clamp(x, size(arr)), arr)
function _interp(x::SVector{D,T}, arr::AbstractArray{T}, c...) where {D,T}
    x = x .+ 1.5f0; I = floor.(Int,x); y = x.-I
    sum(ntuple(Val(1<<D)) do k
        o = ntuple(d -> ((k-1)>>(d-1)) & 1, D)
        @inbounds arr[CartesianIndex(Tuple(I) .+ o), c...] * prod(ntuple(d -> o[d]==1 ? y[d] : 1-y[d], D))
    end)
end

"""
    sgs!(flow, u, t; νₜ, S, Cs, Δ)

Implements a user-defined function `udf` to model subgrid-scale LES stresses based on the Boussinesq approximation
    τᵃᵢⱼ = τʳᵢⱼ - (1/3)τʳₖₖδᵢⱼ = -2νₜS̅ᵢⱼ
where
            ▁▁▁▁
    τʳᵢⱼ =  uᵢuⱼ - u̅ᵢu̅ⱼ

and we add -∂ⱼ(τᵃᵢⱼ) to the RHS as a body force (the isotropic part of the tensor is automatically modelled by the pressure gradient term).
Users need to define the turbulent viscosity function `νₜ` and pass it as a keyword argument to this function together with rate-of-strain
tensor array buffer `S`, Smagorinsky constant `Cs`, and filter width `Δ`.
For example, the standard Smagorinsky–Lilly model for the sub-grid scale stresses is

    νₜ = (CₛΔ)²|S̅ᵢⱼ|=(CₛΔ)²√(2S̅ᵢⱼS̅ᵢⱼ)

It can be implemented as
    `smagorinsky(I::CartesianIndex{m} where m; S, Cs, Δ) = @views (Cs*Δ)^2*sqrt(dot(S[I,:,:],S[I,:,:]))`
and passed into `sim_step!` as a keyword argument together with the varibles than the function needs (`S`, `Cs`, and `Δ`):
    `sim_step!(sim, ...; udf=sgs, νₜ=smagorinsky, S, Cs, Δ)`

The SGS fluxes on the domain boundaries are included, as `conv_diff!` does for the viscous fluxes: across the seam of a periodic
direction, and on the lower and upper faces of a non-periodic one, where the upper flux takes `νₜ` of the last cell.
"""
function sgs!(flow, u, t; νₜ, S, Cs, Δ)
    N,n = size_u(u)
    @loop S[I,:,:] .= WaterLily.S(I,u) over I ∈ inside(flow.σ)
    for i ∈ 1:n, j ∈ 1:n
        WaterLily.@loop (
            flow.σ[I] = -νₜ(I;S,Cs,Δ)*∂(j,CI(I,i),u);
            flow.f[I,i] += flow.σ[I];
        ) over I ∈ inside_u(N,j)
        WaterLily.@loop flow.f[I-δ(j,I),i] -= flow.σ[I] over I ∈ WaterLily.inside_u(N,j)
        sgs_boundaries!(flow,u,i,j,N,boundary_type(j,flow.perdir);νₜ,S,Cs,Δ)
    end
end

# SGS fluxes on the domain faces normal to `j`, which `inside_u(N,j)` leaves out (as `boundaries!` does for `conv_diff!`).
# Periodic: the seam face 2 is also the upper face of the last cell of the period.
function sgs_boundaries!(flow,u,i,j,N,::Periodic;νₜ,S,Cs,Δ)
    Nj = N[j]
    @loop (
        flow.σ[I] = -νₜ(I;S,Cs,Δ)*∂(j,CI(I,i),u);
        flow.f[I,i] += flow.σ[I];
        flow.f[CIj(j,I,Nj-1),i] -= flow.σ[I];
    ) over I ∈ face(N,2,j,2)
end
# Neumann: the lower flux enters the first cell, the upper flux leaves the last cell.
# `S` is not defined in the ghost cell, so the upper flux takes `νₜ` of the last cell.
function sgs_boundaries!(flow,u,i,j,N,::Neumann;νₜ,S,Cs,Δ)
    Nj = N[j]
    @loop (
        flow.f[I,i] -= νₜ(I;S,Cs,Δ)*∂(j,CI(I,i),u);
        flow.f[CIj(j,I,Nj-1),i] += νₜ(CIj(j,I,Nj-1);S,Cs,Δ)*∂(j,CI(CIj(j,I,Nj),i),u);
    ) over I ∈ face(N,2,j,2)
end

squeeze(a::AbstractArray) = dropdims(a, dims = tuple(findall(size(a) .== 1)...))

"""
    spread!(sim3D, sim2D; dim=3, ϵ=0)

Spread a given 2D `Simulation` onto a 3D `Simulation` by extruding it along the dim `dim`.

Default is to extrude along the `dim=3`, user can also pass in a given noise level `ϵ` that is
applied to perturb the velocity field. The pressure field is left unchanged.
Internally, the function test that that the 3D `Simulation` is exactly an extruded version of
the 2D Simulation, i.e. the body must match through μ₀.

Example:
```julia
# 2D or 3D cylinder
body = AutoBody((x,t)->√sum(abs2,SA[x[1]-8,x[2]-8])-6)
# the sims
sim2D = Simulation((32,16)  ,(1.0,0.0)    ,1.0;body)
sim3D = Simulation((32,16,8),(1.0,0.0,0.0),1.0;body,perdir=(3,))
# spread after a few steps
sim_step!(sim2D,100)
WaterLily.spread!(sim3D, sim2D; dim=3, ϵ=0.0)
```
"""
function spread!(sim3D::AbstractSimulation, sim2D::AbstractSimulation; dim=3, ϵ=0)
    T,S = eltype(sim2D.flow.p), size(sim3D.flow.p)
    size3D = ntuple(j->j<dim ? S[j] : S[j+1], 2)
    @assert size(sim2D.flow.p)==size3D "Spread dimensions mismatch between sim2D $(size(sim2D.flow.p)) and sim3D $(size3D) for dim $(dim)"
    Is = CartesianIndices(((ntuple(j->j==dim ? (1:1) : (1:S[j]), 3))..., 1:2))
    @assert all(sim2D.flow.μ₀ .≈ squeeze(sim3D.flow.μ₀[Is])) "There seem to be a body mistmatch between the body in the sim2D and the sim3D along dim $(dim)"
    spread!(sim3D.flow.p, sim2D.flow.p; dim=dim, ϵ=zero(T))
    spread!(sim3D.flow.u, sim2D.flow.u; dim=dim, ϵ=T(ϵ))
end

"""
    spread!(src:AbstractArray{T,N}, dest::AbstractArray{T,N+1}; ϵ=0, dim=3)

Spreads a `N` dim field into a `N+1` field. The parameter `ϵ` sets the random noise added to the spread and
`dim` specifies the dimension along which the spreading is done.

```julia
dest = zeros(20,10,5)
src  = rand(20,10)
WaterLily.spread!(src, dest; ϵ=0.01, dim=3)
```
"""
spread!(dest::AbstractArray{T,3}, src::AbstractArray{T,2}; dim=3, ϵ=zero(T)) where T = (@loop dest[I] = src[dropindex(I,dim)]+ϵ*rand() over I in CartesianIndices(dest))
spread!(dest::AbstractArray{T,4}, src::AbstractArray{T,3}; dim=3, ϵ=zero(T)) where T = for i in 1:2
    @loop dest[I,i] = src[dropindex(I,dim),i]+ϵ*rand() over I in CartesianIndices(size(dest)[1:3])
end
@inline dropindex(I::CartesianIndex{N}, i::Int) where N = CartesianIndex(ntuple(j -> j<i ? I.I[j] : I.I[j+1], Val(N-1)))
