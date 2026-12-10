"""
    smagorinsky(I::CartesianIndex,u;Δ,C=0.17)

Smagorinsky-Lilly eddy viscosity `νₜ = (CΔ)²√(2S̅ᵢⱼS̅ᵢⱼ)` at the center of cell `I`, with `S̅` the rate-of-strain tensor
(Smagorinsky 1963, doi:[10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2](https://doi.org/10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2);
`C≈0.17` from Lilly 1967).
"""
@inline smagorinsky(I,u;Δ,C=eltype(u)(0.17)) = (C*Δ)^2*sqrt(2sum(abs2,S(I,u)))
"""
    vreman(I::CartesianIndex,u;Δ,C=0.07)

Eddy viscosity of Vreman (2004), doi:[10.1063/1.1785131](https://doi.org/10.1063/1.1785131),

    νₜ = C√(Bᵦ/αᵢⱼαᵢⱼ),  αᵢⱼ = ∂ᵢuⱼ,  βᵢⱼ = Δ²αₘᵢαₘⱼ,  Bᵦ = β₁₁β₂₂-β₁₂²+β₁₁β₃₃-β₁₃²+β₂₂β₃₃-β₂₃²

which vanishes in laminar shear flow. `C≈2.5Cₛ²` relates it to the Smagorinsky constant `Cₛ`.
"""
@inline function vreman(I::CartesianIndex{D},u;Δ,C=eltype(u)(0.07)) where D
    A = ∇u(I,u); β = A*A'; a = tr(β)
    B = max(sum((i<j)*(β[i,i]*β[j,j]-β[i,j]^2) for i ∈ 1:D, j ∈ 1:D),zero(a))
    a > 0 ? C*Δ^2*sqrt(B/a) : zero(a)
end
"""
    wale(I::CartesianIndex,u;Δ,C=0.5)

Wall-adapting local eddy viscosity of Nicoud & Ducros (1999), doi:[10.1023/A:1009995426001](https://doi.org/10.1023/A:1009995426001),

    νₜ = (CΔ)²(SᵈᵢⱼSᵈᵢⱼ)^(3/2)/((S̅ᵢⱼS̅ᵢⱼ)^(5/2)+(SᵈᵢⱼSᵈᵢⱼ)^(5/4))

where `Sᵈ` is the traceless symmetric part of the square of the velocity gradient tensor. It vanishes in laminar shear flow
and scales as `y³` towards a wall. In 2D, `Sᵈ` is that of the same flow in 3D.
"""
@inline function wale(I,u;Δ,C=eltype(u)(0.5))
    A = ∇u(I,u); G = A*A
    s = sum(abs2,A+A')/4; d = max(sum(abs2,G+G')/4-tr(G)^2/3,zero(s))
    den = s^2*sqrt(s)+d*sqrt(sqrt(d))
    den > 0 ? (C*Δ)^2*d*sqrt(d)/den : zero(s)
end

"""
    sgs!(flow, u, t; νₜ=smagorinsky, Δ=1, kwargs...)

User-defined function `udf` that adds an explicit subgrid-scale (SGS) model for LES, based on the Boussinesq approximation
    τᵃᵢⱼ = τʳᵢⱼ - (1/3)τʳₖₖδᵢⱼ = -2νₜS̅ᵢⱼ
where
            ▁▁▁▁
    τʳᵢⱼ =  uᵢuⱼ - u̅ᵢu̅ⱼ

and -∂ⱼ(τᵃᵢⱼ) is added to the RHS as a body force (the isotropic part of the tensor is absorbed by the pressure).
The eddy viscosity model `νₜ` is [`smagorinsky`](@ref), [`vreman`](@ref) or [`wale`](@ref), `Δ` is the filter width
in grid cells, and `kwargs` are passed to the model, for example its constant `C`:

    sim_step!(sim; udf=sgs!, νₜ=wale)
    sim_step!(sim; udf=sgs!, νₜ=smagorinsky, C=0.2, Δ=√3)

`νₜ` can also be your own function `νₜ(I::CartesianIndex,u;Δ,kwargs...)`, giving the eddy viscosity at the center of cell `I`.
It runs inside a kernel, so it must be GPU-compatible; [`∇u`](@ref) gives the velocity gradient tensor.
"""
function sgs!(flow, u::AbstractArray{T}, t; νₜ=smagorinsky, Δ=1, kwargs...) where T
    N,n = size_u(u); σ = flow.σ
    kw = map(x -> x isa Number ? T(x) : x, (;Δ,kwargs...))
    @inside σ[I] = νₜ(I,u;kw...)
    for j ∈ 1:n # νₜ in the ghost cells: periodic image, or the nearest cell
        l,r = j in flow.perdir ? (N[j]-1,2) : (2,N[j]-1)
        @loop σ[I] = σ[CIj(j,I,l)] over I ∈ face(N,1,j)
        @loop σ[I] = σ[CIj(j,I,r)] over I ∈ face(N,N[j],j)
    end
    scalar_halo!(σ) # a rank boundary takes the neighbour's νₜ
    for i ∈ 1:n, j ∈ 1:n # upper minus lower flux of each momentum cell
        @loop flow.f[I,i] += νₜ2S(i,j,I+δ(j,I),σ,u)-νₜ2S(i,j,I,σ,u) over I ∈ inside(σ)
    end
end
# SGS flux `2νₜS̅ᵢⱼ` of `u[I,i]` through its lower face `j`, with `νₜ` interpolated to it: the centre of cell `I-δᵢ` (i=j) or the edge of four cells
@fastmath @inline νₜ2S(i,j,I,σ,u) = @inbounds (i==j ? σ[I-δ(j,I)] :
    (σ[I]+σ[I-δ(i,I)]+σ[I-δ(j,I)]+σ[I-δ(i,I)-δ(j,I)])/4)*(∂(j,CI(I,i),u)+∂(i,CI(I,j),u))
