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
    σ = flow.σ; kw = map(x -> x isa Number ? T(x) : x, (;Δ,kwargs...))
    @inside σ[I] = νₜ(I,u;kw...)
    sgs_flux!(flow,u)
end
function sgs_flux!(flow,u,R=inside(flow.σ))
    N,n = size_u(u); σ = flow.σ
    for j ∈ 1:n # νₜ in the ghost cells: periodic image, or the nearest cell
        l,r = j in flow.perdir ? (N[j]-1,2) : (2,N[j]-1)
        @loop σ[I] = σ[CIj(j,I,l)] over I ∈ face(N,1,j)
        @loop σ[I] = σ[CIj(j,I,r)] over I ∈ face(N,N[j],j)
    end
    for i ∈ 1:n, j ∈ 1:n # upper minus lower flux of each momentum cell
        @loop flow.f[I,i] += νₜ2S(i,j,I+δ(j,I),σ,u)-νₜ2S(i,j,I,σ,u) over I ∈ R
    end
end
# SGS flux `2νₜS̅ᵢⱼ` of `u[I,i]` through its lower face `j`, with `νₜ` interpolated to it: the centre of cell `I-δᵢ` (i=j) or the edge of four cells
@fastmath @inline νₜ2S(i,j,I,σ,u) = @inbounds (i==j ? σ[I-δ(j,I)] :
    (σ[I]+σ[I-δ(i,I)]+σ[I-δ(j,I)]+σ[I-δ(i,I)-δ(j,I)])/4)*(∂(j,CI(I,i),u)+∂(i,CI(I,j),u))

"""
    wall_sgs!(flow, u, t; body, ϵ, C=0, Δ=1)

`udf` for wall-modelled LES. Within `ϵ` of `body` the eddy viscosity carries the stress of a log-law layer, with
`ϵ⁺=ϵu_τ/ν` found at each wall point from the band-averaged tangential velocity, and outside `νₜ` is
[`smagorinsky`](@ref) with constant `C`. Pass [`wall_stress!`](@ref) to `total_force` for the same force at less cost.
"""
wall_sgs!(flow,u,t;kwargs...) = (wall_slip!(flow,u,t;kwargs...); wall_stress!(flow,u,t;kwargs...))

"""
    wall_stress!(flow, u, t; body, ϵ, C=0, Δ=1)

The eddy-viscosity stress of [`wall_sgs!`](@ref) without its slip, which is all `total_force` needs.
"""
function wall_stress!(flow,u::AbstractArray{T},t;body,ϵ,C=0,Δ=1) where T
    band,R = stress_band(flow,u,t,body,ϵ); C,Δ,σ = T(C),T(Δ),flow.σ
    C>0 ? (@inside σ[I] = smagorinsky(I,u;Δ,C)) : fill!(σ,0)
    @loop σ[I] = wall_νₜ(I,u,band,C,Δ) over I ∈ R
    sgs_flux!(flow,u,C>0 ? inside(σ) : grow(R) ∩ inside(σ))
end
function wall_slip!(flow,u,t;body,ϵ,kwargs...)
    band,R = stress_band(flow,u,t,body,ϵ); μ₀,μ₁ = flow.μ₀,flow.μ₁
    @loop wall_μ₁!(μ₁,μ₀,I,u,band) over I ∈ R
end
function stress_band(flow,u::AbstractArray{T},t,body,ϵ) where T
    N,ϵ = size(flow.p),T(ϵ)
    period = SVector(ntuple(j -> j ∈ flow.perdir ? N[j]-2 : 0,length(N)))
    (;body,t=T(t),ϵ,ν=T(flow.ν),speeds=band_speed_table(ϵ),period),bbox(body,inside(flow.p))
end
grow(R) = CartesianIndices(map(r -> first(r)-1:last(r)+1,R.indices))
@inline function wall_μ₁!(μ₁,μ₀,I::CartesianIndex{D},u,band) where D
    any(i -> in_band(μ₀,I,i),1:D) || return
    (;body,t,ϵ) = band
    x₀ = loc(0,I,typeof(t)); d₀,n₀,V₀ = measure(body,x₀,t;fastd²=(ϵ+1)^2)
    w = log_layer_weight(x₀-d₀*n₀,n₀,u,V₀,band)
    for i ∈ 1:D
        in_band(μ₀,I,i) || continue
        x = loc(i,I,typeof(t)); d,n,V = measure(body,x,t;fastd²=ϵ^2); m₁ = WaterLily.μ₁(d,ϵ)
        c = 1+w*(log_law_slip(d,n,μ₀[I,i],m₁,ϵ,band_ϵ⁺(x-d*n,n,u,V,band))-1)
        for j ∈ 1:D; μ₁[I,i,j] = c*m₁*n[j]; end
    end
end
in_band(μ₀,I,i) = 0<μ₀[I,i]<1
@inline function log_law_slip(d,n,m₀,m₁,ϵ,ϵ⁺)
    u⁺(d) = filtered_reichardt(d/ϵ,ϵ,ϵ⁺)
    m₁∂ₙu⁺ = m₁*fsum(j -> n[j]*(u⁺(d+n[j])-u⁺(d-n[j])),length(n))/2
    cmax = sqrt(1-m₀^2)/(m₁*sum(abs,n))
    m₁∂ₙu⁺>0 ? min((1-m₀)*u⁺(d)/m₁∂ₙu⁺,cmax) : one(d)
end
@inline function wall_νₜ(I,u,band,C,Δ)
    (;body,t,ϵ,ν) = band
    x = loc(0,I,typeof(t)); d,n,V = measure(body,x,t;fastd²=(3ϵ/2)^2)
    les,strain = μ₀(d-5ϵ/4,ϵ/4),sqrt(2sum(abs2,S(I,u)))
    τ = (1-les)*μ₀(d,ϵ)
    τ>0 && (τ *= log_layer_weight(x-d*n,n,u,V,band)*(ν*band_ϵ⁺(x-d*n,n,u,V,band)/ϵ)^2)
    min(τ/(strain+eps(strain)),one(τ))+les*(C*Δ)^2*strain
end
@inline function log_layer_weight(x,n,u,V,band)
    ϵ = band.ϵ
    u₁,u₂ = band_uₜ(x+ϵ*n,n,u,V,band),band_uₜ(x+2ϵ*n,n,u,V,band)
    growth = u₁'*u₁>0 ? u₁'*u₂/(u₁'*u₁)-1 : zero(ϵ)
    on = clamp(5(3-4growth)/4,zero(ϵ),one(ϵ))
    on^2*(3-2on)
end
@inline bandsum(f,T) = fsum(m -> (ξ = (2m-9)/T(8); kern(ξ)*f(ξ)),8)
@inline function band_uₜ(x,n,u,V,band)
    (;ϵ,period) = band
    bandsum(eltype(x)) do ξ
        v = interp(wrap(x+ϵ*ξ*n,period),u)-V
        v-n*(n'*v)
    end
end
wrap(x,period) = map((xᵢ,p) -> p>0 ? mod(xᵢ,p) : xᵢ,x,period)

const lnϵ⁺₀,Δlnϵ⁺ = log(1e-2),log(1e8)/63
band_speed_table(ϵ::T) where T = ntuple(k -> (ϵ⁺ = exp(T(lnϵ⁺₀+(k-1)Δlnϵ⁺)); log(ϵ⁺*bandsum(ξ -> filtered_reichardt(ξ,ϵ,ϵ⁺),T))),Val(64))
@inline band_ϵ⁺(x,n,u,V,band) = exp(invert_speed_table(log(band.ϵ*norm2(band_uₜ(x,n,u,V,band))/band.ν),band.speeds))
@inline function invert_speed_table(g,s::NTuple{K,T}) where {K,T}
    g = clamp(g,s[1],prevfloat(s[K]))
    T(lnϵ⁺₀)+T(Δlnϵ⁺)*sum(ntuple(k -> ifelse(s[k]≤g<s[k+1],k-1+(g-s[k])/(s[k+1]-s[k]),zero(T)),Val(K-1)))
end
reichardt(y⁺::T) where T = log1p(T(0.41)y⁺)/T(0.41)+T(7.8)*(1-exp(-y⁺/11)-y⁺/11*exp(-y⁺/3))
cellkern(η,h) = (μ₀(η+h/2,one(η))-μ₀(η-h/2,one(η)))/h
function filtered_reichardt(ξ::T,ϵ,ϵ⁺,n=8) where T
    h = 1/ϵ; lo = max(ξ-1-h/2,zero(T)); span = max(ξ+1+h/2-lo,zero(T))
    mapfoldl(+,1:n) do k
        z = (k-one(T)/2)/n
        y = lo+span*z^2
        2span*z*cellkern(y-ξ,h)*reichardt(y*ϵ⁺)/n
    end
end
