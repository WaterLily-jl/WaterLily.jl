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
    wall_slip!(sim, t)

`remeasure` hook for wall-modelled LES. Within `sim.ϵ` of the body it scales the BDIM `μ₁` so that the band holds a
log-law profile, with `ϵ⁺=ϵu_τ/ν` found at each wall point from the band-averaged tangential velocity. Use it with the
`udf` [`wall_stress!`](@ref), and measure a moving body first:

    sim_step!(sim; remeasure=wall_slip!, udf=wall_stress!, body=sim.body, ϵ=sim.ϵ)
    sim_step!(sim; remeasure=(sim,t)->(measure!(sim,t); wall_slip!(sim,t)), udf=wall_stress!, body=sim.body, ϵ=sim.ϵ)
"""
function wall_slip!(sim,t)
    (;flow,body) = sim; band = wall_band(flow,flow.u,t,body,sim.ϵ)
    @loop wall_μ₁!(flow.μ₁,flow.μ₀,I,flow.u,band) over I ∈ bbox(body,inside(flow.p))
end
function wall_band(flow,u::AbstractArray{T},t,body,ϵ) where T
    N,ϵ = size(flow.p),T(ϵ)
    period = SVector(ntuple(j -> j ∈ flow.perdir ? N[j]-2 : 0,length(N)))
    (;body,t=T(t),ϵ,ν=flow.ν,table=ϵ⁺_table(ϵ),period)
end
ϵ⁺_table(ϵ::T) where T = ntuple(Val(64)) do k
    ϵ⁺ = T(10)^(8(k-1)/T(63)-2)
    log(ϵ⁺),log(ϵ⁺*convolve(ξ -> filtered_reichardt(ξ,ϵ,ϵ⁺),T))
end
@inline convolve(f,T) = fsum(m -> (ξ = (2m-9)/T(8); kern(ξ)*f(ξ)),8)
function filtered_reichardt(ξ::T,ϵ,ϵ⁺,n=8) where T
    h = 1/ϵ; lo = max(ξ-1-h/2,zero(T)); span = max(ξ+1+h/2-lo,zero(T))
    mapfoldl(+,1:n) do k
        z = (k-one(T)/2)/n
        y = lo+span*z^2
        2span*z*dμ₀dn(y-ξ,h)*reichardt(y*ϵ⁺)/n
    end
end
dμ₀dn(η,h) = (μ₀(η+h/2,one(η))-μ₀(η-h/2,one(η)))/h
reichardt(y⁺::T) where T = log1p(T(0.41)y⁺)/T(0.41)+T(7.8)*(1-exp(-y⁺/11)-y⁺/11*exp(-y⁺/3))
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
@inline function log_layer_weight(x,n,u,V,band)
    ϵ = band.ϵ
    u₁,u₂ = band_uₜ(x+ϵ*n,n,u,V,band),band_uₜ(x+2ϵ*n,n,u,V,band)
    r = u₁'*u₂/max(u₁'*u₁,u₂'*u₂,eps(ϵ))
    on = clamp(5(7r-4)/4max(r,eps(ϵ)),zero(ϵ),one(ϵ))
    on^2*(3-2on)
end
@inline band_uₜ(x,n,u,V,(;ϵ,period)) = convolve(eltype(x)) do ξ
    v = interp(eltype(u).(wrap(x+ϵ*ξ*n,period)),u)-V
    v-n*(n'*v)
end
@inline function log_law_slip(d,n,m₀,m₁,ϵ,ϵ⁺)
    u⁺(d) = filtered_reichardt(d/ϵ,ϵ,ϵ⁺)
    m₁∂ₙu⁺ = m₁*fsum(j -> n[j]*(u⁺(d+n[j])-u⁺(d-n[j])),length(n))/2
    cmax = min(sqrt(1-m₀^2)/sum(abs,n),ϵ*m₀)/m₁
    m₁∂ₙu⁺>0 ? min((1-m₀)*u⁺(d)/m₁∂ₙu⁺,cmax) : one(d)
end
@inline function band_ϵ⁺(x,n,u,V,band)
    (;ϵ,ν,table) = band
    g = clamp(log(ϵ*norm2(band_uₜ(x,n,u,V,band))/ν),last(first(table)),prevfloat(last(last(table))))
    exp(sum(ntuple(Val(63)) do k
        (a,s),(b,r) = table[k],table[k+1]
        ifelse(s≤g<r,a+(b-a)*(g-s)/(r-s),zero(g))
    end))
end
"""
    wall_stress!(flow, u, t; body, ϵ, C=0, Δ=1)

`udf` for wall-modelled LES. Within `ϵ` of `body` the eddy viscosity carries the stress of the log-law layer set by
[`wall_slip!`](@ref), and outside `νₜ` is [`smagorinsky`](@ref) with constant `C`. Pass it to `total_force` as well
to include this stress in the force.
"""
function wall_stress!(flow,u::AbstractArray{T},t;body,ϵ,C=0,Δ=1) where T
    C,Δ,σ,R,band = T(C),T(Δ),flow.σ,bbox(body,inside(flow.p)),wall_band(flow,u,t,body,ϵ)
    flux = C>0 ? (@inside σ[I] = smagorinsky(I,u;Δ,C); inside(σ)) : (fill!(σ,0); grow(R) ∩ inside(σ))
    @loop σ[I] = wall_νₜ(I,u,band,C,Δ) over I ∈ R
    sgs_flux!(flow,u,flux)
end
grow(R,o=oneunit(first(R))) = first(R)-o:last(R)+o
@inline function wall_νₜ(I,u,band,C,Δ)
    (;body,t,ϵ) = band
    x = loc(0,I,typeof(t)); d,n,V = measure(body,x,t;fastd²=(3ϵ/2)^2); xw = x-d*n
    les,strain = μ₀(d-5ϵ/4,ϵ/4),sqrt(2sum(abs2,S(I,u)))
    τ = (1-les)*μ₀(d,ϵ)
    τ>0 && (τ *= wall_τ(xw,n,u,V,band))
    min(τ/(strain+eps(strain)),one(τ))+les*(C*Δ)^2*strain
end
@inline wall_τ(x,n,u,V,band) = log_layer_weight(x,n,u,V,band)*(band.ν*band_ϵ⁺(x,n,u,V,band)/band.ϵ)^2
"""
    wall_kick!(sim, t)

Add a random divergence-free velocity at `ϵ<d<2ϵ`, scaled with the local wall stress, to hand over turbulence to the
resolved flow. Use it after [`wall_slip!`](@ref):

    sim_step!(sim; remeasure=(sim,t)->(wall_slip!(sim,t); wall_kick!(sim,t)), udf=wall_stress!, body=sim.body, ϵ=sim.ϵ)
"""
function wall_kick!(sim,t)
    (;flow,body,ϵ,U) = sim; (;u,f,perdir) = flow; T = eltype(u)
    band,R,a,s = wall_band(flow,u,t,body,ϵ),bbox(body,inside(flow.p)),T(sim.clock.Δt/0.3),T(t*U/2ϵ)
    @loop f[I,:] .= wall_ψ(I,u,s,band) over I ∈ grow(R)
    for i ∈ 1:3
        @loop u[I,i] += a*curl(i,I+oneunit(I)-δ(i,I),f) over I ∈ R
    end
    perBC!(u,perdir)
end
# random potential: component `k` is on the `k`-edge ending at the lower corner of cell `I`
@inline function wall_ψ(I::CartesianIndex{3},u::AbstractArray{T},s,band) where T
    (;body,t,ϵ,period) = band
    x = wrap(loc(0,I,T).-one(T)/2,period); d,n,V = measure(body,x,t;fastd²=(5ϵ/2)^2)
    ϵ/2<d<5ϵ/2 || return zero(x)
    τ = wall_τ(x-d*n,n,u,V,band)
    SVector(ntuple(Val(3)) do k
        η = (2d-n[k])/ϵ-3
        abs(η)<1 ? τ*kern(η)*noise(push(x/2ϵ,s),push(round.(Int,period/2ϵ),0),k) : zero(T)
    end)
end
