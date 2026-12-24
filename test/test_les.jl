using WaterLily: inside, inside_u, conv_diff!, perBC!, cds, loc, div, δ
using ForwardDiff, StaticArrays

# Regression test for the udf advecting-velocity fix (branch udf-advecting-velocity):
# `mom_step!` now passes the velocity field the convective flux is evaluated on to the udf:
# `a.u⁰` in the predictor and the projected `a.u` in the corrector.
# The general udf machinery (body force, rotating frame) is already covered
# in test_flow.jl ("increasing body force", "rotating reference frame"); here we only check the
# new 3-arg advecting-velocity signature and that the 2-arg force-only fallback still dispatches.
@testset "udf advecting velocity" begin
    # 3-arg udf supplies the velocity the convective flux uses each phase
    saw = Tuple{Float64,Float64}[]
    rec!(flow, u, t; kw...) = (push!(saw, (maximum(abs, @view u[inside_u(u),:]),
                                           maximum(abs, @view flow.u[inside_u(flow.u),:]))); nothing)
    sim = Simulation((16,16),(1.0,0.0),16; U=1.0, T=Float64, mem=Array)
    empty!(saw); sim_step!(sim; udf=rec!)
    @test saw[1][1] > 1e-8       # predictor udf sees nonzero u⁰ (the fix)
    @test saw[1][2] < 1e-8       # while flow.u interior is zeroed (the old bug source)
    @test saw[end][1] > 1e-8     # corrector udf sees the nonzero projected field

    # 2-arg force-only udf still dispatches and runs once per phase (predictor + corrector)
    NG = Ref(0)
    grav!(flow, t; g=0.5) = (WaterLily.@loop flow.f[Ii] += g over Ii in CartesianIndices(flow.f); NG[]+=1; nothing)
    sim2 = Simulation((16,16),(1.0,0.0),16; U=1.0, T=Float64, mem=Array)
    sim_step!(sim2; udf=grav!, g=0.5)
    @test NG[] == 2 && all(isfinite, sim2.flow.u)
end

# `sgs!` must add the SGS flux on every face of the momentum cells, the domain boundaries included. With a constant
# eddy viscosity ∂ⱼ(2νₜS̅ᵢⱼ) is the viscous term plus νₜ∂ᵢ(∇⋅u), so it must equal the viscous part of `conv_diff!`
# (ν=1 minus ν=0) plus the difference of `div` on every velocity unknown. The field is random and not divergence-free,
# the non-periodic ghosts included, so no boundary flux is zero: both sides read the same values.
@testset "sgs! boundary fluxes" begin
    one_νₜ(I,u;Δ) = one(eltype(u))
    in_νₜ(I::CartesianIndex{n},u;Δ) where n = all(ntuple(i->1<I[i]<size(u,i),n)) ? 1+abs(u[I,1]) : oftype(u[I,1],NaN)
    for f ∈ arrays, (dims,U) ∈ (((12,10),(1,0)), ((8,6,10),(1,0,0))), perdir ∈ ((), (2,), Tuple(1:length(dims)))
        n = length(dims)
        sim = Simulation(dims,U,8; ν=0., T=Float64, mem=f, perdir); a = sim.flow
        a.u .= rand(size(a.u)...) |> f; perBC!(a.u,perdir)
        visc = similar(a.f); r₀ = similar(a.f)
        conv_diff!(visc,a.u,a.σ,cds;ν=1.,perdir); conv_diff!(r₀,a.u,a.σ,cds;ν=0.,perdir)
        a.f .= 0; sgs!(a,a.u,0.; νₜ=one_νₜ)
        N = size(a.p); u = Array(a.u); d = zeros(N); for I ∈ CartesianIndices(map(m->1:m-1,N)); d[I] = div(I,u); end
        err = Array(a.f .- (visc .- r₀)); for i ∈ 1:n, I ∈ inside(d); err[I,i] -= d[I]-d[I-δ(i,I)]; end
        for i ∈ 1:n # the unknowns of component i: not the Dirichlet face (index 2) of a non-periodic normal direction
            R = CartesianIndices(ntuple(k -> (k==i && !(k in perdir)) ? (3:N[k]-1) : (2:N[k]-1), n))
            @test maximum(abs, @view err[R,i]) < 1e-12
        end
        # varying `νₜ`: never evaluated in a ghost cell, and the fluxes telescope in a periodic box
        a.f .= 0; sgs!(a,a.u,0.; νₜ=in_νₜ); F = Array(a.f)[inside(a.p),:]
        @test all(isfinite, F)
        length(perdir)==n && @test maximum(abs, sum(F,dims=1:n)) < 1e-10
    end
end

# second order: prescribed smooth `νₜ` and velocity in a periodic box, against the exact Σⱼ∂ⱼ(νₜ(∂ⱼuᵢ+∂ᵢuⱼ))
@testset "sgs! order of accuracy" begin
    ν(x,k) = 1+sin(k*x[1]+0.3)*cos(k*x[2]+0.7)/2
    uₑ(i,x,k) = i==1 ? sin(k*x[1])*cos(k*x[2]) : -cos(k*x[1])*sin(k*x[2]+0.4)
    ∇u(i,x,k) = ForwardDiff.gradient(z -> uₑ(i,z,k), x)
    exact(i,x,k) = sum(j -> ForwardDiff.derivative(s -> (y = x+s*SA[j==1,j==2]; ν(y,k)*(∇u(i,y,k)[j]+∇u(j,y,k)[i])), 0.), 1:2)
    loc_νₜ(I,u;Δ,k) = ν(loc(0,I,eltype(u)),k) # keywords are passed on to the model
    for f ∈ arrays
        err = map((32,64)) do N
            k = 2π/N; sim = Simulation((N,N),(0,0),N; ν=0., T=Float64, mem=f, perdir=(1,2), u0=(i,x)->uₑ(i,x,k)); a = sim.flow
            a.f .= 0; sgs!(a,a.u,0.; νₜ=loc_νₜ, k); F = Array(a.f)
            maximum(abs(F[I,i]-exact(i,loc(i,I,Float64),k)) for I ∈ inside(a.p), i ∈ 1:2)/k^2
        end
        @test err[2] < 0.01 && 3.5 < err[1]/err[2] < 4.5
    end
end

# the models as written in their papers, index by index, for the gradient `g[i,j] = ∂uᵢ/∂xⱼ` of a 2D or 3D flow
function les_reference(A; Δ, Cs=0.17, Cv=0.07, Cw=0.5)
    g = zeros(3,3); n = size(A,1); g[1:n,1:n] .= A
    S = [(g[i,j]+g[j,i])/2 for i ∈ 1:3, j ∈ 1:3]
    α = [g[j,i] for i ∈ 1:3, j ∈ 1:3]
    β = [Δ^2*sum(α[m,i]*α[m,j] for m ∈ 1:3) for i ∈ 1:3, j ∈ 1:3]
    B = β[1,1]*β[2,2]-β[1,2]^2+β[1,1]*β[3,3]-β[1,3]^2+β[2,2]*β[3,3]-β[2,3]^2
    g² = [sum(g[i,k]*g[k,j] for k ∈ 1:3) for i ∈ 1:3, j ∈ 1:3]
    Sᵈ = [(g²[i,j]+g²[j,i])/2-(i==j)*(g²[1,1]+g²[2,2]+g²[3,3])/3 for i ∈ 1:3, j ∈ 1:3]
    s,d = sum(abs2,S),sum(abs2,Sᵈ)
    (Cs*Δ)^2*sqrt(2s), Cv*sqrt(B/sum(abs2,α)), (Cw*Δ)^2*d^(3/2)/(s^(5/2)+d^(5/4))
end
@testset "LES models" begin
    models = (smagorinsky,vreman,wale)
    νₜ(m,a,Δ) = (σ = a.σ; u = a.u; @inside σ[I] = m(I,u;Δ); Array(σ)[CartesianIndices(map(d->3:d,size(σ).-2))]) # away from the boundaries
    flow(f,T,dims,u0) = Simulation(dims,map(zero,dims),8; ν=0., T, mem=f, u0).flow
    for f ∈ arrays, T ∈ (Float32,Float64), dims ∈ ((12,10),(8,6,10))
        n = length(dims); tol = T==Float32 ? 2f-4 : 1e-11
        # linear velocity field: the gradient is the same in every cell
        G = SMatrix{n,n}(randn(n,n)); Gₜ = T.(G); a = flow(f,T,dims,(i,x)->(Gₜ*x)[i])
        for (m,ref) ∈ zip(models,les_reference(G;Δ=1.3))
            @test maximum(abs, νₜ(m,a,T(1.3)) .- ref) < tol*ref
        end
        # no eddy viscosity in uniform flow, nor from Vreman and WALE in pure shear, and finite for tiny gradients
        a = flow(f,T,dims,(i,x)->one(x[1])); @test all(m -> all(iszero, νₜ(m,a,one(T))), models)
        a = flow(f,T,dims,(i,x)->i==1 ? x[2]/3 : zero(x[2])); @test all(m -> maximum(abs, νₜ(m,a,one(T))) < tol, (vreman,wale))
        a = flow(f,T,dims,(i,x)->sin(x[1]+2i*x[2])/10^8)
        for m ∈ models
            a.f .= 0; sgs!(a,a.u,0; νₜ=m); @test all(isfinite, Array(a.f))
        end
        # default constants and filter width through `sim_step!`
        for m ∈ models
            sim = Simulation(dims,ntuple(i->i==1,n),8; ν=1e-3, T, mem=f, body=AutoBody((x,t)->√sum(abs2,x .- 4)-2))
            sim_step!(sim; udf=sgs!, νₜ=m); sim_step!(sim; udf=sgs!, νₜ=m, C=0.1, Δ=√n)
            @test all(isfinite, Array(sim.flow.u)) && eltype(sim.flow.σ)==T
        end
    end
end

# the filtered profile is zero in a cell inside the body and, in the sublayer (u⁺=y⁺), the centre value of the linear profile
@testset "filtered_reichardt" begin
    fr = WaterLily.filtered_reichardt
    for T ∈ (Float32,Float64), ϵ ∈ T.((2,4))
        @test fr(-1-1/2ϵ,ϵ,T(100)) == 0
        @test all(ξ -> isapprox(fr(ξ,ϵ,T(1e-3)),ξ*T(1e-3);rtol=1e-2), 1+1/2ϵ:T(0.25):4)
    end
end

# next to a flat wall, a uniform flow built from a known ϵ⁺ gives it back, no flow gives the bottom of the table,
# and the log-layer weight is off in laminar shear and on in uniform flow
@testset "band_ϵ⁺ and log_layer_weight" begin
    x,n,V,ν = SA[12f0,12f0],SA[0f0,1f0],SA[0f0,0f0],1f-3
    field(u) = (a = zeros(Float32,24,24,2); for I ∈ CartesianIndices((24,24)); a[I,1] = u(loc(1,I,Float32)[2]-12); end; a)
    for ϵ ∈ (2f0,4f0)
        band = (; ϵ, ν, table=WaterLily.ϵ⁺_table(ϵ), period=SA[0,0])
        ū(ϵ⁺) = ν/ϵ*ϵ⁺*WaterLily.convolve(ξ->WaterLily.filtered_reichardt(ξ,ϵ,ϵ⁺),Float32)/WaterLily.convolve(ξ->1f0,Float32)
        for ϵ⁺ ∈ (10f0,1f3)
            @test WaterLily.band_ϵ⁺(x,n,field(y->ū(ϵ⁺)),V,band) ≈ ϵ⁺ rtol=1e-2
        end
        @test WaterLily.band_ϵ⁺(x,n,field(y->0f0),V,band) ≈ 1f-2
        @test WaterLily.log_layer_weight(x,n,field(y->y),V,band) == 0
        @test WaterLily.log_layer_weight(x,n,field(y->1f0),V,band) == 1
    end
end

# laminar shear keeps the BDIM μ₁, and the log-law slip never breaks the bound μ₀²+(Σⱼ|μ₁ⱼ|)² ≤ 1 (|G| ≤ 1) on a tilted wall
@testset "wall_slip!" begin
    sθ,cθ = sincos(Float32(π/7))
    for f ∈ arrays
        sim = Simulation((32,32),(0,0),32; ν=1f-2, ϵ=2, body=AutoBody((x,t)->x[2]-16), T=Float32, mem=f, perdir=(1,), u0=(i,x)->i==1 ? x[2]-16 : 0f0)
        μ₁ = Array(sim.flow.μ₁); wall_slip!(sim,0f0)
        @test Array(sim.flow.μ₁) == μ₁
        sim = Simulation((32,32),(0,0),32; ν=1f-6, ϵ=2, body=AutoBody((x,t)->(x[2]-16)*cθ-(x[1]-16)*sθ), T=Float32, mem=f, u0=(i,x)->i==1 ? cθ : sθ)
        μ₁ = Array(sim.flow.μ₁); wall_slip!(sim,0f0)
        μ₀,μ₁′ = Array(sim.flow.μ₀),Array(sim.flow.μ₁); band = findall(0 .< μ₀ .< 1)
        @test all(I -> μ₀[I]^2+sum(abs,μ₁′[I,:])^2 < 1+1f-5, band)
        @test any(I -> sum(abs,μ₁′[I,:]) > sum(abs,μ₁[I,:]), band)
    end
end

# the filtered log-law profile of a known u_τ returns its wall stress u_τ²μ₀(d,ϵ) below the LES region
@testset "wall_stress! profile" begin
    for f ∈ arrays, ϵ⁺ ∈ (50f0,2f3)
        ϵ,uτ = 2f0,5f-2; ν = ϵ*uτ/ϵ⁺; body = AutoBody((x,t)->x[2]-8)
        sim = Simulation((32,32),(0,0),32; ν, ϵ, body, T=Float32, mem=f, perdir=(1,),
                         u0=(i,x)->i==1 ? uτ*WaterLily.filtered_reichardt((x[2]-8)/ϵ,ϵ,ϵ⁺) : 0f0)
        WaterLily.wall_stress!(sim.flow,sim.flow.u,0f0; body, ϵ); σ,u = Array(sim.flow.σ),Array(sim.flow.u)
        τ = [σ[I]*sqrt(2sum(abs2,WaterLily.S(I,u)))/(WaterLily.μ₀(d,ϵ)*uτ^2) for I ∈ inside(σ) for d ∈ (loc(0,I,Float32)[2]-8,) if d<ϵ && WaterLily.μ₀(d,ϵ)>0.05]
        @test !isempty(τ) && all(r -> abs(r-1) < 0.05, τ)
    end
end

# a uniform flow is divergence-free with log-like walls, so what changes is the kick; laminar shear gets none
@testset "wall_kick!" begin
    for f ∈ arrays
        d(x) = hypot(x[1]-16,x[2]-16)-8
        sim = Simulation((32,32,16),(1,0,0),16; ν=1f-5, ϵ=2, body=AutoBody((x,t)->d(x)), T=Float32, mem=f, perdir=(3,))
        u,σ = sim.flow.u,sim.flow.σ; wall_kick!(sim,1f0)
        uₐ = Array(u); kicked = findall(I -> uₐ[I]≠(I[4]==1), CartesianIndices(uₐ))
        @test !isempty(kicked) && all(I -> 1.5 < d(loc(I,Float32)) < 4.5, kicked)
        fill!(σ,0); WaterLily.@inside σ[I] = WaterLily.div(I,u)
        @test maximum(abs,σ) < 8eps(1f0)

        sim = Simulation((32,32,16),(0,0,0),32; ν=1f-2, ϵ=2, body=AutoBody((x,t)->x[2]-16), T=Float32, mem=f, perdir=(1,3), u0=(i,x)->i==1 ? x[2]-16 : 0f0)
        u = Array(sim.flow.u); wall_kick!(sim,1f0)
        @test Array(sim.flow.u) == u
    end
end
