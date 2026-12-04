using WaterLily: inside, inside_u, sgs!, conv_diff!, perBC!, cds, loc, div, δ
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
    one_νₜ(I; S, Cs, Δ) = one(eltype(S))
    S_νₜ(I; S, Cs, Δ) = abs(S[I,1,1])
    for f ∈ arrays, (dims,U) ∈ (((12,10),(1,0)), ((8,6,10),(1,0,0))), perdir ∈ ((), (2,), Tuple(1:length(dims)))
        n = length(dims)
        sim = Simulation(dims,U,8; ν=0., T=Float64, mem=f, perdir); a = sim.flow
        a.u .= rand(size(a.u)...) |> f; perBC!(a.u,perdir)
        visc = similar(a.f); r₀ = similar(a.f)
        conv_diff!(visc,a.u,a.σ,cds;ν=1.,perdir); conv_diff!(r₀,a.u,a.σ,cds;ν=0.,perdir)
        a.f .= 0; S = zeros(size(a.p)...,n,n) |> f
        sgs!(a,a.u,0.; νₜ=one_νₜ, S, Cs=0.2, Δ=1.)
        N = size(a.p); u = Array(a.u); d = zeros(N); for I ∈ CartesianIndices(map(m->1:m-1,N)); d[I] = div(I,u); end
        err = Array(a.f .- (visc .- r₀)); for i ∈ 1:n, I ∈ inside(d); err[I,i] -= d[I]-d[I-δ(i,I)]; end
        for i ∈ 1:n # the unknowns of component i: not the Dirichlet face (index 2) of a non-periodic normal direction
            R = CartesianIndices(ntuple(k -> (k==i && !(k in perdir)) ? (3:N[k]-1) : (2:N[k]-1), n))
            @test maximum(abs, @view err[R,i]) < 1e-12
        end
        # varying `νₜ`: never read in a ghost cell, where `S` is not set, and the fluxes telescope in a periodic box
        a.f .= 0; S .= NaN; sgs!(a,a.u,0.; νₜ=S_νₜ, S, Cs=0.2, Δ=1.); F = Array(a.f)[inside(a.p),:]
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
    loc_νₜ(I; S, Cs, Δ) = ν(loc(0,I,eltype(S)),Cs) # `Cs` carries the wavenumber
    for f ∈ arrays
        err = map((32,64)) do N
            k = 2π/N; sim = Simulation((N,N),(0,0),N; ν=0., T=Float64, mem=f, perdir=(1,2), uλ=(i,x)->uₑ(i,x,k)); a = sim.flow
            a.f .= 0; sgs!(a,a.u,0.; νₜ=loc_νₜ, S=zeros(N+2,N+2,2,2) |> f, Cs=k, Δ=1.); F = Array(a.f)
            maximum(abs(F[I,i]-exact(i,loc(i,I,Float64),k)) for I ∈ inside(a.p), i ∈ 1:2)/k^2
        end
        @test err[2] < 0.01 && 3.5 < err[1]/err[2] < 4.5
    end
end
