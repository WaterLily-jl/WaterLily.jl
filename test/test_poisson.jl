ring0(a) = [checkbounds(Bool,a,i-1,j-1) ? a[i-1,j-1] : zero(eltype(a)) for i ∈ 1:size(a,1)+2, j ∈ 1:size(a,2)+2] # a layer of zeros around `a`
function Poisson_setup(poisson,N::NTuple{D};f=Array,T=Float32) where D
    c = ones(T,N...,D) |> f; BC!(c, ntuple(zero,D))
    x = zeros(T,N) |> f; z = copy(x)
    pois = poisson(x,c,z)
    soln = map(I->T(I.I[1]),CartesianIndices(N)) |> f
    I = first(inside(x))
    GPUArrays.@allowscalar @. soln -= soln[I]
    z = mult!(pois,soln)
    solver!(pois)
    GPUArrays.@allowscalar @. x -= x[I]
    return L₂(x-soln)/L₂(soln),pois
end

@testset "Poisson.jl" begin
    for f ∈ arrays
        err,pois = Poisson_setup(Poisson,(7,7);f)
        @test GPUArrays.@allowscalar parent(pois.D)==f(ring0(Float32[0 0 0 0 0; 0 -2 -3 -2 0; 0 -3 -4 -3 0;  0 -2 -3 -2 0; 0 0 0 0 0]))
        @test GPUArrays.@allowscalar parent(pois.iD)≈f(ring0(Float32[0 0 0 0 0; 0 -1/2 -1/3 -1/2 0; 0 -1/3 -1/4 -1/3 0;  0 -1/2 -1/3 -1/2 0; 0 0 0 0 0]))
        @test err < 1e-5
        err,pois = Poisson_setup(Poisson,(2^6+4,2^6+4);f)
        @test err < 5e-6          # looser solve at default tol=2e-3 than the old extensive default
        @test pois.n[] < 340
        @test WaterLily.L∞(pois) < 2e-3   # max-norm (L∞) tolerance is met
        err,pois = Poisson_setup(Poisson,(2^4+4,2^4+4,2^4+4);f)
        @test err < 1e-6
        @test pois.n[] < 40
    end
    for f ∈ arrays
        Ng = (8,8,8)
        σ1 = rand(Ng...) |> f
        σ2 = rand(Ng...) |> f
        @test GPUArrays.@allowscalar WaterLily.perdot(σ1,σ2,())    ≈ sum(σ1[I]*σ2[I] for I∈CartesianIndices(σ1))
        @test GPUArrays.@allowscalar WaterLily.perdot(σ1,σ2,(1,))  ≈ sum(σ1[I]*σ2[I] for I∈inside(σ1))
        @test GPUArrays.@allowscalar WaterLily.perdot(σ1,σ2,(1,2)) ≈ sum(σ1[I]*σ2[I] for I∈inside(σ1))
    end
    for f ∈ arrays # fused residual norms match the separate ones and keep the eltype
        N = (10,12,8); pois = Poisson(f(zeros(Float32,N)),f(ones(Float32,N...,3)),f(zeros(Float32,N)))
        copyto!(pois.r,rand(Float32,N...) .- 0.5f0)
        r₁,r∞ = WaterLily.L₁L∞(pois)
        @test WaterLily.L₁L∞(pois) isa Tuple{Float32,Float32}
        @test r₁ ≈ WaterLily.L₁(pois) && r∞ == WaterLily.L∞(pois)
    end
    for f ∈ arrays # A maps a constant to exactly 0, even where the Float32 D ≠ -ΣL (L=1/ρ with ρ=1e-3)
        N = (10,10,10); L = fill(1f0/1f-3,N...,3); BC!(L,ntuple(zero,3))
        pois = Poisson(f(zeros(Float32,N)),f(L),f(zeros(Float32,N)))
        for c ∈ (-0.1f0,-0.45f0)
            @test all(iszero,Array(mult!(pois,f(fill(c,N)))))
        end
    end
end

@testset "Red-black Gauss-Seidel sweeps" begin # every interior cell of the swept colour, also with odd sizes
    sweep_ref!(ϵ,r,L,iD,k₀) = for I ∈ inside(ϵ); isodd(sum(I.I .- 1)+k₀) && (ϵ[I] = WaterLily.gauss(I,r,L,iD,ϵ)); end
    for f ∈ arrays, dims ∈ ((10,11),(10,12,8),(10,9,7))
        D = length(dims); L = rand(dims...,D); BC!(L,ntuple(i->0.,D))
        p = Poisson(f(zeros(dims)),f(L),f(rand(dims...))); copyto!(p.r,rand(dims...)); copyto!(p.ϵ,rand(dims...))
        ϵ,r,iD = Array(p.ϵ),Array(p.r),Array(p.iD)
        for k₀ ∈ 1:4
            WaterLily.@loop WaterLily.gauss_rb(p.ϵ,p.r,p.L,p.iD,k₀,I) over I ∈ WaterLily.half_range(p.ϵ)
            sweep_ref!(ϵ,r,L,iD,k₀)
        end
        @test Array(p.ϵ) ≈ ϵ
    end
end

@testset "MultiLevelPoisson.jl" begin
    # full-coarsening up/down
    I = CartesianIndex(5,4,3)
    @test all(WaterLily.down(J)==I for J ∈ WaterLily.up(I))
    @test_throws AssertionError("MultiLevelPoisson requires size=a2ⁿ, where n>2") Poisson_setup(MultiLevelPoisson,(15+4,3^4+4))

    # semi-coarsening masks: coarsen only divisible (even and >6) directions
    @test WaterLily.coarsen_mask((20,20,8)) == (true,true,true)
    @test WaterLily.coarsen_mask((20,20,6)) == (true,true,false) # 6 is not >6
    @test WaterLily.coarsen_mask((20,19,8)) == (true,false,true) # 19 is odd
    # masked up/down: flagged dims coarsen 2×, rest frozen
    c = (true,true,false); I = CartesianIndex(4,3,5)
    @test all(WaterLily.down(J,c)==I for J ∈ WaterLily.up(I,c))  # down∘up identity
    @test all(J.I[3]==I.I[3] for J ∈ WaterLily.up(I,c))          # frozen direction
    @test collect(WaterLily.up(I,(true,true,true))) == collect(WaterLily.up(I)) # all-true = full coarsening

    err,pois = Poisson_setup(MultiLevelPoisson,(12,12))
    @test pois.levels[3].D == ring0(Float32[0 0 0 0; 0 -2 -2 0; 0 -2 -2 0; 0 0 0 0])
    @test err < 1e-5

    pois.levels[1].L[6:7,:,1].=0
    WaterLily.update!(pois)
    @test pois.levels[3].D == ring0(Float32[0 0 0 0; 0 -1 -1 0; 0 -1 -1 0; 0 0 0 0])

    for f ∈ arrays
        err,pois = Poisson_setup(MultiLevelPoisson,(2^6+4,2^6+4);f)
        @test err < 1e-6
        @test pois.n[] ≤ 4
        @test WaterLily.L∞(pois.levels[1]) < 2e-3   # max-norm (L∞) tolerance is met at default tol=2e-3
        err,pois = Poisson_setup(MultiLevelPoisson,(2^4+4,2^4+4,2^4+4);f)
        @test err < 1e-6
        @test pois.n[] ≤ 3
    end

    # semi-coarsening check
    let H=2^4,R=H÷4,ctr=SA[4H,H÷2]        # 2D 8:1 channel with 50% blocking circle
        sim=Simulation((8H,H),(1,0),R;ν=R/100,body=AutoBody((x,t)->√sum(abs2,x-ctr)-R),T=Float32)
        foreach(_->sim_step!(sim;remeasure=false),1:4)
        @test all(sim.pois.n .≤ 10) && !any(isnan.(sim.pois.n))
    end
    let H=2^3,R=H÷4,ctr=SA[4H,H÷2,H÷2]   # 3D 8:1:1 duct with 50% blocking sphere
        sim=Simulation((8H,H,H),(1,0,0),R;ν=R/100,body=AutoBody((x,t)->√sum(abs2,x-ctr)-R),T=Float32)
        foreach(_->sim_step!(sim;remeasure=false),1:4)
        @test all(sim.pois.n .≤ 12) && !any(isnan.(sim.pois.n))
    end
end
