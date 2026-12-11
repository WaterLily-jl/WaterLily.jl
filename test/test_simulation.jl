@testset "WaterLily.jl" begin
    radius = 8; ν=radius/250; T=Float32; nm = radius.*(4,4)
    circle(x,t) = √sum(abs2,x .- 2radius) - radius
    move(x,t) = x-SA[t,0]
    accel(x,t) = x-SA[2t^2,0]
    plate(x,t) = √sum(abs2,x - SA[clamp(x[1],-radius+2,radius-2),0])-2
    function rotate(x,t)
        s,c = sincos(t/radius+1); R = SA[c s ; -s c]
        R * (x .- 2radius)
    end
    function bend(xy,t) # into ≈ circular arc
        x,y = xy .- 2radius; κ = 2t/radius^2+0.2f0/radius
        return SA[x+x^3*κ^2/6,y-x^2*κ/2]
    end
    # Test sim_time, and sim_step! stopping time
    sim = Simulation(nm,(1,0),radius; body=AutoBody(circle), ν, T)
    # concretely typed fields, so `sim_step!` and `measure!(sim)` dispatch statically
    @test all(isconcretetype,fieldtypes(typeof(sim)))
    @test all(isconcretetype,fieldtypes(typeof(sim.pois)))
    @test all(isconcretetype,fieldtypes(typeof(sim.flow)))
    @test sim_time(sim) == 0 && sim.clock.it == 0 && sim.clock.Δt == sim.clock.Δt⁰ == T(0.25)
    @test sim.clock.t isa Float64 && WaterLily.time(sim) isa T # accumulated in Float64, used as T
    @test !ismutabletype(typeof(sim.flow)) # the Simulation keeps the time, in an immutable Clock
    @test isbitstype(typeof(sim.clock)) && !ismutabletype(WaterLily.Clock)
    @test WaterLily.tick(WaterLily.Clock(1.0,3,0.5f0,0.25f0),0.75) === WaterLily.Clock(1.5,4,0.75f0,0.5f0)
    sim_step!(sim,0.1,remeasure=false)
    @test sim_time(sim) ≥ 0.1 > (WaterLily.time(sim)-sim.clock.Δt⁰)*sim.U/sim.L
    # time bookkeeping: `Δt` is the next step, `Δt⁰` the last one, `it` the steps taken
    clk = sim.clock; t, it, Δt = clk.t, clk.it, clk.Δt
    @test isnothing(sim_step!(sim,remeasure=false))
    @test sim.clock.it == it+1 && sim.clock.t == t+Δt && sim.clock.Δt⁰ == Δt
    @test clk.it == it # a saved clock is a snapshot, so a step can be reverted with `sim.clock = clk`
    @test WaterLily.time(sim) == T(sim.clock.t)
    @test sim.clock.Δt == WaterLily.CFL(sim.flow)
    sim_step!(sim,10;max_steps=3,remeasure=false)
    @test sim.clock.it == it+4
    for mem ∈ arrays, exitBC ∈ (true,false)
        # Test that remeasure works perfectly when V = U = 1
        sim = Simulation(nm,(1,0),radius; body=AutoBody(circle,move), ν, T, mem, exitBC)
        sim_step!(sim)
        @test all(sim.flow.u[:,radius,1].≈1)
        # @test all(sim.pois.n .== 0)
        # Test accelerating from U=0 to U=1
        sim = Simulation(nm,(0,0),radius; U=1, body=AutoBody(circle,accel), ν, T, mem, exitBC)
        sim_step!(sim)
        @test length(sim.pois.n)==2 && all(sim.pois.n .<5)
        @test maximum(sim.flow.u) > maximum(sim.flow.V) > 0
        # Test that non-uniform V doesn't break
        sim = Simulation(nm,(0,0),radius; U=1, body=AutoBody(plate,rotate), ν, T, mem, exitBC)
        sim_step!(sim)
        @test length(sim.pois.n)==2 && all(sim.pois.n .<5)
        @test 1 > sim.clock.Δt > 0.5
        # Test that divergent V doesn't break
        sim = Simulation(nm,(0,0),radius; U=1, body=AutoBody(plate,bend), ν, T, mem, exitBC)
        sim_step!(sim)
        @test length(sim.pois.n)==2 && all(sim.pois.n .<5)
        @test 1.2 > sim.clock.Δt > 0.8
        # Mixed-type `uBC` and tuple `u0` are converted to T (they are indexed inside GPU kernels)
        sim = Simulation(nm,(1.0,0),radius; u0=(1,0.5), T, mem, exitBC)
        @test sim.flow.uBC === (T(1),T(0))
        @test all(sim.flow.u[3:end-2,3:end-2,2] .== T(0.5))
    end
    # Test flow_ctor factory: explicit lambda wrapping Flow produces a working simulation
    sim = Simulation(nm,(1,0),radius; body=AutoBody(circle), ν, T,
                     flow_ctor=(d,u;kw...)->Flow(d,u;kw...))
    @test sim.flow isa Flow
    sim_step!(sim,0.5,remeasure=false)
    @test all(isfinite, sim.flow.u)

    # Test pois_ctor factory: explicit lambda wrapping MultiLevelPoisson produces a working simulation
    sim = Simulation(nm,(1,0),radius; body=AutoBody(circle), ν, T,
                     pois_ctor=flow->MultiLevelPoisson(flow.p,flow.μ₀,flow.σ))
    @test sim.pois isa MultiLevelPoisson
    sim_step!(sim,0.5,remeasure=false)
    @test all(isfinite, sim.flow.u)

    # `poisson_kwargs` reaches both projections and not `udf`; the impulsive start needs more than one V-cycle
    sim = Simulation(nm,(1,0),radius; body=AutoBody(circle), ν, T)
    sim_step!(sim; udf=(a,t)->nothing, poisson_kwargs=(;itmx=1))
    @test sim.pois.n == [1,1]

    # Initial-condition keyword `u0` and its deprecated alias `uλ`
    # Test to be removed in WL 2.0
    ic(i,x) = i==1 ? 2.0f0 : 0.0f0
    zeroic(i,x) = 0.0f0
    # `u0` sets the interior initial velocity
    simu0 = Simulation((16,16),(1,0),16; u0=ic, T=Float32)
    @test all(≈(2.0f0), simu0.flow.u[3:14,3:14,1])
    # `uλ` is a deprecated alias for `u0`: it warns once and gives the same field
    simuλ = @test_logs (:warn, r"uλ.*deprecated") match_mode=:any Simulation((16,16),(1,0),16; uλ=ic, T=Float32)
    @test simuλ.flow.u == simu0.flow.u
    # `u0` takes precedence over `uλ` when both are supplied
    simboth = Simulation((16,16),(1,0),16; u0=ic, uλ=zeroic, T=Float32)
    @test simboth.flow.u == simu0.flow.u
    # the resolver returns the active initial condition
    @test WaterLily.ic_kwarg(ic, nothing) === ic
    @test WaterLily.ic_kwarg(nothing, nothing) === nothing
end
