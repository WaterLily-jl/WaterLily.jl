using ReadVTK, WriteVTK, JLD2

function sphere_sim(radius = 8; D=2, mem=Array, exitBC=false)
    body = AutoBody((x,t)-> √sum(abs2,x .- (2radius+1.5)) - radius)
    D==2 && Simulation(radius.*(6,4),(1,0),radius; body, ν=radius/250, T=Float32, mem, exitBC)
    Simulation(radius.*(6,4,1),(1,0,0),radius; body, ν=radius/250, T=Float32, mem, exitBC)
end
@testset "VTKExt.jl" begin
    for D ∈ [2,3], mem ∈ arrays
        # make a simulation
        sim = sphere_sim(;D,mem);
        # make a vtk writer
        wr = vtkWriter("test_vtk_reader_$D";dir="TEST_DIR")
        sim_step!(sim,1); save!(wr, sim); close(wr)

        # re start the sim from a paraview file
        restart = sphere_sim(;D,mem);
        load!(restart; fname="test_vtk_reader_$D.pvd")

        # check that the restart is the same as the original
        @test all(sim.flow.p .== restart.flow.p)
        @test all(sim.flow.u .== restart.flow.u)
        @test all(sim.flow.μ₀ .== restart.flow.μ₀)
        @test sim.clock.Δt == restart.clock.Δt
        @test abs(sim_time(sim)-sim_time(restart))<1e-3

        # clean-up
        @test_nowarn rm("TEST_DIR",recursive=true)
        @test_nowarn rm("test_vtk_reader_$D.pvd")
    end
end

@testset "WaterLilyJLD2Ext.jl" begin
    test_dir = "TEST_DIR"; mkpath(test_dir)
    for D ∈ [2,3], mem ∈ arrays
        sim1 = sphere_sim(;D,mem)
        sim_step!(sim1, 1)
        save!("sim1_sphere.jld2", sim1; dir=test_dir)

        sim2 = sphere_sim(;D,mem)
        load!(sim2; fname="sim1_sphere.jld2", dir=test_dir)

        @test all(sim1.flow.p .== sim2.flow.p)
        @test all(sim1.flow.u .== sim2.flow.u)
        @test sim1.clock.t == sim2.clock.t && sim1.clock.it == sim2.clock.it && sim1.clock.Δt == sim2.clock.Δt

        # temporal averages
        sim = make_bl_flow(; T=Float32, mem)
        meanflow1 = MeanFlow(sim; uu_stats=true)
        for t in range(0,10;step=0.1)
            sim_step!(sim, t)
            WaterLily.update!(meanflow1, sim) # CUDA 6.5 also exports an update!
        end
        save!("meanflow.jld2", meanflow1; dir=test_dir)
        meanflow2 = MeanFlow(sim; uu_stats=true)
        WaterLily.reset!(meanflow2)
        load!(meanflow2; fname="meanflow.jld2", dir=test_dir)
        @test all(meanflow1.U .== meanflow2.U)
        @test all(meanflow1.P .== meanflow2.P)
        @test all(meanflow1.UU .== meanflow2.UU)
        @test all(meanflow1.t .== meanflow2.t)

        # files with one ghost per side (before v2.0) have no `nghost`
        jldsave(joinpath(test_dir,"old.jld2"); p=Array(sim1.flow.p), u=Array(sim1.flow.u), t=0., it=1)
        jldsave(joinpath(test_dir,"oldmean.jld2"); P=Array(meanflow1.P), U=Array(meanflow1.U), UU=nothing, t=meanflow1.t)
        @test_throws "1 ghost" load!(sim2; fname="old.jld2", dir=test_dir)
        @test_throws "1 ghost" load!(sim2; fname="old.jld2", dir=test_dir, scale=2)
        @test_throws "1 ghost" load!(meanflow2; fname="oldmean.jld2", dir=test_dir)
    end
    @test_nowarn rm(test_dir, recursive=true)
end

lin(y, c) = sum(Tuple(c); init=1f0) + sum(y .* (0.5f0, 0.25f0, 0.125f0)[1:length(y)])
offset(c, N) = SVector{N,Float32}(count(==(d), Tuple(c))/2max(1, length(c)) for d in 1:N)
function fill_lin!(a, N)
    h = Array(a)
    for c in CartesianIndices(size(h)[N+1:end]), I in CartesianIndices(size(h)[1:N])
        h[I, c] = lin(WaterLily.loc(0, I, Float32) - offset(c, N), c)
    end
    copyto!(a, h)
end
function regridded(a, n, scale, N)
    h = similar(Array(a))
    for c in CartesianIndices(size(h)[N+1:end]), I in CartesianIndices(size(h)[1:N])
        s = offset(c, N)
        h[I, c] = lin(clamp.((WaterLily.loc(0, I, Float32) - s) / scale + s, 0, SVector(n) .- 4) - s, c)
    end
    h
end

@testset "WaterLilyJLD2Ext.jl regrid" begin
    test_dir = "TEST_DIR"; mkpath(test_dir)
    for D ∈ [2,3], mem ∈ arrays
        m, scale = (16,8,8)[1:D], 2
        n = m .+ 4
        sim1 = Simulation(m, ntuple(i -> i==1, D), 4; T=Float32, mem)
        sim2 = Simulation(scale .* m .+ (16,8,8)[1:D], ntuple(i -> i==1, D), 4scale; T=Float32, mem)
        fill_lin!(sim1.flow.p, D); fill_lin!(sim1.flow.u, D)
        sim1.clock = WaterLily.Clock(0.5, 2, sim1.clock.Δt, sim1.clock.Δt⁰)
        save!("lin.jld2", sim1; dir=test_dir)
        load!(sim2; fname="lin.jld2", dir=test_dir, scale)
        @test Array(sim2.flow.p) ≈ regridded(sim2.flow.p, n, scale, D)
        @test Array(sim2.flow.u) ≈ regridded(sim2.flow.u, n, scale, D)
        @test sim_time(sim2) ≈ sim_time(sim1)
        @test sim2.clock.it == 2 && sim2.clock.Δt == WaterLily.CFL(sim2.flow)

        mean1 = MeanFlow(sim1; uu_stats=true)
        fill_lin!(mean1.P, D); fill_lin!(mean1.U, D); fill_lin!(mean1.UU, D)
        push!(mean1.t, 1f0)
        save!("linmean.jld2", mean1; dir=test_dir)
        mean2 = MeanFlow(sim2; uu_stats=true)
        load!(mean2; fname="linmean.jld2", dir=test_dir, scale)
        @test Array(mean2.P) ≈ regridded(mean2.P, n, scale, D)
        @test Array(mean2.U) ≈ regridded(mean2.U, n, scale, D)
        @test Array(mean2.UU) ≈ regridded(mean2.UU, n, scale, D)
        @test mean2.t == scale .* mean1.t
    end
    @test_nowarn rm(test_dir, recursive=true)
end
