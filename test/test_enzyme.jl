@testset "Enzyme" begin
    using Enzyme, ForwardDiff
    # Reverse mode on two end-to-end cases of test_forwarddiff.jl, against the same central differences and against
    # ForwardDiff. Enzyme does not differentiate the Simulation constructor, so each case builds its simulation first,
    # and the parameter enters in the differentiated function. Its value must equal that of the ForwardDiff case.
    reverse_derivative(after, sim, x) = autodiff(Reverse, Const(after), Active, Duplicated(sim, Enzyme.make_zero(sim)), Active(x))[1][2]
    ke(flow) = (WaterLily.@loop flow.σ[I] = WaterLily.ke(I, flow.u) over I ∈ inside(flow.p); sum(@view flow.σ[inside(flow.p)]))

    # ∂/∂Re of KE for TGV: Re enters through ν and through uBC
    tgv_sim(Re) = (sim = first(TGVsim(Array; Re)); sim_step!(sim, π/100); ke(sim.flow))
    _, TGV = TGVsim(Array)
    function tgv(sim, Re)
        κ = 2π/64; ν = 1/(κ*Re)
        sim = WaterLily.setproperties(sim; flow=WaterLily.setproperties(sim.flow; ν, uBC=(i,x,t)->TGV(i,x,t,κ,ν)))
        sim_step!(sim, π/100)
        ke(sim.flow)
    end
    # ∂/∂θ of sum(abs2, p) for a θ-rotated body: θ enters through measure!
    function plate(θ; L=32)
        s, c = sincos(θ)
        AutoBody((ξ, _) -> √sum(abs2, ξ - SA[0, clamp(ξ[1], -L/2, L/2)]) - 2, (x, _) -> SA[c -s; s c] * (x - SA[L, L]))
    end
    rotating(θ; L=32) = Simulation((2L, 2L), (1, 0), L; ν=L/100, body=plate(θ), T=typeof(θ))
    rot_sim(θ) = (sim = rotating(θ); sim_step!(sim; max_steps=10); sum(abs2, sim.flow.p))
    rot(sim, θ) = (sim.body = plate(θ); sim_step!(sim); sum(abs2, sim.flow.p)) # the one step of rot_sim

    for (golden, after, mksim, x, h, rtol) in ((tgv_sim, tgv, x -> first(TGVsim(Array; Re=x)), 1e2, 1, 1e-1),
                                              (rot_sim, rot, rotating, π/36, π/3600, 1e-3))
        @test after(mksim(x), x) == golden(x)
        d = reverse_derivative(after, mksim(x), x)
        @test d ≈ (golden(x+h) - golden(x-h))/2h rtol=rtol
        @test d ≈ ForwardDiff.derivative(golden, x) rtol=1e-10
    end
end
