@testset "Enzyme" begin
    using Enzyme, ForwardDiff
    # Reverse mode on two end-to-end cases of test_forwarddiff.jl, against the same central differences and against
    # ForwardDiff. Enzyme does not differentiate the Simulation constructor, so each case builds its simulation first,
    # and the parameter enters in the differentiated function. Its value must equal that of the ForwardDiff case.
    reserve!(v, n) = (l = length(v); resize!(v, l+n); v[l+1:end] .= 0; resize!(v, l)) # push! must not move Δt: EnzymeAD/Enzyme.jl#3978
    function reverse_derivative(after, sim, x)
        dflow, dpois = Enzyme.make_zero((sim.flow, sim.pois)) # one call: pois shares arrays with flow
        reserve!(sim.flow.Δt, 100); reserve!(dflow.Δt, 100)
        autodiff(set_runtime_activity(Reverse), Const(after), Active, Duplicated(sim.flow, dflow),
                 Duplicated(sim.pois, dpois), Const(sim.body), Active(x))[1][4]
    end
    ke(flow) = (WaterLily.@loop flow.σ[I] = WaterLily.ke(I, flow.u) over I ∈ inside(flow.p); sum(@view flow.σ[inside(flow.p)]))

    # ∂/∂Re of KE for TGV: Re enters through ν and through uBC
    tgv_sim(Re) = (sim = first(TGVsim(Array; Re)); sim_step!(sim, π/100); ke(sim.flow))
    _, TGV = TGVsim(Array)
    function tgv(flow, pois, body, Re)
        κ = 2π/64; ν = 1/(κ*Re)
        flow = WaterLily.setproperties(flow; ν, uBC=(i,x,t)->TGV(i,x,t,κ,ν))
        while WaterLily.time(flow)/64 < π/100 # sim_step!(sim, π/100) with U = 1, L = 64
            measure!(flow, body; t=sum(flow.Δt)); WaterLily.update!(pois); mom_step!(flow, pois)
        end
        ke(flow)
    end
    # ∂/∂θ of sum(abs2, p) for a θ-rotated body: θ enters through measure!
    function plate(θ; L=32)
        s, c = sincos(θ)
        AutoBody((ξ, _) -> √sum(abs2, ξ - SA[0, clamp(ξ[1], -L/2, L/2)]) - 2, (x, _) -> SA[c -s; s c] * (x - SA[L, L]))
    end
    rotating(θ; L=32) = Simulation((2L, 2L), (1, 0), L; ν=L/100, body=plate(θ), T=typeof(θ))
    rot_sim(θ) = (sim = rotating(θ); sim_step!(sim; max_steps=10); sum(abs2, sim.flow.p))
    function rot(flow, pois, body, θ) # the constructor's measure!, then the one step of rot_sim
        b = plate(θ)
        measure!(flow, b); WaterLily.update!(pois)
        measure!(flow, b; t=sum(flow.Δt)); WaterLily.update!(pois); mom_step!(flow, pois)
        sum(abs2, flow.p)
    end

    for (golden, after, mksim, x, h, rtol) in ((tgv_sim, tgv, x -> first(TGVsim(Array; Re=x)), 1e2, 1, 1e-1),
                                              (rot_sim, rot, rotating, π/36, π/3600, 1e-3))
        sim = mksim(x)
        @test after(sim.flow, sim.pois, sim.body, x) == golden(x)
        d = reverse_derivative(after, mksim(x), x)
        @test d ≈ (golden(x+h) - golden(x-h))/2h rtol=rtol
        @test d ≈ ForwardDiff.derivative(golden, x) rtol=1e-10
    end
end
