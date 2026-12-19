@testset "ForwardDiff" begin
    using ForwardDiff
    # the time is accumulated in a Float64-valued Dual and used in kernels as T
    let T = ForwardDiff.Dual{Nothing,Float32,1}, t = WaterLily.Clock(one(T)).t
        @test t isa ForwardDiff.Dual{Nothing,Float64,1} && T(t) isa T
    end
    # Bypass extract_jacobian/valtype in ForwardDiff.jl so nested FD
    # works inside GPU kernels. Sanity-check that they match stock ForwardDiff,
    # both with a plain Float input and with an outer-Dual eltype (the nested
    # case that actually crashed extract_jacobian on GPU codegen).
    sdfn(ξ) = √sum(abs2, ξ) - 1
    rotmap(x, θ) = SA[cos(θ) -sin(θ); sin(θ) cos(θ)] * x
    x0 = SVector(0.5, 0.7); θ0 = 0.3
    @test WaterLily.gradient(sdfn, x0) ≈ ForwardDiff.gradient(sdfn, x0)
    @test WaterLily.jacobian(y -> rotmap(y, θ0), x0) ≈ ForwardDiff.jacobian(y -> rotmap(y, θ0), x0)
    @test WaterLily.derivative(t -> rotmap(x0, t), θ0) ≈ ForwardDiff.derivative(t -> rotmap(x0, t), θ0)
    let outer_tag = typeof(ForwardDiff.Tag(identity, Float64)),
        θd = ForwardDiff.Dual{outer_tag}(θ0, 1.0),
        ref = ForwardDiff.derivative(t -> sum(ForwardDiff.jacobian(y -> rotmap(y, t), x0)), θ0)
        @test ForwardDiff.partials(sum(WaterLily.jacobian(y -> rotmap(y, θd), x0)), 1) ≈ ref
            end
    # `_iv` and `_ip` unwrap only the inner tag, so an outer-tag Dual keeps its partials
    let outer_tag = typeof(ForwardDiff.Tag(identity, Float64)),
        y = ForwardDiff.Dual{outer_tag}(2.0, 1.0), dy = ForwardDiff.Dual{outer_tag}(3.0, 4.0),
        x = ForwardDiff.Dual{WaterLily._InnerTag}(y, dy)
        @test WaterLily._iv(x) === y && WaterLily._iv(y) === y
        @test WaterLily._ip(x, 1) === dy && WaterLily._ip(y, 1) === zero(y)
    end

    # Tight kernel-level reproducer of the original GPU bug: call AutoBody.measure
    # inside a @kernel under outer Dual eltype. Without the fix, AutoBody.measure
    # uses stock ForwardDiff.jacobian → extract_jacobian → valtype → DualMismatchError
    # inside the kernel and crashes with KernelException. The body is a line segment
    # (not rotationally symmetric), so the integrated normal genuinely depends on θ.
    function measure_sum(θ, mem; L=16)
        body = AutoBody((ξ, _) -> √sum(abs2, ξ - SA[0, clamp(ξ[1], -L/2, L/2)]) - 2,
                        (x, _) -> SA[cos(θ) -sin(θ); sin(θ) cos(θ)] * (x - SA[L, L]))
        out = mem(zeros(typeof(θ), 2L, 2L))
        WaterLily.@loop out[I] = WaterLily.measure(body, WaterLily.loc(0, I, typeof(θ)), zero(typeof(θ)))[2][1] over I ∈ CartesianIndices(out)
        sum(out)
    end
    cpu_kd = ForwardDiff.derivative(t -> measure_sum(t, Array), 0.3)
    for f ∈ arrays
        @test ForwardDiff.derivative(t -> measure_sum(t, f), 0.3) ≈ cpu_kd rtol=1e-3
    end

    # A RigidMap whose position, velocity AND time carry an outer Dual, as in a differentiated
    # flow, where Δt depends on the parameter. The velocity overload used to fire on any Dual
    # time, mistaking the outer one for `derivative`'s seed: -Inf/NaN on the CPU and a
    # MethodError inside a kernel.
    function rigid_measure(p)
        body = AutoBody((x,_)->√sum(abs2,x)-4, RigidMap(SA[16,16.8+p]; V=SA[zero(p),0.3+2p], ω=p))
        d,n,V = measure(body, SA[14.0,15.0+zero(p)], 0.5+3p)
        [d; n; V]
    end
    h = 1e-6
    @test ForwardDiff.derivative(rigid_measure, 0.0) ≈ (rigid_measure(h)-rigid_measure(-h))/2h rtol=1e-6
    function rigid_sum(p, mem; L=16)
        body = AutoBody((x,_)->√sum(abs2,x)-4, RigidMap(SA[L,L+p]; V=SA[zero(p),0.3+2p], ω=p))
        out = mem(zeros(typeof(p), 2L, 2L)); t = 0.5+3p
        WaterLily.@loop out[I] = sum(WaterLily.measure(body, WaterLily.loc(0, I, typeof(p)), t)[3]) over I ∈ CartesianIndices(out)
        sum(out)
    end
    h = 1e-6
    drigid_fd = (rigid_sum(h, Array) - rigid_sum(-h, Array)) / 2h
    for f ∈ arrays
        @test ForwardDiff.derivative(p -> rigid_sum(p, f), 0.0) ≈ drigid_fd rtol=1e-6
    end

    # The limiters hold no call with Duals, and a `@loop` kernel over Duals is compiled fully inlined where the backend can
    let T = ForwardDiff.Dual{Nothing,Float32,2}
        calls(λ) = count(s -> Meta.isexpr(s, :invoke), first(only(code_typed(λ, NTuple{3,T}))).code)
        @test all(iszero ∘ calls, (WaterLily.quick, WaterLily.vanLeer, WaterLily.cds))
        # measured with known types, as in `@loop` (Julia 1.11's `@allocated` would count the boxed result of a dynamic call)
        allocs(b, ::Type{S}) where S = @allocated WaterLily.kernel_backend(b, S)
        for f ∈ arrays
            b = get_backend(f(zeros(Float32,2))); bT = WaterLily.kernel_backend(b, T)
            @test WaterLily.kernel_backend(b, Float32) === b
            @test hasproperty(bT, :always_inline) ? bT.always_inline : bT === b
            @test iszero(allocs(b, T))
        end
    end

    # End-to-end ForwardDiff AD
    # ∂/∂Re of KE for TGV
    function tgv_sim(Re, mem)
        sim,_ = TGVsim(mem; Re)
        sim_step!(sim,π/100)
        WaterLily.@loop sim.flow.σ[I] = WaterLily.ke(I, sim.flow.u) over I ∈ inside(sim.flow.p)
        sum(@view sim.flow.σ[inside(sim.flow.p)])
    end
    # ∂/∂Lift of spinning cylinder lift generation
    rot(θ) = SA[cos(θ) -sin(θ); sin(θ) cos(θ)]  # rotation matrix
    function spinning(ξ, mem; D=16, Re=500)
        C,R,U = SA[D,D],D÷2,1
        body = AutoBody((x,t)->√(x'*x)-R,          # circle sdf
                        (x,t)->rot(ξ*U*t/R)*(x-C)) # center & spin!
        Simulation((2D,2D), (U,0), D; ν=U*D/Re, body, mem, T=typeof(ξ))
    end
    function spin_sim(ξ, mem)
        sim = spinning(ξ, mem)
        sim_step!(sim, 1; remeasure=false)
        WaterLily.total_force(sim)[2]/(ξ^2*sim.U^2*sim.L)
    end
    # ∂/∂θ of sum(sim.flow.p) for a θ-rotated body
    function rotating(θ, mem; L=32, U=1, Re=100)
        s, c = sincos(θ)
        body = AutoBody((ξ, _) -> √sum(abs2, ξ - SA[0, clamp(ξ[1], -L/2, L/2)]) - 2,
                        (x, _) -> SA[c -s; s c] * (x - SA[L, L]))
        Simulation((2L, 2L), (U, 0), L; ν=U*L/Re, body, T=typeof(θ), mem)
    end
    rot_sim(θ, mem) = (sim = rotating(θ, mem); sim_step!(sim; max_steps=10); sum(sim.flow.p))

    # Compare derivative between FD, AD_CPU and AD_GPU
    h = 1
    dtgv_fd = (tgv_sim(1e2+h, Array) - tgv_sim(1e2-h, Array)) / 2h
    h = 1e-6
    dspin_fd = (spin_sim(2+h, Array) - spin_sim(2-h, Array)) / 2h
    h = π/36/100
    drot_fd = (rot_sim(π/36+h, Array) - rot_sim(π/36-h, Array)) / 2h

    for f ∈ arrays
        @test ForwardDiff.derivative(x -> tgv_sim(x, f), 1e2) ≈ dtgv_fd rtol=1e-1
        @test ForwardDiff.derivative(x -> spin_sim(x, f), 2.0) ≈ dspin_fd rtol=√1e-6 # in Float32 the derivative moves by up to 17% when ν moves by one ulp
        @test ForwardDiff.derivative(x -> rot_sim(x, f), π/36) ≈ drot_fd rtol=1e-3
    end
end
