import WaterLily: ×
@testset "Metrics.jl" begin
    J = CartesianIndex(2,3,4); x = loc(0,J,Float64); px = prod(x)
    @test WaterLily.shiftDir(1,3,2) == 3
    @test WaterLily.shiftDir(1,4,-1) == 4
    @test WaterLily.shiftDir(4,4,1) == 1
    # metrics keep the element type of the field
    u32 = zeros(Float32,3,4,5,3); apply!((i,x)->x[i]+prod(x),u32)
    @test (@inferred WaterLily.ke(J,u32)) isa Float32
    @test (@inferred WaterLily.ω_θ(J,(0,0,1),x .+ (0,1,2),u32)) isa Float32 # Float64 `center` is converted
    @test WaterLily.ω_θ(J,(0,0,1),x,u32) === 0f0 # on the axis
    for f ∈ arrays
        u = zeros(3,4,5,3) |> f; apply!((i,x)->x[i]+prod(x),u)
        p = zeros(3,4,5) |> f
        @inside p[I] = WaterLily.ke(I,u)
        @test GPUArrays.@allowscalar p[J]==0.5*sum(abs2,x .+ px)
        @inside p[I] = WaterLily.ke(I,u,x)
        @test GPUArrays.@allowscalar p[J]==1.5*px^2
        @inside p[I] = WaterLily.λ₂(I,u)
        @test GPUArrays.@allowscalar p[J]≈1
        ω = (1 ./ x)×repeat([px],3)
        @inside p[I] = WaterLily.curl(2,I,u)
        @test GPUArrays.@allowscalar p[J]==ω[2]
        f==Array && @test WaterLily.ω(J,u)≈ω
        @inside p[I] = WaterLily.ω_mag(I,u)
        @test GPUArrays.@allowscalar p[J]==sqrt(sum(abs2,ω))
        @inside p[I] = WaterLily.ω_θ(I,(0,0,1),x .+ (0,1,2),u)
        @test GPUArrays.@allowscalar p[J]≈ω[1]
        # ω at the cell centre for quadratic fields: catches sign, scale, component and location (edge) errors
        u2 = zeros(8,8,2) |> f; apply!((i,x)-> i==1 ? -x[2]^2 : x[1]^2, u2) # ω = 2(x+y)
        p2 = zeros(8,8) |> f; @inside p2[I] = WaterLily.ω(I,u2)
        r2 = zeros(8,8) |> f; apply!(x->2(x[1]+x[2]), r2)
        @test Array(p2)[2:7,2:7] ≈ Array(r2)[2:7,2:7]
        u3 = zeros(8,8,8,3) |> f; apply!((i,x)->x[(i+1)%3+1]^2, u3) # u = (z²,x²,y²), ω = 2(y,z,x)
        p3,r3 = zeros(8,8,8) |> f, zeros(8,8,8) |> f
        @test all(1:3) do i
            @inside p3[I] = WaterLily.ω(I,u3)[i]; apply!(x->2x[i%3+1], r3)
            Array(p3)[2:7,2:7,2:7] ≈ Array(r3)[2:7,2:7,2:7]
        end
        # test helicity
        u_h = zeros(6,6,6,3) |> f; apply!((i,x)-> i==1 ? x[1] : 0.0, u_h)
        ω_h = zeros(6,6,6,3) |> f; apply!((i,x)-> i==1 ? x[2]-0.5 + 1 : 0.0, ω_h)
        I_h = CartesianIndex(3,3,3)
        T_h = eltype(u_h)
        umid = loc(0,I_h,T_h)[1]; ωmid=loc(0,I_h,T_h)[2]+1
        @test GPUArrays.@allowscalar WaterLily.helicity(I_h,u_h,ω_h) == umid*ωmid

        apply!((x)->1,p)
        @test WaterLily.L₂(p)≈prod(size(p).-2)
        @test WaterLily.L₂(p,CartesianIndices((2:2,2:3,2:4)))≈6
        # test force routines
        N = 32
        p = zeros(N,N) |> f; df₂ = zeros(N,N,2) |> f; df₃ = zeros(N,N,N,3) |> f
        @inside p[I] = loc(0, I, eltype(p))[2]
        body = AutoBody((x,t)->√sum(abs2,x.-(N/2))-N÷4,(x,t)->x)
        force = WaterLily.pressure_force(p,df₂,body)
        @test sum(abs,force/(π*(N/4)^2) - [0,1]) < 2e-4
        p₃ = zeros(N,N,N) |> f; apply!(x->x[2],p₃)
        @test sum(abs,WaterLily.pressure_force(p₃,df₃,body)/(4π*(N/4)^3/3) - [0,1,0]) < 2e-5
        box = AutoBody((x,t)->(q = abs.(x .- 32.3) .- 12; √sum(abs2,max.(q,0))+min(maximum(q),0))) # true sdf, NaN hessian inside
        pb = zeros(64,64) |> f; apply!(x->x[2],pb)
        @test sum(abs,WaterLily.pressure_force(pb,zeros(64,64,2) |> f,box)/24^2 - [0,1]) < 1e-3
        # stress tensor
        u₂ = zeros(N,N,2) |> f
        u₃ = zeros(N,N,N,3) |> f
        @test GPUArrays.@allowscalar all(2WaterLily.S(CartesianIndex(N÷2,N÷2),u₂) .≈ 0)
        @test GPUArrays.@allowscalar all(2WaterLily.S(CartesianIndex(N÷2,N÷2,N÷2),u₃) .≈ 0)
        apply!((i,x)->x[i],u₂) # uniform gradient
        apply!((i,x)->x[i],u₃)
        @test GPUArrays.@allowscalar all(2WaterLily.S(CartesianIndex(N÷2,N÷2),u₂) .≈ SA[2 0; 0 2])
        @test GPUArrays.@allowscalar all(2WaterLily.S(CartesianIndex(N÷2,N÷2,N÷2),u₃) .≈ SA[2 0 0; 0 2 0; 0 0 2])
        apply!((i,x)->x[i%2+1],u₂) # shear
        apply!((i,x)->x[i%3+1],u₃)
        @test GPUArrays.@allowscalar all(2WaterLily.S(CartesianIndex(N÷2,N÷2),u₂) .≈ SA[0 2; 2 0])
        @test GPUArrays.@allowscalar all(2WaterLily.S(CartesianIndex(N÷2,N÷2,N÷2),u₃) .≈ SA[0 1 1; 1 0 1; 1 1 0])
        # a uniform pressure gives no force or moment on an off-grid body (#369)
        p₂ = fill(1.0,N,N) |> f; p₃ = fill(1.0,N,N,N) |> f
        circ = AutoBody((x,t)->√sum(abs2,x.-SA[N/2+0.3,N/2+0.7])-N/4)
        ball = AutoBody((x,t)->√sum(abs2,x.-SA[N/2+0.3,N/2+0.7,N/2-0.4])-N/4)
        @test maximum(abs,WaterLily.pressure_force(p₂,df₂,circ)) < 1e-12
        @test maximum(abs,WaterLily.pressure_force(p₃,df₃,ball)) < 1e-11
        @test maximum(abs,WaterLily.pressure_moment(SA[3.,5.],p₂,df₂,circ)) < 1e-11
        @test maximum(abs,WaterLily.pressure_moment(SA[3.,5.,7.],p₃,df₃,ball)) < 1e-10
        # pressure moment
        p₂ = zeros(N,N) |> f; apply!(x->x[2],p₂)
        p₃ = zeros(N,N,N) |> f; apply!(x->x[2],p₃)
        @test WaterLily.pressure_moment(SVector{2,Float64}(N/2,N/2),p₂,df₂,body,0)[1] ≈ 0 atol=√eps() # no moment in hydrostatic pressure
        @test all(isapprox.(WaterLily.pressure_moment(SVector{3,Float64}(N/2,N/2,N/2),p₃,df₃,body,0),0,atol=√eps())) # with a 3D field, 3D moments
        # fused force and moment, and half a mirrored body on a free-slip plane z=z₀
        function mirrored(z₀,nz)
            sim = Simulation((16,16,nz),(1,0,0),8;body=AutoBody((x,t)->√sum(abs2,x.-SA[8,8,z₀])-4),mem=f)
            v(i,x) = (ξ = x.-SA[0,0,z₀]; i==3 ? sin(ξ[1]/3)*sin(ξ[3]/2) : cos(ξ[i]/3+ξ[2]/5)*cos(ξ[3]/2)) # u_z odd
            apply!(v,sim.flow.u); apply!((i,x)->0.9v(i,x),sim.flow.u⁰); apply!(x->cos(x[1]/4)*cos((x[3]-z₀)/3),sim.flow.p)
            x₀ = SA[4f0,8,z₀]; F,M = WaterLily.total_force_and_moment(x₀,sim)
            @test F ≈ WaterLily.total_force(sim)
            @test M ≈ WaterLily.total_moment(x₀,sim)
            F,M
        end
        (F,M),(Fh,Mh) = mirrored(8,16),mirrored(0,8)
        @test 2Fh[1:2] ≈ F[1:2] && 2Mh[3] ≈ M[3] # the in-plane components
        # temporal averages
        T = Float32
        sim = make_bl_flow(; T, mem=f)
        meanflow = MeanFlow(sim.flow; uu_stats=true)
        for t in range(0,10;step=0.1)
            sim_step!(sim, t)
            WaterLily.update!(meanflow, sim.flow) # CUDA 6.5 also exports an update!
        end
        @test all(isapprox.(Array(sim.flow.u), Array(meanflow.U); atol=√eps(T))) # can't broadcast isapprox for GPUArrays...
        @test all(isapprox.(Array(sim.flow.p), Array(meanflow.P); atol=√eps(T)))
        for i in 1:ndims(sim.flow.p), j in 1:ndims(sim.flow.p)
            @test all(isapprox.(Array(sim.flow.u)[:,:,i] .* Array(sim.flow.u)[:,:,j], Array(meanflow.UU)[:,:,i,j]; atol=√eps(T)))
        end
        τ = uu(meanflow)
        for i in 1:ndims(sim.flow.p), j in 1:ndims(sim.flow.p)
            @test all(isapprox.(
                Array(meanflow.UU)[:,:,i,j] .- Array(meanflow.U)[:,:,i].*Array(meanflow.U)[:,:,j],
                Array(τ)[:,:,i,j]; atol=√eps(T))
            )
        end
        @test WaterLily.time(sim.flow) == WaterLily.time(meanflow)
        WaterLily.reset!(meanflow)
        @test all(meanflow.U .== zero(T))
        @test all(meanflow.P .== zero(T))
        @test all(meanflow.UU .== zero(T))
        @test meanflow.t == T[0]

        meanflow2 = MeanFlow(size(sim.flow.p).-2; uu_stats=true)
        @test all(meanflow2.P .== zero(T))
        @test size(meanflow2.P) == size(meanflow.P)
    end
end

@testset "total_force on Stokes' first problem" begin
    ν = 0.25
    err = map((4, 8)) do λ # √(νt) in cells
        body = AutoBody((x,t)->abs(x[2]-64)-8, (x,t)->x-SA[t,0])
        sim = Simulation((8,128), (0,0), 1; U=1, ν, body, perdir=(1,))
        sim_step!(sim, λ^2/ν; remeasure=false)
        exact = 2*8*ν/√(π*ν*sim_time(sim)) # both faces, minus the drag
        abs(WaterLily.total_force(sim)[1]/exact - 1)
    end
    @test err[2] < err[1]
    @test err[2] < 0.02
end

@testset "total_moment on the exact Taylor-Couette field" begin
    R₁, R₂, Ω, ν = 8, 16, 1/8, 1.6 # inner cylinder spinning inside a fixed ring, Re=5
    c = SA[R₂+5, R₂+5]
    inner = AutoBody((x,t)->√sum(abs2,x)-R₁, RigidMap(c, 0.0; ω=Ω))
    ring = AutoBody((x,t)->R₂-√sum(abs2,x-c))
    sim = Simulation((2R₂+8,2R₂+8), (0,0), R₁; U=1, ν, body=inner+ring, T=Float64)
    uθ(r) = r<R₁ ? Ω*r : r>R₂ ? 0.0 : Ω*R₁^2*(R₂^2/r-r)/(R₂^2-R₁^2)
    apply!((i,x)->(ξ = x-c; r = √sum(abs2,ξ); (i==1 ? -ξ[2] : ξ[1])*uθ(r)/r), sim.flow.u)
    copyto!(sim.flow.u⁰, sim.flow.u) # steady
    exact = 4π*ν*Ω*R₁^2*R₂^2/(R₂^2-R₁^2) # minus the moment on the inner cylinder
    @test WaterLily.total_moment(c, sim.flow, inner, sim.ϵ)[1] ≈ exact rtol=0.02
end
