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
    # packed symmetric tensor index: symmetric, row-major over j ≥ i, a bijection onto 1:D(D+1)/2
    for D in 2:3
        ij = [(i,j) for i in 1:D for j in i:D]
        @test [WaterLily.sym(i,j,D) for (i,j) in ij] == 1:D*(D+1)÷2
        @test all(WaterLily.sym(i,j,D) == WaterLily.sym(j,i,D) for i in 1:D, j in 1:D)
    end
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
        # curl on the cell edges (corners in 2D) given by `stagger`
        s2 = WaterLily.stagger((:edge,3),2); @inside p2[I] = WaterLily.curl(3,I,u2); apply!(x->2sum(x .+ s2), r2)
        @test Array(p2)[2:7,2:7] ≈ Array(r2)[2:7,2:7]
        @test all(1:3) do i
            s3 = WaterLily.stagger((:edge,i),3); @inside p3[I] = WaterLily.curl(i,I,u3); apply!(x->2(x .+ s3)[i%3+1], r3)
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
        @test sum(abs,force/(π*(N/4)^2) - [0,1]) < 2e-3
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
        # viscous force
        u₂ .= 0; u₃ .= 0
        @test all(WaterLily.viscous_force(u₂,1.0,df₂,body) .≈ 0)
        @test all(WaterLily.viscous_force(u₃,1.0,df₃,body) .≈ 0)
        # viscous moment
        u₂ .= 0; u₃ .= 0
        @test all(WaterLily.viscous_moment(SVector{2,Float64}(N/2,N/2),u₂,1.0,df₂,body) .≈ 0)
        @test all(WaterLily.viscous_moment(SVector{3,Float64}(N/2,N/2,N/2),u₃,1.0,df₃,body) .≈ 0)
        # pressure moment
        p₂ = zeros(N,N) |> f; apply!(x->x[2],p₂)
        p₃ = zeros(N,N,N) |> f; apply!(x->x[2],p₃)
        @test WaterLily.pressure_moment(SVector{2,Float64}(N/2,N/2),p₂,df₂,body,0)[1] ≈ 0 # no moment in hydrostatic pressure
        @test all(WaterLily.pressure_moment(SVector{3,Float64}(N/2,N/2,N/2),p₃,df₃,body,0) .≈ SA[0 0 0]) # with a 3D field, 3D moments
        # fused force and moment
        sim = Simulation((16,16,16),(1,0,0),8;body=AutoBody((x,t)->√sum(abs2,x.-8)-4),mem=f)
        copyto!(sim.flow.p,rand(Float32,size(sim.flow.p))); copyto!(sim.flow.u,rand(Float32,size(sim.flow.u)))
        x₀ = SA[4f0,8,8]; F,M = WaterLily.total_force_and_moment(x₀,sim)
        @test F ≈ WaterLily.pressure_force(sim)+WaterLily.viscous_force(sim) ≈ WaterLily.total_force(sim)
        @test M ≈ WaterLily.pressure_moment(x₀,sim)+WaterLily.viscous_moment(x₀,sim) ≈ WaterLily.total_moment(x₀,sim)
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
        @test size(meanflow.UU) == (size(sim.flow.p)..., 3) # packed symmetric tensor
        for i in 1:ndims(sim.flow.p), j in 1:ndims(sim.flow.p)
            k = WaterLily.sym(i,j,2)
            @test all(isapprox.(Array(sim.flow.u)[:,:,i] .* Array(sim.flow.u)[:,:,j], Array(meanflow.UU)[:,:,k]; atol=√eps(T)))
        end
        τ = uu(meanflow)
        for i in 1:ndims(sim.flow.p), j in 1:ndims(sim.flow.p)
            k = WaterLily.sym(i,j,2)
            @test all(isapprox.(
                Array(meanflow.UU)[:,:,k] .- Array(meanflow.U)[:,:,i].*Array(meanflow.U)[:,:,j],
                Array(τ)[:,:,k]; atol=√eps(T))
            )
        end
        @test_throws DimensionMismatch uu!(similar(meanflow.UU, (size(sim.flow.p)..., 2, 2)), meanflow)
        @test WaterLily.time(sim.flow) == WaterLily.time(meanflow)
        WaterLily.reset!(meanflow)
        @test all(meanflow.U .== zero(T))
        @test all(meanflow.P .== zero(T))
        @test all(meanflow.UU .== zero(T))
        @test meanflow.t == T[0]

        meanflow2 = MeanFlow(size(sim.flow.p).-2; uu_stats=true)
        @test all(meanflow2.P .== zero(T))
        @test size(meanflow2.P) == size(meanflow.P)
        @test size(meanflow2.UU) == size(meanflow.UU)

        # 3D packed statistics against the full u⊗u tensor, including i > j
        flow = Flow((8,6,4),(0,0,0); T, mem=f)
        copyto!(flow.u, rand(T, size(flow.u)))
        meanflow3 = MeanFlow(flow; uu_stats=true, t_init=0)
        WaterLily.update!(meanflow3, flow)
        @test size(meanflow3.UU) == (size(flow.p)..., 6)
        copyto!(meanflow3.U, rand(T, size(flow.u))) # so that uu is not zero
        u, U = Array(flow.u), Array(meanflow3.U)
        UU, τ = Array(meanflow3.UU), Array(uu(meanflow3))
        for i in 1:3, j in 1:3
            k = WaterLily.sym(i,j,3)
            @test UU[:,:,:,k] ≈ u[:,:,:,i] .* u[:,:,:,j]
            @test τ[:,:,:,k] ≈ UU[:,:,:,k] .- U[:,:,:,i] .* U[:,:,:,j]
        end
    end
end
