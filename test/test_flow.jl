@testset "Flow.jl" begin
    # Test vanLeer
    vanLeer = WaterLily.vanLeer
    @test vanLeer(1,0,1) == 0 && vanLeer(1,2,1) == 2 # larger or smaller than both u,d, reverts to itself
    @test vanLeer(1,2,3) == 2.5 && vanLeer(3,2,1) == 1.5 # if c is between u,d, limiter is quadratic

    # Test central difference scheme
    cds = WaterLily.cds
    @test cds(1,0,1) == 0.5 && cds(1,2,-1) == 0.5 # central difference between downstream and itself

    # Check QUICK scheme on boundary
    ϕuL = WaterLily.ϕuL
    ϕuR = WaterLily.ϕuR
    quick = WaterLily.quick
    ϕ = WaterLily.ϕ

    # inlet with positive flux -> CD
    @test ϕuL(1,CartesianIndex(2),[0.,0.5,2.],1,quick)==ϕ(1,CartesianIndex(2),[0.,0.5,2.0])
    # inlet negative flux -> backward QUICK
    @test ϕuL(1,CartesianIndex(2),[0.,0.5,2.],-1,quick)==-quick(2.0,0.5,0.0)
    # outlet, positive flux -> standard QUICK
    @test ϕuR(1,CartesianIndex(3),[0.,0.5,2.],1,quick)==quick(0.0,0.5,2.0)
    # outlet, negative flux -> backward CD
    @test ϕuR(1,CartesianIndex(3),[0.,0.5,2.],-1,quick)==-ϕ(1,CartesianIndex(3),[0.,0.5,2.0])

    # check that ϕuSelf is the same as ϕu if explicitly provided with the same indices
    ϕu = WaterLily.ϕu
    ϕuP = WaterLily.ϕuP
    λ = WaterLily.quick

    I = CartesianIndex(3); # 1D check, positive flux (both upwind stencils are read, so f has a cell on each side)
    @test ϕu(1,I,[0.,0.5,2.,0.],1,quick)==ϕuP(1,I-2δ(1,I),I,[0.,0.5,2.,0.],1,quick);
    I = CartesianIndex(3); # 1D check, negative flux
    @test ϕu(1,I,[0.,0.,0.5,2.],-1,quick)==ϕuP(1,I-2δ(1,I),I,[0.,0.,0.5,2.],-1,quick);

    # check for periodic flux
    I=CartesianIndex(3);Ip=I-2δ(1,I);
    f = [1.,1.25,1.5,1.75,2.];
    @test ϕuP(1,Ip,I,f,1,quick)==λ(f[Ip],f[I-δ(1,I)],f[I])
    Ip = WaterLily.CIj(1,I,length(f)-2); # make periodic
    @test ϕuP(1,Ip,I,f,1,quick)==λ(f[Ip],f[I-δ(1,I)],f[I])

    # check applying acceleration
    for f ∈ arrays
        p = zeros(4,5) |> f
        apply!(x->x[1]+x[2]+3,p)
        @test inside(p) == CartesianIndices((2:3,2:4))
        @test inside(p,buff=0) == CartesianIndices(p)
        @test L₂(p) == 187
        u = zeros(5,5,2) |> f
        apply!((i,x)->x[i],u)
        @test GPUArrays.@allowscalar [u[i,j,1].-(i-2) for i in 1:3, j in 1:3]==zeros(3,3)
        N = 4; a = zeros(N,N,2) |> f
        WaterLily.accelerate!(a,1,nothing,())
        @test all(a .== 0)
        WaterLily.accelerate!(a,1.,(i,x,t)->i==1 ? t : 2*t,())
        @test all(a[:,:,1] .== 1) && all(a[:,:,2] .== 2)
        WaterLily.accelerate!(a,1.,nothing,(i,x,t) -> i==1 ? -t : -2*t)
        @test all(a[:,:,1] .== 0) && all(a[:,:,2] .== 0)
        WaterLily.accelerate!(a,1.,(i,x,t) -> i==1 ? t : 2*t,(i,x,t) -> i==1 ? -t : -2*t)
        @test all(a[:,:,1] .== 0) && all(a[:,:,2] .== 0)
        # check applying body force (changes in x but not t)
        b = zeros(N,N,2) |> f
        WaterLily.accelerate!(b,0.,(i,x,t)->1,nothing)
        @test all(b .== 1)
        WaterLily.accelerate!(b,1.,(i,x,t)->0,(i,x,t)->t)
        @test all(b .== 2)
        a .= 0; b .= 1 # reset and accelerate using a non-uniform velocity field
        WaterLily.accelerate!(a,0.,nothing,(i,x,t)->t*(x[i]+1.0))
        WaterLily.accelerate!(b,0,(i,x,t)->x[i],nothing)
        @test all(b .== a)
        WaterLily.accelerate!(b,1.,(i,x,t)->x[i]+1.0,nothing)
        WaterLily.accelerate!(a,1.,nothing,(i,x,t)->t*(x[i]+1.0))
        @test all(b .== a)
    end
    # Impulsive flow in a box
    U = (2/3, -1/3)
    N = (2^4, 2^4)
    for mem ∈ arrays
        a = Flow(N, U; mem, T=Float32)
        @test mom_step!(a, MultiLevelPoisson(a.p,a.μ₀,a.σ), 0, 0.25) == WaterLily.CFL(a)
        @test L₂(a.u[:,:,1].-U[1]) < 2e-5
        @test L₂(a.u[:,:,2].-U[2]) < 1e-5
    end
end

@testset "conv_diff! against the reference loops" begin # the upwind values are chosen with ifelse and each direction has one boundary loop
    for f ∈ arrays, dims ∈ ((12,10),(12,10,8)), λ ∈ (quick,WaterLily.vanLeer,cds), m ∈ 0:2^length(dims)-1
        D = length(dims); perdir = Tuple(j for j ∈ 1:D if isodd(m>>(j-1)))
        u = rand(dims...,D) .- 0.5; r = fill(7.,dims...,D); RefLoops.conv_diff!(r,u,zeros(dims),λ;ν=0.01,perdir)
        r̃ = f(fill(7.,dims...,D)); WaterLily.conv_diff!(r̃,f(u),f(zeros(dims)),λ;ν=0.01,perdir) # every cell is written
        @test Array(r̃) ≈ r
    end
end

@testset "CFL ignores the ghosts of σ" begin # they hold scratch values, such as the fluxes of conv_diff!
    for f ∈ arrays
        sim = Simulation((16,16),(1,0),8;U=1,ν=0.01,mem=f,T=Float32); sim_step!(sim)
        Δt = WaterLily.CFL(sim.flow)
        sim.flow.σ .= 1f6 # as large scratch values in the ghosts
        @test WaterLily.CFL(sim.flow) == Δt
    end
end

@testset "Boundary values of f" begin # conv_diff! does not fill them, and μddn reads them
    U(i,x,t) = i==1 ? 1+t*(1+x[2]) : t*x[1] # a uBC that varies in time and along the walls
    g(i,x,t) = i==2 ? -0.05f0 : 0f0
    for f ∈ arrays
        flow = Flow((8,6),U;mem=f,T=Float32); copyto!(flow.u⁰,flow.u)
        WaterLily.mom_predict!(flow,0f0,0.5f0;udf=(a,t)->a.f.=1) # leaves u⁰+Δt*f in f
        u = copy(flow.f); BC!(u,U,false,(),0.5f0)
        @test Array(u)[2:end,2:end-1,1] ≈ Array(flow.f)[2:end,2:end-1,1]
        @test Array(u)[2:end-1,2:end,2] ≈ Array(flow.f)[2:end-1,2:end,2]
        # at rest under gravity, with a body across the floor
        sim = Simulation((32,32),(0,0),8;U=1,ν=0.1,g,T=Float32,mem=f,body=AutoBody((x,t)->√sum(abs2,x .- SA_F32[16,2])-6))
        foreach(_->sim_step!(sim;poisson_kwargs=(tol=1f-6,itmx=100)),1:5)
        @test maximum(abs,sim.flow.u) < 1f-5
    end
end

@testset "scale_u! scales the interior velocity" begin # not used by mom_step!, kept for codes that write their own
    for f ∈ arrays
        flow = Flow((8,6),(1,0);mem=f,T=Float32); flow.u .= 2
        WaterLily.scale_u!(flow,0.5); u = Array(flow.u); R = WaterLily.inside_u(size(flow.p))
        @test all(==(1),u[R])
        u[R] .= 2; @test all(==(2),u) # the ghosts are not scaled
    end
end

@testset "Convection scheme selection" begin
    # λ is chosen once at Simulation/Flow construction (stored as flow.λ)
    nonuniform(i,x) = i==1 ? sinpi(x[1]/8) : 0*x[1]   # gradients so quick ≠ cds
    sim(λ,mem) = Simulation((16,16),(1.,0.),16; U=1, T=Float64, mem, perdir=(1,2), u0=nonuniform, λ)
    for mem ∈ arrays
        sim_q, sim_c = sim(quick,mem), sim(cds,mem)
        @test sim_q.flow.λ === quick && sim_c.flow.λ === cds
        # the stored scheme is actually used: quick (limited upwind) and cds diverge on a non-uniform field
        sim_step!(sim_q); sim_step!(sim_c)
        @test maximum(abs, Array(sim_q.flow.u) .- Array(sim_c.flow.u)) > 1e-6
    end
end

@testset "Flow.jl periodic TGV" begin
    for f ∈ arrays
        sim,TGV = TGVsim(f,T=Float32); ue=copy(sim.flow.u) |> Array
        sim_step!(sim,π/100)
        t,κ,ν = WaterLily.time(sim),2π/sim.L,sim.flow.ν # capture scalars, not `sim`: CPU kernels are compiled from KernelAbstractions 0.10 and need isbits closures
        apply!((i,x)->TGV(i,x,t,κ,ν),ue)
        u = sim.flow.u |> Array
        @test WaterLily.L₂(u[:,:,1].-ue[:,:,1]) < 1e-4 &&
              WaterLily.L₂(u[:,:,2].-ue[:,:,2]) < 1e-4
    end
end

@testset "Flow.jl with increasing body force" begin   # acceleratingFlow/gravity! live in helper.jl
    for f ∈ arrays
        N = 8
        sim,jerk = acceleratingFlow(N;use_g=true,mem=f)
        sim_step!(sim,1.0); u = sim.flow.u |> Array
        # Exact uₓ = uₓ₀ + ∫ a dt = uₓ₀ + ∫ jerk*t dt = uₓ₀ + 0.5*jerk*t^2
        uFinal = sim.flow.uBC[1] + 0.5*jerk*WaterLily.time(sim)^2
        @test (
            WaterLily.L₂(u[:,:,1].-uFinal) < 1e-4 &&
            WaterLily.L₂(u[:,:,2].-0) < 1e-4
        )

        # Test with user defined function instead of acceleration
        sim_udf,_ = acceleratingFlow(N;mem=f)
        sim_step!(sim_udf,1.0; udf=gravity!, jerk=jerk); u_udf = sim_udf.flow.u |> Array
        uFinal = sim_udf.flow.uBC[1] + 0.5*jerk*WaterLily.time(sim_udf)^2
        @test (
            WaterLily.L₂(u_udf[:,:,1].-uFinal) < 1e-4 &&
            WaterLily.L₂(u_udf[:,:,2].-0) < 1e-4
        )
    end
end

@testset "Boundary Layer Flow" begin
    for f ∈ arrays
        sim = make_bl_flow(32;mem=f)
        sim_step!(sim,10)
        @test GPUArrays.@allowscalar all(sim.flow.u[1,:,1] .≈ sim.flow.u[end,:,1])
    end
end

@testset "Rotating reference frame" begin
    function rotating_reference(N,x₀::SVector{2,T},ω::T,mem=Array) where T
        function velocity(i,x,t)
            s,c = sincos(ω*t); y = ω*(x-x₀)
            i==1 ? s*y[1]+c*y[2] : -c*y[1]+s*y[2]
        end
        coriolis(i,x,t) = i==1 ? 2ω*velocity(2,x,t) : -2ω*velocity(1,x,t)
        centrifugal(i,x,t) = ω^2*(x-x₀)[i]
        g(i,x,t) = coriolis(i,x,t)+centrifugal(i,x,t)
        udf(a::AbstractFlow,t) = WaterLily.@loop a.f[Ii] += g(last(Tuple(Ii)),loc(Ii,eltype(a.f)),t) over Ii in CartesianIndices(a.f)
        simg = Simulation((N,N),velocity,N; g, U=1, T, mem) # use g
        simg,Simulation((N,N),velocity,N; U=1, T, mem),udf
    end
    L = 4
    simg,sim,udf = rotating_reference(2L,SA_F64[L,L],1/L,Array)
    sim_step!(simg);sim_step!(sim;udf)
    @test L₂(simg.flow.p)==L₂(sim.flow.p)<3e-3 # should be zero
end

@testset "Circle in accelerating flow" begin
    for f ∈ arrays
        make_accel_circle(radius=32,H=16) = Simulation(radius.*(2H,2H),
            (i,x,t)-> i==1 ? t : zero(t), radius; U=1, mem=f,
            body=AutoBody((x,t)->√sum(abs2,x .-H*radius)-radius))
        sim = make_accel_circle(); sim_step!(sim)
        @test isapprox(WaterLily.pressure_force(sim)/(π*sim.L^2),[-1,0],atol=0.04)
        @test isapprox(WaterLily.total_force(sim)/(π*sim.L^2),[-1,0],atol=0.04) # g and ∂u/∂t terms
        @test GPUArrays.@allowscalar maximum(sim.flow.u)/sim.flow.u[2,2,1] > 1.91 # ≈ 2U
        foreach(i->sim_step!(sim),1:3)
        @test all(sim.pois.n .≤ 2)
        @test !any(isnan.(sim.pois.n))
    end
end

@testset "median" begin
    for (a,b,c) in ((1,2,3),(3,2,1),(2,3,1),(1,3,2),(2,1,3),(3,1,2),(1,1,2),(2,2,2),(-1.5f0,0.25f0,-0.5f0))
        @test WaterLily.median(a,b,c) == sort([a,b,c])[2]
    end
end

@testset "Deforming body dilatation" begin
    R,ε,Tc = 8f0,0.25f0,64f0; s(t) = 1-ε*(1-cospi(2t/Tc)); ṡ(t) = -2ε*Float32(π)/Tc*sinpi(2t/Tc)
    circle(c,s) = AutoBody((x,t)->√(x'*x)-R,(x,t)->(x .- c)/s(t))
    for f ∈ arrays
        # single body on the y=0 slip wall: the net dilatation is absorbed by the solved rows only, and
        # the wall face zeroed by BC! must not count as solid in δv, or it leaves a source along the wall
        sim = Simulation((64,32),(0,0),2R;ν=2R/250,T=Float32,mem=f,body=circle(SA_F32[32,0],s))
        foreach(_->sim_step!(sim),1:8); p = sim.pois.levels[1]; WaterLily.residual!(p)
        @test maximum(abs,p.r .* (p.iD .== 0)) == 0
        @test abs(sum(p.r)) < 1f-6sum(abs,p.r)
        u,μ₀ = Array(sim.flow.u),Array(sim.flow.μ₀)
        fluid(i) = μ₀[i,2,1]==μ₀[i+1,2,1]==μ₀[i,3,2]==1
        @test maximum(i->fluid(i) ? abs(WaterLily.div(CartesianIndex(i,2),u)) : 0f0, 2:65) < 2f-3 # solver tol
        # anti-phase pair: no net dilatation, so the flux between them is exactly dA₁/dt
        sim = Simulation((128,64),(0,0),2R;ν=2R/250,T=Float32,mem=f,
                         body=circle(SA_F32[32,32],s)+circle(SA_F32[96,32],t->√(2-s(t)^2)))
        foreach(_->sim_step!(sim),1:8); t = WaterLily.time(sim)
        @test sum(@view sim.flow.u[66,2:65,1]) ≈ 2Float32(π)*R^2*s(t)*ṡ(t) rtol=0.01
        # single body (and its image) cut by the periodic boundary: the same flow as 32 cells away from it
        u₀,u₃₂ = map((4,36)) do y
            sim = Simulation((64,64),(0,0),2R;ν=2R/250,T=Float32,mem=f,perdir=(2,),body=circle(SA_F32[32,y],s)+circle(SA_F32[32,y+64],s))
            foreach(_->sim_step!(sim;poisson_kwargs=(tol=1f-6,itmx=100)),1:8); Array(sim.flow.u)[2:65,2:65,:]
        end
        @test maximum(abs,circshift(u₀,(0,32,0))-u₃₂) < 1f-5
    end
    # δv: a cell with a face zeroed by the body, on the first row of direction 1
    L = ones(Float32,6,6,2); L[2,3,1] = 0; L[3,3,1] = 0.5f0; I = CartesianIndex(2,3)
    @test WaterLily.δv(L,I) ≈ 0.25f0        # wall: BC! zeroes the face, which takes the opposite value
    @test WaterLily.δv(L,I,(2,)) ≈ 0.25f0
    @test WaterLily.δv(L,I,(1,)) ≈ 0.375f0  # periodic: the face is solid
end

@testset "Update uBC with setproperties" begin
    swap!(sim,uBC) = (sim.flow = WaterLily.setproperties(sim.flow; uBC); nothing)
    for f ∈ arrays
        sim = Simulation((64,64),(1,0),16;mem=f,T=Float32)
        swap!(sim,(1f0,0f0)) # compile
        @test @allocated(swap!(sim,(2f0,0f0))) < sizeof(sim.flow.p) # fields are not copied
        sim_step!(sim)
        @test all(Array(sim.flow.u)[2,2:end-1,1] .== 2) # BC! uses the new uBC
        swap!(sim,(3,0)) # Int tuple must be converted to the flow's eltype
        @test sim.flow.uBC === (3f0,0f0)
        # a uBC function changes the type of the flow: swap it into a new Simulation instead
        flow = WaterLily.setproperties(sim.flow; uBC=(i,x,t)->i==1 ? 4f0 : 0f0)
        @test_throws MethodError (sim.flow = flow)
        sim2 = WaterLily.setproperties(sim; flow)
        @test sim2.flow.u === sim.flow.u && sim2.pois === sim.pois # fields are not copied
        sim_step!(sim2)
        @test all(Array(sim2.flow.u)[2,2:end-1,1] .== 4) # BC! uses the new uBC
    end
end
