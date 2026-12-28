@testset "core.jl" begin
    I = CartesianIndex(1,2,3,4)
    @test I+δ(3,I) == CartesianIndex(1,2,4,4)
    @test WaterLily.CI(I,5)==CartesianIndex(1,2,3,4,5)
    @test WaterLily.CIj(3,I,5)==CartesianIndex(1,2,5,4)
    @test WaterLily.CIj(2,CartesianIndex(16,16,16,3),14)==CartesianIndex(16,14,16,3)

    @test loc(3,CartesianIndex(3,4,5)) == SVector(3,4,4.5) .- 1.5
    I = CartesianIndex(rand(2:10,3)...)
    @test loc(0,I) == SVector(I.I...) .- 1.5

    ex,sym = :(a[I,i] = Math.add(p.b[I],func(I,q))),[]
    WaterLily.grab!(sym,ex)
    @test ex == :(a[I, i] = Math.add(b[I], func(I, q)))
    @test sym == [:a, :I, :i, :(p.b), :q]
    sym = [:a, :b, :c]
    @test WaterLily.joinsymtype(sym,[:A,:B,:C]) == Expr[:(a::A), :(b::B), :(c::C)]

    marked(dims,R,f) = (a = zeros(Float32,dims) |> f; S = R isa Vector ? f(R) : R; WaterLily.@loop a[X] += 1 over X ∈ S; Array(a)) # @loop on arrays f
    marks(dims,R) = (a = zeros(Float32,dims); foreach(X->a[X]+=1,R); a) # reference on the CPU
    for f ∈ arrays, R ∈ ([CartesianIndex(2,3),CartesianIndex(5,1)],CartesianIndices((1:2:7,2:3))) # a vector and a stepped range
        @test marked((7,9),R,f)==marks((7,9),R)
    end
    for f ∈ arrays # @loop workgroup: 64 work-items, chosen by KernelAbstractions on its PoCL CPU backend (≥ 0.10)
        b = get_backend(zeros(Float32,2) |> f)
        @test WaterLily.workgroup(b) == (f==Array && pkgversion(WaterLily.KernelAbstractions) ≥ v"0.10" ? () : (64,))
        z, o = WaterLily.zeros_on(b,Float32,(300,300,3)), WaterLily.ones_on(b,Float32,(5,4)) # z above KA's 1 MiB kernel-fill threshold
        @test typeof(z) == typeof(zeros(Float32,300,300,3) |> f) && Array(z) == zeros(Float32,300,300,3) && Array(o) == ones(Float32,5,4)
    end
    for dims ∈ ((7,9),(5,6,8)), j ∈ 1:length(dims)
        D = length(dims); sl(i,low=1) = WaterLily.slice(dims,i,j,low)
        R = CartesianIndices(ntuple(k -> k==j ? (3:3) : (k+1:dims[k]-1), D)) # a different range in each dimension, as `slice_u` in BiotSavartBCs
        for S ∈ (R,(sl(i,low) for i ∈ (1,2,dims[j]) for low ∈ (1,2))...) # a face holds the cells of its slice, in order
            F = @inferred WaterLily.face(S,j)
            @test size(F)==size(S)[1:D .!= j] && eltype(F)==CartesianIndex{D} && vec(collect(F))==vec(S) && all(f->marked(dims,F,f)==marks(dims,S),arrays)
        end
        @test_throws ArgumentError WaterLily.face(CartesianIndices(dims),j) # not one cell thick in j
    end

    for f ∈ arrays
        Ng, D, U = (6, 6), 2, (1.0, 0.5)
        u = rand(Ng..., D) |> f # vector
        σ = rand(Ng...) |> f # scalar
        BC!(u, U)
        @test GPUArrays.@allowscalar all(u[1, :, 1] .== U[1]) && all(u[2, :, 1] .== U[1]) && all(u[end, :, 1] .== U[1]) &&
            all(u[3:end-1, 1, 1] .== u[3:end-1, 2, 1]) && all(u[3:end-1, end, 1] .== u[3:end-1, end-1, 1])
        @test GPUArrays.@allowscalar all(u[:, 1, 2] .== U[2]) && all(u[:, 2, 2] .== U[2]) && all(u[:, end, 2] .== U[2]) &&
            all(u[1, 3:end-1, 2] .== u[2, 3:end-1, 2]) && all(u[end, 3:end-1, 2] .== u[end-1, 3:end-1, 2])

        GPUArrays.@allowscalar u[end,:,1] .= 3
        BC!(u,U,true) # save exit values
        @test GPUArrays.@allowscalar all(u[end, :, 1] .== 3)

        WaterLily.exitBC!(u,u,0) # conservative exit check
        @test GPUArrays.@allowscalar all(u[end,2:end-1, 1] .== U[1])

        # test BC with function
        Ubc(i,x,t) = i==1 ? 1.0 : 0.5
        v = rand(Ng..., D) |> f # vector
        BC!(v,Ubc,false); BC!(u,U,false) # make sure we apply the same
        @test GPUArrays.@allowscalar all(v[1, :, 1] .== u[1, :, 1]) && all(v[2, :, 1] .== u[2, :, 1]) && all(v[end, :, 1] .== u[end, :, 1])
        @test GPUArrays.@allowscalar all(v[:, 1, 2] .== u[:, 1, 2]) && all(v[:, 2, 2] .== u[:, 2, 2]) && all(v[:, end, 2] .== u[:, end, 2])
        # test exit bc
        GPUArrays.@allowscalar v[end,:,1] .= 3
        BC!(v,Ubc,true) # save exit values
        @test GPUArrays.@allowscalar all(v[end, :, 1] .== 3)

        BC!(u,U,true,(2,)) # periodic in y and save exit values
        @test GPUArrays.@allowscalar all(u[:, 1:2, 1] .== u[:, end-1:end, 1]) && all(u[:, 1:2, 1] .== u[:,end-1:end,1])
        WaterLily.perBC!(σ,(1,2)) # periodic in two directions
        @test GPUArrays.@allowscalar all(σ[1, 2:end-1] .== σ[end-1, 2:end-1]) && all(σ[2:end-1, 1] .== σ[2:end-1, end-1])

        u = rand(Ng..., D) |> f # vector
        BC!(u,U,true,(1,)) #saveexit has no effect here as x-periodic
        @test GPUArrays.@allowscalar all(u[1:2, :, 1] .== u[end-1:end, :, 1]) && all(u[1:2, :, 2] .== u[end-1:end, :, 2]) &&
                            all(u[:, 1, 2] .== U[2]) && all(u[:, 2, 2] .== U[2]) && all(u[:, end, 2] .== U[2])
        # test non-uniform BCs
        Ubc_1(i,x,t) = i==1 ? x[2] : x[1]
        v .= 0; BC!(v,Ubc_1)
        # the tangential BC change the value of the ghost cells on the other axis, so we cannot check it
        @test GPUArrays.@allowscalar all(v[1,2:end-1,1] .≈ v[end,2:end-1,1])
        @test GPUArrays.@allowscalar all(v[2:end-1,1,2] .≈ v[2:end-1,end,2])
        # more complex
        Ng, D = (8, 8, 8), 3
        u = zeros(Ng..., D) |> f # vector
        Ubc_2(i,x,t) = i==1 ? cos(2π*x[1]/8) : i==2 ? sin(2π*x[2]/8) : tan(π*x[3]/16)
        BC!(u,Ubc_2)
        @test GPUArrays.@allowscalar all(u[1,:,:,1] .≈ cos(-1π/4))  && all(u[2,:,:,1] .≈ cos(0)) && all(u[end,:,:,1] .≈ cos(6π/4))
        @test GPUArrays.@allowscalar all(u[:,1,:,2] .≈ sin(-1π/4))  && all(u[:,2,:,2] .≈ sin(0)) && all(u[:,end,:,2] .≈ sin(6π/4))
        @test GPUArrays.@allowscalar all(u[:,:,1,3] .≈ tan(-1π/16)) && all(u[:,:,2,3] .≈ tan(0)) && all(u[:,:,end,3].-tan(6π/16).<1e-6)
        # the BC function gets positions in the element type of the array
        w = zeros(Float64, 6, 6, 2) |> f
        BC!(w,(i,x,t)->eltype(x)==Float64 ? 1. : 0.)
        @test all(w[1,:,1] .== 1)
    end

    # every ghost cell, edges included, against one component and direction at a time
    function BC_ref!(a,U,saveexit,perdir,t)
        N,n = WaterLily.size_u(a)
        for i ∈ 1:n, j ∈ 1:n, I ∈ WaterLily.slice(N,1,j)
            lo,i2,im,hi = (WaterLily.CIj(j,I,k) for k ∈ (1,2,N[j]-1,N[j])); u(I) = U(i,loc(i,I,eltype(a)),t)
            if j ∈ perdir
                a[lo,i] = a[im,i]; a[hi,i] = a[i2,i]
            elseif i==j
                a[lo,i] = u(lo); a[i2,i] = u(i2); saveexit && i==1 || (a[hi,i] = u(hi))
            else
                a[lo,i] = u(lo)+a[i2,i]-u(i2); a[hi,i] = u(hi)+a[im,i]-u(im)
            end
        end
    end
    for f ∈ arrays, Ng ∈ ((6,7),(5,6,8)), saveexit ∈ (false,true), perdir ∈ ((),(1,),(2,),(1,2))
        U(i,x,t) = i+sum(ntuple(k -> k ∈ perdir ? zero(t) : k*x[k],length(x)))+t # constant in the periodic directions, as the edges need
        a = float(rand(-9:9,Ng...,length(Ng))); b = f(a) # exact sums
        BC!(b,U,saveexit,perdir,0.5); BC_ref!(a,U,saveexit,perdir,0.5)
        @test Array(b) == a
        # the normal and the tangent part make the full BC!
        a = float(rand(-9:9,Ng...,length(Ng))); b = f(a); c = f(a)
        BC!(b,U,saveexit,perdir,0.5); BC!(c,U,saveexit,perdir,0.5;tangent=false)
        face_i(i) = (ntuple(k -> k==i ? (2:Ng[k]) : (2:Ng[k]-1),length(Ng))...,i) # the faces that the divergence reads
        @test all(i -> Array(c)[face_i(i)...]==Array(b)[face_i(i)...],1:length(Ng))
        BC!(c,U,saveexit,perdir,0.5;normal=false)
        @test Array(c) == Array(b)
        a = rand(Ng...); b = f(a)
        WaterLily.perBC!(b,perdir)
        for j ∈ perdir, I ∈ WaterLily.slice(Ng,1,j)
            a[I] = a[WaterLily.CIj(j,I,Ng[j]-1)]; a[WaterLily.CIj(j,I,Ng[j])] = a[WaterLily.CIj(j,I,2)]
        end
        @test Array(b) == a
    end
end
