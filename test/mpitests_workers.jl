# `mpiexec -n N julia mpitests_workers.jl ROLE` (from mpitests.jl), ROLE = "unit" | "parity_serial" | "parity_parallel"

using Test
using WaterLily
using WaterLily: @loop, loc, inside, δ, cds
using StaticArrays

const ROLE   = ARGS[1]
const OUTDIR = ARGS[2]      # writable temp dir shared with parent
const T      = Float32
const HALO   = Symbol(get(ENV, "WATERLILY_HALO", "native"))  # the halo backend of the MPI roles
if HALO == :igg
    using ImplicitGlobalGrid
end


# 2D moving cylinder in a doubly periodic domain (remeasure, decomposed periodic dims)
function run_cylinder!(parallel::Bool; nsteps=20)
    n, m   = 64, 32
    U      = T(1)
    radius = T(4)
    Re     = T(80)
    ν      = U * radius / Re
    center(t) = SA{T}[n/2 + 1 + T(2)*sin(T(0.3)*t), m/2 + 1]
    body = AutoBody((x, t) -> √sum(abs2, x .- center(t)) - radius)
    sim = parallel ?
        (@distributed Simulation((n, m), (U, zero(T)), radius;
            ν, body, T, perdir=(1, 2))) :
        Simulation((n, m), (U, zero(T)), radius;
            ν, body, T, perdir=(1, 2))
    sim_step!(sim; remeasure=true)  # warm-up
    for _ in 1:nsteps
        sim_step!(sim; remeasure=true)
    end
    pmax = WaterLily.global_max(maximum(abs, sim.flow.p))
    umax = WaterLily.global_max(maximum(abs, sim.flow.u))
    F    = WaterLily.total_force(sim)
    return (pmax=Float64(pmax), umax=Float64(umax),
            Fx=Float64(F[1]), Fy=Float64(F[2]),
            t=Float64(sim_time(sim)))
end

# 2D channel of aspect 4, split along its length: a too shallow multigrid leaves the pressure off serial
function run_channel!(parallel::Bool; nsteps=20)
    n, m   = 256, 64
    U      = T(1)
    radius = T(8)
    Re     = T(100)
    ν      = U * radius / Re
    center = SA{T}[n/4, m/2]
    body = AutoBody((x, t) -> √sum(abs2, x .- center) - radius)
    sim = parallel ?
        (@distributed Simulation((n, m), (U, zero(T)), radius; ν, body, T)) :
        Simulation((n, m), (U, zero(T)), radius; ν, body, T)
    sim_step!(sim; remeasure=false)
    for _ in 1:nsteps
        sim_step!(sim; remeasure=false)
    end
    pmax = WaterLily.global_max(maximum(abs, sim.flow.p))
    umax = WaterLily.global_max(maximum(abs, sim.flow.u))
    F    = WaterLily.total_force(sim)
    return (pmax=Float64(pmax), umax=Float64(umax),
            Fx=Float64(F[1]), Fy=Float64(F[2]),
            t=Float64(sim_time(sim)))
end

# 3D sphere with `exitBC`
function run_sphere!(parallel::Bool; nsteps=15)
    D = 8
    Lgrid = (6, 4, 4)
    n, m, l = Lgrid .* D                       # 48 × 32 × 32
    U      = T(1)
    radius = T(D ÷ 2)
    Re     = T(80)
    ν      = U * D / Re
    center = SA{T}[2, 2, 2] .* D
    body = AutoBody((x, t) -> √sum(abs2, x .- center) - radius)
    sim = parallel ?
        (@distributed Simulation((n, m, l), (U, zero(T), zero(T)), T(D);
            ν, body, T, exitBC=true)) :
        Simulation((n, m, l), (U, zero(T), zero(T)), T(D);
            ν, body, T, exitBC=true)
    sim_step!(sim; remeasure=false)
    for _ in 1:nsteps
        sim_step!(sim; remeasure=false)
    end
    pmax = WaterLily.global_max(maximum(abs, sim.flow.p))
    umax = WaterLily.global_max(maximum(abs, sim.flow.u))
    F    = WaterLily.total_force(sim)
    return (pmax=Float64(pmax), umax=Float64(umax),
            Fx=Float64(F[1]), Fy=Float64(F[2]), Fz=Float64(F[3]),
            t=Float64(sim_time(sim)))
end

# 3D Taylor-Green vortex at Re=1600 in a periodic box, explicit LES (`cds` with `sgs!`), as in WaterLily#418
function run_tgv!(parallel::Bool; nsteps=30)
    L = 32; U = T(1); κ = T(2π/L); ν = T(1/(κ*1600))
    u0(i, x) = i==1 ? -U*sin(κ*x[1])*cos(κ*x[2])*cos(κ*x[3]) : i==2 ? U*cos(κ*x[1])*sin(κ*x[2])*cos(κ*x[3]) : zero(T)
    sim = parallel ?
        (@distributed Simulation((L, L, L), (0, 0, 0), 1/κ; U, u0, ν, T, λ=cds, perdir=(1, 2, 3))) :
        Simulation((L, L, L), (0, 0, 0), 1/κ; U, u0, ν, T, λ=cds, perdir=(1, 2, 3))
    for _ in 1:nsteps
        sim_step!(sim; remeasure=false, udf=sgs!, νₜ=vreman)
    end
    u, σ = sim.flow.u, sim.flow.σ
    mean!(f) = (@loop σ[I] = f(I, u) over I ∈ inside(σ); Float64(WaterLily.global_allreduce(sum(@view σ[inside(σ)])))/L^3)
    E = mean!(WaterLily.ke); Z = mean!((I, u) -> sum(abs2, WaterLily.ω(I, u))/2)
    νₜ(I, u) = vreman(I, u; Δ=one(T))
    @loop σ[I] = νₜ(I, u) over I ∈ inside(σ)
    νmax = WaterLily.global_max(maximum(@view σ[inside(σ)]))
    return (E=E, Z=Z/κ^2, nut_nu=Float64(νmax/ν), # enstrophy in (Uκ)² and νₜ in ν: above the floor of the comparison
            pmax=Float64(WaterLily.global_max(maximum(abs, sim.flow.p))),
            umax=Float64(WaterLily.global_max(maximum(abs, u))), t=Float64(sim_time(sim)))
end

# a body measured only over a fixed box of global cell indices
struct Boxed{B} <: WaterLily.AbstractBody
    body::B
    box::CartesianIndices{2,NTuple{2,UnitRange{Int}}}
end
WaterLily.measure(b::Boxed, x, t; kwargs...) = WaterLily.measure(b.body, x, t; kwargs...)
WaterLily.sdf(b::Boxed, x, t=0; kwargs...) = WaterLily.sdf(b.body, x, t; kwargs...)
WaterLily.bbox(b::Boxed, R) = b.box

# results as TOML for the parent

function write_results(path, key, nt::NamedTuple)
    open(path, "w") do io
        println(io, "[$(key)]")
        for (k, v) in pairs(nt)
            println(io, "$(k) = $(v)")
        end
    end
end


if ROLE == "parity_serial"
    cyl = run_cylinder!(false)
    sph = run_sphere!(false)
    chan = run_channel!(false)
    write_results(joinpath(OUTDIR, "serial_cyl.toml"),  "cylinder", cyl)
    write_results(joinpath(OUTDIR, "serial_sph.toml"),  "sphere",   sph)
    write_results(joinpath(OUTDIR, "serial_chan.toml"), "channel",  chan)
    write_results(joinpath(OUTDIR, "serial_tgv.toml"),  "tgv",      run_tgv!(false))

elseif ROLE == "parity_parallel_cyl"
    using MPI
    cyl = run_cylinder!(true)
    WaterLily.mpi_rank() == 0 &&
        write_results(joinpath(OUTDIR, "parallel_cyl.toml"), "cylinder", cyl)

elseif ROLE == "parity_parallel_sph"
    using MPI
    sph = run_sphere!(true)
    WaterLily.mpi_rank() == 0 &&
        write_results(joinpath(OUTDIR, "parallel_sph.toml"), "sphere", sph)

elseif ROLE == "parity_parallel_chan"
    using MPI
    chan = run_channel!(true)
    WaterLily.mpi_rank() == 0 &&
        write_results(joinpath(OUTDIR, "parallel_chan.toml"), "channel", chan)

elseif ROLE == "parity_parallel_tgv"
    using MPI
    tgv = run_tgv!(true)
    WaterLily.mpi_rank() == 0 &&
        write_results(joinpath(OUTDIR, "parallel_tgv.toml"), "tgv", tgv)

elseif ROLE == "unit"
    using MPI
    using ForwardDiff
    using JLD2
    using ForwardDiff: Dual, Partials, value, partials

    local_dims, me, comm = init_waterlily_mpi((64, 32))
    np   = MPI.Comm_size(comm)
    Nloc = local_dims                         # rank-local interior dims
    ext  = Base.get_extension(WaterLily, :WaterLilyMPIExt)

    # every ghost holds its cell's global index (G₁ + 1000G₂ + 10⁶G₃ + 10⁹c), -1 past a domain boundary
    function halo_selfcheck(ldims, perdir)
        p, D = ext._par(), length(ldims)
        for sz in (Tuple(ldims .+ 2), Tuple(ldims .÷ 2 .+ 2), (Tuple(ldims .+ 2)..., D))
            n = sz[1:D] .- 2
            function cell(I)
                G = ntuple(k -> I[k] - 1 + p.coords[k]*n[k], D)
                G = ntuple(k -> p.periods[k] ? mod1(G[k], p.dims[k]*n[k]) : G[k], D)
                all(k -> 1 <= G[k] <= p.dims[k]*n[k], 1:D) ? sum(G[k]*1000^(k-1) for k in 1:D) + 10^9*get(Tuple(I), D+1, 1) : -1
            end
            ghost(I) = any(k -> I[k] in (1, sz[k]), 1:D)
            want = [Float64(cell(I)) for I in CartesianIndices(sz)]
            a0 = [ghost(I) ? -1.0 : want[I] for I in CartesianIndices(sz)]
            a, d = copy(a0), Dual{Nothing,Float64,1}.(a0, Partials.(tuple.(-a0)))
            b = [!ghost(I) && isodd(Int(want[I])) for I in CartesianIndices(sz)]
            comm!(x) = length(sz) > D ? WaterLily.velocity_comm!(x, perdir) : WaterLily.comm!(x, perdir)
            foreach(comm!, (a, d, b))
            @test a == want && a != a0
            @test value.(d) == want && partials.(d, 1) == -want
            @test b == [w != -1 && isodd(Int(w)) for w in want]
        end
    end

    @testset "MPI unit (rank $(me)/$(np))" begin

        @testset "par_mode + accessors" begin
            @test ext !== nothing
            @test WaterLily.par_mode[] isa ext.Parallel
            @test ext._par().halo === WaterLily._halo_backends[HALO]
            @test_throws ErrorException init_waterlily_mpi((64, 32); halo=:nope)
            @test mpi_nprocs() == np
            @test 0 <= mpi_rank() < np
            @test mpi_comm() == comm
        end

        @testset "loc in @loop bodies" begin
            off = global_offset(Val(2), Float64)
            a = zeros(Nloc .+ 2)
            @loop a[I] = loc(0,I,Float64)[1] over I ∈ inside(a)           # global coordinates
            @test all(a[I] == loc(0,I,Float64)[1] + off[1] for I in inside(a))
            @loop a[I] = WaterLily.loc(0,I,Float64)[2] over I ∈ inside(a) # qualified name: local
            @test all(a[I] == loc(0,I,Float64)[2] for I in inside(a))
            let loc = fill(3.0, size(a))                                    # a variable named loc
                @loop a[I] = loc[I] over I ∈ inside(a)
            end
            @test all(a[I] == 3 for I in inside(a))
            off32 = global_offset(Val(2), Float32)                          # not float or Dual: Float32 offset
            v = fill(zero(SVector{2,Float64}), size(a))
            @loop v[I] = loc(0,I) over I ∈ inside(v)
            @test all(v[I] == loc(0,I) + off32 for I in inside(v))
            n = zeros(Int, size(a))
            @loop n[I] = floor(Int, loc(0,I)[1]) over I ∈ inside(n)
            @test all(n[I] == floor(Int, loc(0,I)[1] + off32[1]) for I in inside(n))
            b = zeros(Bool, size(a))
            @loop b[I] = loc(0,I)[1] > 40 over I ∈ inside(b)
            @test all(b[I] == (loc(0,I)[1] + off32[1] > 40) for I in inside(b))
        end

        @testset "topology accessors" begin
            p = ext._par()
            @test p === WaterLily.par_mode[] && ext._nd() == 2 && prod(p.dims) == np
            @test ext._any_decomposed() == any(>(1), p.dims)
            @test p.coords == MPI.Cart_coords(comm) && p.nlocal == collect(Nloc)
            @test all(p.neighbors[:, j] == collect(MPI.Cart_shift(comm, j-1, 1)) for j in 1:2)
        end

        @testset "global reductions" begin
            # Σ rank = np*(np-1)/2
            @test WaterLily.global_allreduce(me) == np*(np-1)÷2
            v = fill(T(me), 3); w = WaterLily.global_allreduce(v) # a new array, v unchanged
            @test w == fill(T(np*(np-1)÷2), 3) && v == fill(T(me), 3)
            @test WaterLily.global_allreduce!(v) === v && v == w      # in place
            @test WaterLily.global_min(T(me), T(me)) == T(0)
            @test WaterLily.global_max(T(me)) == T(np-1)
            @test WaterLily.global_sum_max(T(me), T(2me)) === (T(np*(np-1)÷2), T(2np-2)) # one Allgather
            # Σ ones (one per rank) over a length-Nloc[1] vector
            a = ones(T, Nloc[1])
            @test WaterLily.global_sum(a) ≈ T(np * Nloc[1])
            # Dot product: a⋅a = Nloc[1] per rank, np ranks
            @test WaterLily.global_dot(a, a) ≈ T(np * Nloc[1])
        end

        @testset "scalar halo exchange" begin
            arr = fill(T(-1), (Nloc[1]+2, Nloc[2]+2))
            arr[2:Nloc[1]+1, 2:Nloc[2]+1] .= T(me)
            WaterLily.scalar_halo!(arr)
            g = ext._par()
            for j in 1:2
                nleft, nright = g.neighbors[1, j], g.neighbors[2, j]
                lslice = j == 1 ? @view(arr[1, 2:end-1]) : @view(arr[2:end-1, 1])
                rslice = j == 1 ? @view(arr[end, 2:end-1]) : @view(arr[2:end-1, end])
                if nleft >= 0
                    @test all(lslice .== T(nleft))
                else
                    @test all(lslice .== T(-1))
                end
                if nright >= 0
                    @test all(rslice .== T(nright))
                else
                    @test all(rslice .== T(-1))
                end
            end
        end

        @testset "halo: every ghost holds the value of its cell, edges and corners too" begin
            halo_selfcheck(Nloc, ())
        end

        @testset "inner + shell: every cell of a range once" begin
            # inner(R) and shell(R) cover R once, also when R is one or two cells thick
            for R in (inside(zeros(T, Nloc .+ 2)), CartesianIndices((2:2, 2:5)), CartesianIndices((2:3, 4:4)))
                I, S = vec(collect(WaterLily.inner(R))), collect(WaterLily.shell(R))
                @test sort!(vcat(I, S)) == sort!(vec(collect(R)))
                @test all(J -> all(j -> !WaterLily.decomposed(j) || first(R.indices[j]) < J[j] < last(R.indices[j]), 1:2), I)
            end
        end

        @testset "comm!(f, ...): the loop split around the halo ≡ after it" begin
            x = rand(T, Nloc .+ 2); y = copy(x); r1, r2 = zeros(T, size(x)), zeros(T, size(x))
            ext._overlap_min[] = 0  # split every loop
            WaterLily.comm!(x, ()) do R
                @loop r1[I] = x[I-δ(1,I)]+x[I+δ(1,I)]+x[I-δ(2,I)]+x[I+δ(2,I)] over I ∈ R
            end
            ext._overlap_min[] = 2^20
            WaterLily.comm!(y, ())
            @loop r2[I] = y[I-δ(1,I)]+y[I+δ(1,I)]+y[I-δ(2,I)]+y[I+δ(2,I)] over I ∈ inside(y)
            @test x == y && r1 == r2
        end

        @testset "global_offset + @loop coords" begin
            # `loc` in @loop gives global coordinates
            arr = zeros(T, Nloc[1]+2, Nloc[2]+2)
            apply!((i,x) -> i==1 ? x[1] : zero(T), reshape(arr, size(arr)..., 1))
            offset = WaterLily.global_offset(Val(2), T)
            @test arr[2, 2] ≈ offset[1]
            @test arr[3, 2] ≈ offset[1] + 1
        end

        @testset "bbox in global cell indices" begin
            # boxed circles: one across both rank boundaries, one that the ranks right of x = 33 miss
            r, R = T(6), inside(zeros(T, Nloc .+ 2))
            for (c, box) in ((SA{T}[33, 17], (24:45, 8:29)), (SA{T}[20, 17], (11:32, 8:29)))
                circle = AutoBody((x, t) -> √sum(abs2, x .- c) - r)
                boxed = Boxed(circle, CartesianIndices(box))
                Rb = WaterLily.local_bbox(boxed, R)
                @test Rb ⊆ R
                @test WaterLily.global_allreduce(length(Rb)) == length(boxed.box) # the blocks tile the box
                c[1] < 33 && ext._par().dims[1] > 1 &&
                    @test WaterLily.global_allreduce(Int(isempty(Rb))) > 0
                a, b = (Simulation(Nloc, (T(1), T(0)), 2r; body, T) for body in (circle, boxed))
                foreach(sim_step!, (a, b))
                @test a.flow.μ₀ == b.flow.μ₀ && a.flow.μ₁ == b.flow.μ₁ && a.flow.V == b.flow.V
                @test a.flow.p == b.flow.p && a.flow.u == b.flow.u
                @test WaterLily.total_force(a) == WaterLily.total_force(b)
                @test WaterLily.pressure_force(a) == WaterLily.pressure_force(b)
                @test WaterLily.pressure_moment(c, a) == WaterLily.pressure_moment(c, b)
            end
        end

        @testset "phys_left / phys_right gates" begin
            g = ext._par()
            for j in 1:2
                @test WaterLily.phys_left(j)  == (g.neighbors[1, j] < 0)
                @test WaterLily.phys_right(j) == (g.neighbors[2, j] < 0)
            end
        end

        @testset "decomposed + boundary_type" begin
            g = ext._par()
            for j in 1:2
                @test WaterLily.decomposed(j) == (g.dims[j] > 1)
                @test WaterLily.boundary_type(j, (1, 2)) ==
                      (WaterLily.decomposed(j) ? WaterLily.Neumann() : WaterLily.Periodic())
            end
        end

        @testset "shape-aware topology" begin
            @test ext._shape_aware_topology((1024, 64), 8) == (8, 1)
            @test ext._shape_aware_topology((128, 128), 4) == (2, 2)
        end

        @testset "ForwardDiff.Dual reductions" begin
            # per-rank Dual (me+1, partials (1, me)): SUM, MIN and MAX differ in value and partials
            mkdual2(v, p1, p2) = Dual{Nothing,Float64,2}(v, Partials{2,Float64}((p1, p2)))
            mkdual1(v, p1)     = Dual{Nothing,Float64,1}(v, Partials{1,Float64}((p1,)))
            x = mkdual2(Float64(me + 1), 1.0, Float64(me))

            # SUM: value Σ(me+1) = np(np+1)/2;  partials Σ(1, me) = (np, np(np-1)/2)
            s = WaterLily.global_allreduce(x)
            @test value(s) ≈ np * (np + 1) / 2
            @test partials(s)[1] ≈ np
            @test partials(s)[2] ≈ np * (np - 1) / 2

            # MIN: lowest value lives on rank 0 → me=0 partials (1, 0)
            mn = WaterLily.global_min(x, x)
            @test value(mn) ≈ 1.0
            @test partials(mn)[1] ≈ 1.0
            @test partials(mn)[2] ≈ 0.0

            # MAX: highest value lives on rank np-1 → partials (1, np-1)
            mx = WaterLily.global_max(x)
            @test value(mx) ≈ Float64(np)
            @test partials(mx)[1] ≈ 1.0
            @test partials(mx)[2] ≈ Float64(np - 1)

            sm = WaterLily.global_sum_max(x, x)
            @test sm[1] == s && sm[2] == mx

            a = fill(mkdual2(Float64(me), Float64(me), 1.0), 3)
            sa = WaterLily.global_allreduce(a)
            @test all(==(mkdual2(Float64(me), Float64(me), 1.0)), a)
            @test WaterLily.global_allreduce!(a) === a && a == sa
            sumvals = sum(0:np-1)               # Σ rank
            for k in 1:length(a)
                @test value(sa[k])       ≈ sumvals
                @test partials(sa[k])[1] ≈ sumvals
                @test partials(sa[k])[2] ≈ Float64(np)
            end

            arr = fill(mkdual1(-1.0, -1.0), (Nloc[1]+2, Nloc[2]+2))
            interior = mkdual1(Float64(me), Float64(me))
            arr[2:Nloc[1]+1, 2:Nloc[2]+1] .= interior
            WaterLily.scalar_halo!(arr)
            g = ext._par()
            for j in 1:2
                nleft, nright = g.neighbors[1, j], g.neighbors[2, j]
                lslice = j == 1 ? @view(arr[1, 2:end-1]) : @view(arr[2:end-1, 1])
                rslice = j == 1 ? @view(arr[end, 2:end-1]) : @view(arr[2:end-1, end])
                if nleft >= 0
                    @test all(value(d)       ≈ Float64(nleft) for d in lslice)
                    @test all(partials(d)[1] ≈ Float64(nleft) for d in lslice)
                end
                if nright >= 0
                    @test all(value(d)       ≈ Float64(nright) for d in rslice)
                    @test all(partials(d)[1] ≈ Float64(nright) for d in rslice)
                end
            end

            u = fill(mkdual1(-1.0, -1.0), (Nloc[1]+2, Nloc[2]+2, 2))
            for c in 1:2
                u[2:Nloc[1]+1, 2:Nloc[2]+1, c] .= mkdual1(Float64(me + 10c), Float64(c))
            end
            WaterLily.velocity_halo!(u)
            for c in 1:2, j in 1:2
                nleft, nright = g.neighbors[1, j], g.neighbors[2, j]
                lslice = j == 1 ? @view(u[1, 2:end-1, c]) : @view(u[2:end-1, 1, c])
                rslice = j == 1 ? @view(u[end, 2:end-1, c]) : @view(u[2:end-1, end, c])
                if nleft >= 0
                    @test all(value(d)       ≈ Float64(nleft + 10c) for d in lslice)
                    @test all(partials(d)[1] ≈ Float64(c)           for d in lslice)
                end
                if nright >= 0
                    @test all(value(d)       ≈ Float64(nright + 10c) for d in rslice)
                    @test all(partials(d)[1] ≈ Float64(c)            for d in rslice)
                end
            end
        end

        @testset "halo, 3D and periodic: every ghost holds the value of its cell" begin
            # last (it changes the decomposition): 2×2×1 ranks, perBC! wraps z and the halo x and y
            ld, _, _ = init_waterlily_mpi((16, 16, 8); perdir=(1, 2, 3))
            halo_selfcheck(ld, (1, 2, 3))
        end

        @testset "sgs! across rank boundaries: second order in a periodic box" begin
            # test_les.jl's check on 2×2 ranks: a local wrap or copy of νₜ at a rank boundary is a first-order error
            ν(x,k) = 1+sin(k*x[1]+0.3)*cos(k*x[2]+0.7)/2
            uₑ(i,x,k) = i==1 ? sin(k*x[1])*cos(k*x[2]) : -cos(k*x[1])*sin(k*x[2]+0.4)
            ∇u(i,x,k) = ForwardDiff.gradient(z -> uₑ(i,z,k), x)
            exact(i,x,k) = sum(j -> ForwardDiff.derivative(s -> (y = x+s*SA[j==1,j==2]; ν(y,k)*(∇u(i,y,k)[j]+∇u(j,y,k)[i])), 0.), 1:2)
            loc_νₜ(I,u;Δ,k,off) = ν(loc(0,I,eltype(u))+off,k) # a model is called by the loop, so it adds the offset
            err = map((32,64)) do N
                k = 2π/N
                sim = @distributed Simulation((N,N),(0,0),N; ν=0., T=Float64, perdir=(1,2), u0=(i,x)->uₑ(i,x,k))
                a = sim.flow; off = global_offset(Val(2), Float64)
                @test all(WaterLily.decomposed, 1:2)
                a.f .= 0; sgs!(a,a.u,0.; νₜ=loc_νₜ, k, off)
                WaterLily.global_max(maximum(abs(a.f[I,i]-exact(i,loc(i,I,Float64)+off,k)) for I ∈ inside(a.p), i ∈ 1:2))/k^2
            end
            @test err[2] < 0.01 && 3.5 < err[1]/err[2] < 4.5
        end

        @testset "δv: the domain-face rule does not apply at a rank boundary" begin
            # a deforming circle across the rank boundaries: the source of a projection from rest is serial's
            R,Tc = 8.,64.; s(t) = 1-(1-cospi(2t/Tc))/4; c = SA[30.5,29.5]; n = (64,64)
            sim = @distributed Simulation(n,(0,0),2R; ν=0.1, T=Float64, body=AutoBody((x,t)->√(x'*x)-R,(x,t)->(x .- c)/s(t)))
            a,b = sim.flow,sim.pois; L = b.levels[1].L; off = Tuple(global_offset(Val(2),Int))
            measure!(sim,Tc/4); a.u .= 0; WaterLily.mom_project!(a,b,1,Tc/4)
            δvₛ(I) = 1-sum(1:2) do i # the serial rule, in global cell indices
                f,g = L[I,i],L[I+δ(i,I),i]
                I.I[i]+off[i] ∈ (2,n[i]+1) && iszero(f*g) ? max(f,g) : (f+g)/2
            end/2
            @test WaterLily.global_max(maximum(abs(b.levels[1].z[I]+δvₛ(I)*WaterLily.div(I,a.V)) for I ∈ inside(a.p))) < 1e-14
            @test WaterLily.global_sum(count(I->δvₛ(I)≠WaterLily.δv(L,I), inside(a.p))) > 0 # the case has such cells
        end

        @testset "load!(; scale): each rank regrids its block from its own file" begin
            lin(x, c) = 1 + x[1] + 2x[2] + 10c   # linear in global coordinates: interpolated exactly
            dir, m = mkpath(joinpath(OUTDIR, "regrid_$(HALO)")), (32, 16)
            function fill_lin!(flow, off)
                p, u = flow.p, flow.u
                for I in CartesianIndices(p)
                    p[I] = lin(loc(0,I,T)+off, 0)
                    for i in 1:2; u[I,i] = lin(loc(i,I,T)+off, i); end
                end
            end
            sim1 = @distributed Simulation(m, (1,0), 4; T)
            fill_lin!(sim1.flow, global_offset(Val(2), T))
            save!("rank$(mpi_rank()).jld2", sim1; dir)
            sim2 = @distributed Simulation(2 .* m, (1,0), 8; T)
            load!(sim2; fname="rank$(mpi_rank()).jld2", dir, scale=2)
            off, p, u = global_offset(Val(2), T), sim2.flow.p, sim2.flow.u
            within(x) = all(0 .< x .< 2 .* m)       # the ghosts at rank boundaries too, not those past the domain
            @test all(p[I] ≈ lin((loc(0,I,T)+off)/2, 0) for I in CartesianIndices(p) if within(loc(0,I,T)+off))
            @test all(u[I,i] ≈ lin((loc(i,I,T)+off)/2, i) for I in CartesianIndices(p), i in 1:2 if within(loc(i,I,T)+off))
            @test sim2.flow.Δt[end] == WaterLily.CFL(sim2.flow)
            sim3 = @distributed Simulation(2 .* m .+ (16, 8), (1,0), 8; T) # a larger domain moves the blocks
            @test_throws ErrorException load!(sim3; fname="rank$(mpi_rank()).jld2", dir, scale=2)
        end
    end


else
    error("Unknown ROLE: $(ROLE)")
end
