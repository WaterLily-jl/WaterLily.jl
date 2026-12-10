abstract type AbstractPoisson{T,S,V} end

"""
    Poisson{T::Float, S<:AbstractArray{T,D}, V<:AbstractArray{T,D+1}, P<:NTuple}

Composite type for conservative variable coefficient Poisson equations:

    ∮ds β ∂x/∂n = σ

The resulting linear system is

    Ax = [L+D+L']x = z

where A is symmetric, block-tridiagonal and extremely sparse. Moreover,
`D[I]=-∑ᵢ(L[I,i]+L'[I,i])`. This means matrix storage, multiplication,
etc. can be easily implemented and optimized without external libraries.

To help iteratively solve the system above, the Poisson structure holds
helper arrays for `inv(D)`, the error `ϵ`, and residual `r=z-Ax`. An iterative
solution method then estimates the error `ϵ=̃A⁻¹r` and increments `x+=ϵ`, `r-=Aϵ`.
"""
struct Poisson{T,S<:AbstractArray{T},V<:AbstractArray{T},P<:NTuple} <: AbstractPoisson{T,S,V}
    L :: V # Lower diagonal coefficients
    D :: S # Diagonal coefficients
    iD :: S # 1/Diagonal
    x :: S # approximate solution
    ϵ :: S # increment/error
    r :: S # residual
    z :: S # source
    n :: Vector{Int16} # pressure solver iterations
    perdir :: P # direction of periodic boundary condition
    inslen :: Int # global number of inside cells
    nsolved :: Base.RefValue{Int} # global number of solved rows (iD≠0), -1 until `residual!` counts them
    function Poisson(x::AbstractArray{T},L::AbstractArray{T},z::AbstractArray{T};perdir=()) where T
        @assert axes(x) == axes(z) && axes(x) == Base.front(axes(L)) && last(axes(L)) == eachindex(axes(x))
        r,ϵ,D,iD = ntuple(_->zeros_on(get_backend(x),T,size(x)),4)
        set_diag!(D,iD,L)
        new{T,typeof(x),typeof(L),typeof(perdir)}(L,D,iD,x,ϵ,r,z,[],perdir,global_length(inside(x)),Ref(-1))
    end
end

using ForwardDiff: Dual,Tag
Base.eps(::Type{D}) where D<:Dual{Tag{G,T}} where {G,T} = eps(T)
function set_diag!(D,iD,L)
    @inside D[I] = diag(I,L)
    @inside iD[I] = iszero(D[I]) ? D[I] : inv(D[I])
end
update!(p::Poisson) = (p.nsolved[] = -1; set_diag!(p.D,p.iD,p.L))

@fastmath @inline function diag(I::CartesianIndex{d},L) where {d}
    s = zero(eltype(L))
    for i in 1:d
        s -= @inbounds(L[I,i]+L[I+δ(i,I),i])
    end
    return s
end
# Solid fraction 1+diag/2d, except a domain face zeroed by `BC!` takes the opposite face's value
@fastmath @inline δv(L,I::CartesianIndex{d},w=ntuple(_->(true,true),d)) where d = 1-sum(_tuple_inl(Val(d)) do i
    a,b = @inbounds L[I,i],L[I+δ(i,I),i]
    (I.I[i]==2 ? w[i][1] : I.I[i]==size(L,i)-1 && w[i][2]) && iszero(a*b) ? max(a,b) : (a+b)/2
end)/d
# the (first,last) cells of each direction that touch a domain face written by `BC!`: not periodic, not a rank boundary
bc_faces(perdir,d) = ntuple(j->(j∉perdir && phys_left(j)::Bool, j∉perdir && phys_right(j)::Bool),d)
@inline project_source(I,u,V,L,w...) = div(I,u)-δv(L,I,w...)*div(I,V) # flow divergence, not BDIM-ϵ stretching

"""
    mult!(p::Poisson,x)

Efficient function for Poisson matrix-vector multiplication.
Fills `p.z = p.A x` with 0 in the ghost cells.
"""
function mult!(p::Poisson,x)
    @assert axes(p.z)==axes(x)
    comm!(x,p.perdir)
    fill!(p.z,0)
    @inside p.z[I] = mult(I,p.L,p.D,x)
    return p.z
end
@fastmath @inline function mult(I::CartesianIndex{d},L,D,x) where {d}
    s = zero(eltype(L))
    for i in 1:d
        s += @inbounds(L[I,i]*(x[I-δ(i,I)]-x[I])+L[I+δ(i,I),i]*(x[I+δ(i,I)]-x[I]))
    end
    return s
end

"""
    residual!(p::Poisson; comm=true)

Computes the residual `r = z-Ax` and corrects it such that
`r = 0` if `iD==0` which ensures local satisfiability
    and
`sum(r) = 0` which ensures global satisfiability.

The global correction is done by adjusting all points uniformly,
minimizing the local effect. Other approaches are possible.
`comm=false` skips the halo of `x`, whose ghosts must then be filled already.

Note: These corrections mean `x` is not strictly solving `Ax=z`, but
without the corrections, no solution exists.
"""
function residual!(p::Poisson; comm=true)
    res!(R) = @loop p.r[I] = ifelse(p.iD[I]==0,zero(eltype(p.r)),p.z[I]-mult(I,p.L,p.D,p.x)) over I ∈ R
    comm ? comm!(res!,p.x,p.perdir) : res!(inside(p.x))
    p.nsolved[] < 0 && (p.nsolved[] = global_allreduce(count(!iszero,p.iD)))
    s = global_sum(p.r)/p.nsolved[] # only solved rows absorb the imbalance
    abs(s) <= 2eps(eltype(s)) && return
    @inside p.r[I] = ifelse(p.iD[I]==0,zero(eltype(p.r)),p.r[I]-s)
end

# x += ωϵ and, unless residual=false, r -= ωAϵ
function increment!(p::Poisson{T};ω=1,residual=true) where {T}
    residual || return @inside p.x[I] = p.x[I]+ω*p.ϵ[I]
    comm!(p.ϵ,p.perdir) do R
        @loop (p.r[I] = p.r[I]-ω*mult(I,p.L,p.D,p.ϵ);
               p.x[I] = p.x[I]+ω*p.ϵ[I]) over I ∈ R
    end
end
"""
    Jacobi!(p::Poisson; it=1)

Jacobi smoother. Runs `it` iterations with relaxation parameter `ω` scaling the deferred corrections in `increment!`.
Note: This runs for general backends but converges _very_ slowly.
"""
@fastmath Jacobi!(p;it=1,ω=1) = for _ ∈ 1:it
    @inside p.ϵ[I] = p.r[I]*p.iD[I]
    increment!(p;ω)
end

@fastmath @inline function gauss(I::CartesianIndex{d},r,L,iD,x) where {d}
    s = @inbounds(r[I])
    for i in 1:d
        s -= @inbounds(x[I-δ(i,I)]*L[I,i] + x[I+δ(i,I)]*L[I+δ(i,I),i])
    end
    return s*@inbounds(iD[I])
end

@inline function gauss_rb(x,r,L,iD,k₀,Iv::CartesianIndex{d}) where {d}
    k = 2*Iv.I[end] - 1 - (sum(Base.front(Iv.I)) + k₀) % 2 # double the k-index and shift for red-black indexing
    I = CartesianIndex(ntuple( i-> i==d ? k : Iv.I[i], d))
    iD[I]==0 && return # with an odd size, the last k is a ghost for one colour
    x[I] = gauss(I,r,L,iD,x)
end

@inline function half_rangek(x::AbstractArray{T,N}) where{T,N}
    return CartesianIndices(ntuple( i-> i==N ? (2:cld(size(x,i),2)) : (2:size(x,i)-1), N)) # every interior k of both colours
end

"""
    GaussSeidelRB!(p::Poisson;it=4, ω=1, residual=true)

Red-black Gauss-Seidel smoother. Runs `it` iterations; a complete red-black cycle requires `it` to be even.
`ω` under-/over-relaxes the solution through scaling the deferred corrections in `increment!`.
`residual=false` skips the update of the residual.
Note: This performs best on GPU configurations and is the default smoother.
"""
function GaussSeidelRB!(p::Poisson{T};it=4, ω=1, residual=true) where {T}
    @inside p.ϵ[I] = p.r[I]*p.iD[I]  # initialize ϵ
    # one halo for all the sweeps (ghosts lag by a sweep after the first, which overlaps the halo)
    comm!(p.ϵ,p.perdir,half_rangek(p.ϵ)) do R
        @loop gauss_rb(p.ϵ,p.r,p.L,p.iD,1,I) over I ∈ R
    end
    for i ∈ 2:it
        @loop gauss_rb(p.ϵ,p.r,p.L,p.iD,i,I) over I ∈ half_rangek(p.ϵ)
    end
    increment!(p;ω,residual) # increment solution and residual
end

using LinearAlgebra: ⋅
import AcceleratedKernels as AK
"""
    perdot(a,b,perdir)

Apply dot product to the inner cells of two _scalar_ fields, assuming zero values in ghost cell when using Neumann BC.
"""
perdot(a,b,::Tuple{}) = a⋅b
perdot(a,b,perdir,R=inside(a)) = perdot(get_backend(a),a,b,R)
perdot(::CPU,a,b,R) = sum(@inbounds(a[I]*b[I]) for I ∈ R)
perdot(B::Backend,a,b,R) = AK.mapreduce(I->@inbounds(a[I]*b[I]),+,R;backend=B) # reduces over the indices, no views
global_perdot(a,b,perdir,R...) = global_allreduce(perdot(a,b,perdir,R...))

"""
    pcg!(p::Poisson; it=6)

Conjugate-Gradient smoother with Jacobi preconditioning. Runs at most `it` iterations,
but will exit early if the Gram-Schmidt update parameter `|α| < 1%` or `|r D⁻¹ r| < 1e-8`.
Note: This runs for general backends.
"""
function pcg!(p::Poisson{T};it=6,kwargs...) where T
    x,r,ϵ,z = p.x,p.r,p.ϵ,p.z
    @inside z[I] = ϵ[I] = r[I]*p.iD[I]
    rho = global_dot(r,z)
    abs(rho)<10eps(T) && return
    for i in 1:it
        comm!(ϵ,p.perdir) do R
            @loop z[I] = mult(I,p.L,p.D,ϵ) over I ∈ R
        end
        alpha = rho/global_perdot(z,ϵ,p.perdir)
        (abs(alpha)<1e-2 || abs(alpha)>1e2) && return # alpha should be O(1)
        @loop (x[I] += alpha*ϵ[I];
               r[I] -= alpha*z[I]) over I ∈ inside(x)
        i==it && return
        @inside z[I] = r[I]*p.iD[I]
        rho2 = global_dot(r,z)
        abs(rho2)<10eps(T) && return
        beta = rho2/rho
        @inside ϵ[I] = beta*ϵ[I]+z[I]
        rho = rho2
    end
end

"""
    L₂(a,R=inside(a))

Squared L₂ norm of array `a` over `R`, which excludes the ghost cells by default.
"""
L₂(a,R::CartesianIndices=inside(a)) = L₂(get_backend(a),a,R)
L₂(::CPU,a,R) = sum(abs2,@inbounds(a[I]) for I ∈ R)
L₂(B::Backend,a,R) = AK.mapreduce(I->abs2(@inbounds(a[I])),+,R;backend=B)
L₂(p::Poisson) = global_dot(p.r, p.r) # special method since outside(p.r)≡0
L₁(p::Poisson) = global_allreduce(local_sumabs(p.r)) # special method since outside(p.r)≡0
L∞(p::Poisson) = global_max(maximum(abs,p.r))
"""
    L₁L∞(p::Poisson)

Returns the L₁(p) and L∞(p) norms of the `p::Poisson` residual `r`.
"""
L₁L∞(p::Poisson) = global_sum_max(L₁L∞(get_backend(p.r),p.r)...)
L₁L∞(::CPU,r) = (sum(abs,r),maximum(abs,r))
L₁L∞(::Backend,r) = AK.mapreduce(x->(abs(x),abs(x)),(a,b)->(a[1]+b[1],max(a[2],b[2])),r;init=(zero(eltype(r)),zero(eltype(r))))

# mean residual  Σ|r|/N < tol/10   ⟺   L₁(p)=Σ|r| < (tol/10)·N
l1n_tol(p::Poisson, tol) = (Float64(tol)/10) * p.inslen

"""
    solver!(A::Poisson;tol=2e-3,itmx=1e3)

Approximate iterative solver for the Poisson matrix equation `Ax=b`.

  - `A`: Poisson matrix with working arrays.
  - `A.x`: Solution vector. Can start with an initial guess.
  - `A.z`: Right-Hand-Side vector. Will be overwritten!
  - `A.n[end]`: stores the number of iterations performed.
  - `tol`: Grid-independent max-norm (worst-cell) tolerance `max|r| < tol`. This is the
        knob to tune: on refined grids the mean residual clears `tol/10` with margin, so
        the max-norm is the binding constraint — lower `tol` for tighter divergence.
        Convergence also requires the mean residual `Σ|r|/N < tol/10` (same units as the
        max-norm, no hidden exponents: the bulk sits 10× below the cap).
  - `itmx`: Maximum number of iterations.

`solver!(f, A)` then runs `f(inside(A.x))`.
"""
function solver!(p::Poisson;tol=2e-3,itmx=1e3)
    r₁tol = l1n_tol(p, tol); r∞tol = tol
    residual!(p); r₁, r∞ = L₁L∞(p)
    nᵖ=0; @log ", $nᵖ, $r∞, $r₁\n"
    while nᵖ<itmx
        pcg!(p); r₁, r∞ = L₁L∞(p); nᵖ+=1
        @log ", $nᵖ, $r∞, $r₁\n"
        (r₁<r₁tol && r∞<r∞tol) && break
    end
    pin_pressure!(p); comm!(p.x,p.perdir)
    push!(p.n,nᵖ)
end
solver!(f, p::AbstractPoisson; synced=false, kwargs...) = (solver!(p; kwargs...); f(inside(p.x)))

"""
    pin_pressure!(p::Poisson)

Subtract the global mean of the interior of `p.x`, the null space of the operator.
"""
function pin_pressure!(p::Poisson{T}) where T
    s = T(global_sum(@view p.x[inside(p.x)]) / p.inslen)
    @inside p.x[I] = p.x[I] - s
end
