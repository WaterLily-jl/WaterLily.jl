module WaterLilyWriteVTKExt

using WriteVTK, WaterLily
import WaterLily: vtkWriter, save!, default_attrib, pvd_collection
using Printf: @sprintf
import Base: close

"""
    pvd_collection(fname;append=false)

Wrapper for a `paraview_collection` that returns a pvd file header
"""
pvd_collection(fname;append=false) = paraview_collection(fname;append=append)
"""
    VTKWriter(fname;attrib,dir,T)

Generates a `VTKWriter` that hold the collection name to which the `vtk` files are written.
The default attributes that are saved are the `Velocity` and the `Pressure` fields.
Custom attributes can be passed to the `attrib` keyword as a `Dict` of `name=>func`, written as cell data,
or `name=>(func=>at)` for a field at another location `at` (see `WaterLily.stagger`): point data at the cell
corners, `NaN` on the last points past the ghost cells, and interpolated to the cell centers anywhere else.
For a vector or tensor field, `at` can also be an array of the locations of its components, which are all
interpolated to the cell centers, such as `CartesianIndices((D,D))` for `u[I,i]*u[I,j]` or `[(:edge,i) for i in 1:3]`
for the 3D `curl`.
"""
struct VTKWriter
    fname         :: String
    dir_name      :: String
    collection    :: WriteVTK.CollectionFile
    output_attrib :: Dict{String}
    count         :: Vector{Int}
end
function vtkWriter(fname="WaterLily";attrib=default_attrib(),dir="vtk_data",T=Float32)
    !isdir(dir) && mkdir(dir)
    VTKWriter(fname,dir,pvd_collection(fname),attrib,[0])
end
function vtkWriter(fname,dir::String,collection,attrib::Dict{String},k)
    VTKWriter(fname,dir,collection,attrib,[k])
end
_velocity(a::AbstractSimulation) = a.flow.u |> Array;
_pressure(a::AbstractSimulation) = a.flow.p |> Array;
"""
    default_attrib()

Returns a `Dict` containing the `name` and `bound_function` for the default attributes.
The `name` is used as the key in the `vtk` file and the `bound_function` generates the data
to put in the file. With this approach, any variable can be save to the vtk file.
`Velocity` holds the staggered components for `load!`, written at the cell centers.
"""
default_attrib() = Dict("Velocity"=>_velocity, "Pressure"=>_pressure)
"""
    save!(w::VTKWriter, sim<:AbstractSimulation)

Write the simulation data at time `sim_time(sim)` to a `vti` file and add the file path
to the collection file.
"""
function save!(w::VTKWriter, a::AbstractSimulation)
    k = w.count[1]; N=size(a.flow.p)
    vtk = vtk_grid(w.dir_name*@sprintf("/%s_%06i", w.fname, k), [0.5:n+0.5 for n in N]...) # cell I centered at I
    for (name,attr) in w.output_attrib
        func,at = attr isa Pair ? attr : (attr,:center)
        kind,data = vtk_data(func(a),at,N); vtk[name,kind] = data
    end
    vtk_save(vtk); w.count[1]=k+1
    w.collection[round(sim_time(a),digits=4)]=vtk
end
"""
    vtk_data(a,at,N)

Cell data for a field `a` at the cell centers, or point data padded with `NaN` to the `N.+1` points for a field at
the cell corners, the only locations `at` in a `vti` image. A field anywhere else is linearly interpolated to the cell
centers, as are the components of a field with an array `at` of their locations.
"""
function vtk_data(a::AbstractArray{T},at,N) where T
    D = length(N); C = size(a)[D+1:end]
    if at isa AbstractArray # a location per component
        size(at)==C || throw(DimensionMismatch("$(size(at)) locations for $C components"))
        S = map(l->WaterLily.stagger(l,D),at); return VTKCellData(),components_first(center(a,c->S[c],N),D)
    end
    s = WaterLily.stagger(at,D)
    all(==(-0.5),s) || return VTKCellData(),components_first(all(iszero,s) ? a : center(a,_->s,N),D)
    b = fill(float(T)(NaN), (N.+1)..., C...); b[CartesianIndices(a)] .= a
    return VTKPointData(),components_first(b,D)
end
# interpolate each component a[:,c] from its offset `s(c)` to the cell centers, as `interp` does from the faces
center(a::AbstractArray{T},s,N) where T = [WaterLily._interp(WaterLily._interp_clamp(loc(0,I,T) .- T.(s(c)), N), a, c.I...)
                                           for I in CartesianIndices(N), c in CartesianIndices(size(a)[length(N)+1:end])]
"""
    close(w::VTKWriter)

Closes the `VTKWriter`, this is required to write the collection file.
"""
close(w::VTKWriter)=(vtk_save(w.collection);nothing)
"""
    components_first(a::Array,D=ndims(a)-1)

Move the component axes of a vector or tensor field `a[I,i,j]` in front of its `D` grid axes, as the `vtk`
file requires. They are reversed, so the components of a tensor are numbered row-major: `a[I,1,1]`, `a[I,1,2]`, ...
"""
components_first(a::AbstractArray{T,N},D=N-1) where {T,N} = N==D ? a : permutedims(a,(N:-1:D+1...,1:D...))

end # module
