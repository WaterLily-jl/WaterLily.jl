module WaterLilyReadVTKExt

using ReadVTK, WaterLily
import WaterLily: load!

"""
    components_last(a::Array)

Permute the dimensions such that the u₁,u₂,(u₃) components of a vector field are the last dimensions and not the first
this is reqired for the vtk file.
"""
components_last(a::AbstractArray{T,N}) where {T,N} = permutedims(a,[2:N...,1])

"""
    load!(a::AbstractSimulation, ::Val{:pvd}; kwargs...)

Restart a simulation from a pvd collection file, using the last saved vtk file.
The velocity and pressure field of `a::AbstractSimulation`` are overwriten by the one in the vtk file.
A file without the ghost cells, the default of `vtkWriter`, gets them rebuilt by `BC!`, which restarts exactly
with the boundary conditions given by `uBC`; write with `include_bc=true` to restart exactly with any other.
The time step is also updated to match the time step of the vtk file, such that the simulation can be restarted and continued.
Keyword arguments considered are `fname="WaterLily.pvd"` and `attrib=default_attrib()`.
"""
function load!(a::AbstractSimulation, ::Val{:pvd}; kwargs...)
    fname = get(Dict(kwargs), :fname, "WaterLily.pvd")
    attrib = get(Dict(kwargs), :attrib, default_attrib())
    vtk = VTKFile(PVDFile(fname).vtk_filenames[end])
    extent = filter(!iszero,ReadVTK.get_whole_extent(vtk)[2:2:end]);
    cell_data = !isempty(ReadVTK.piece(vtk)["CellData"]) # older versions wrote point data
    # the interior cells, or all of them with the ghosts (`include_bc=true` and older versions)
    ghosts = extent.+!cell_data == collect(size(a.flow.p))
    text = "The dimensions of the simulation do not match the dimensions of the vtk file."
    @assert ghosts || extent == collect(size(a.flow.p)).-2 text
    R = ghosts ? CartesianIndices(a.flow.p) : inside(a.flow.p)
    # fill the arrays for pressure and velocity, on the host
    data = cell_data ? get_cell_data(vtk) : get_point_data(vtk)
    pressure = get(Dict(kwargs), :pressure, "Pressure")
    velocity = get(Dict(kwargs), :velocity, "Velocity")
    p,u = Array(a.flow.p),Array(a.flow.u)
    p[R] .= WaterLily.squeeze(Array(get_data_reshaped(data[pressure]; cell_data)))
    u[R,:] .= WaterLily.squeeze(components_last(Array(get_data_reshaped(data[velocity]; cell_data))))
    copyto!(a.flow.p,p); copyto!(a.flow.u,u)
    # reset time to work with the new time step, and rebuild the ghosts that were not written
    a.flow.Δt[end] = t = PVDFile(fname).timesteps[end]*a.L/a.U
    ghosts || (WaterLily.BC!(a.flow.u,a.flow.uBC,false,a.flow.perdir,t); WaterLily.perBC!(a.flow.p,a.flow.perdir))
    push!(a.flow.Δt,WaterLily.CFL(a.flow))
    # return a writer if needed
    k = length(PVDFile(fname).timesteps)
    vtkWriter(split(fname,".pvd")[1],PVDFile(fname).directories[1],
              WaterLily.pvd_collection(fname;append=true),attrib,k;include_bc=ghosts)
end

end # module
