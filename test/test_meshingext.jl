using Makie, Meshing

@testset "WaterLilyMeshingExt.jl" begin
    n = 16
    center = (n + 1) / 2
    radius = 5

    sdf = [
        sqrt((i - center)^2 + (j - center)^2 + (k - center)^2) - radius
        for i in 1:n, j in 1:n, k in 1:n
    ]

    # Test isosurface_mesh 
    mesh = WaterLily.isosurface_mesh(sdf, 0)

    @test !isempty(mesh.position)
    @test !isempty(mesh.faces)

    # Test get_body
    body_mesh = WaterLily.get_body(sdf, Val(true))

    @test !isempty(body_mesh.position)
    @test !isempty(body_mesh.faces)

    @test body_mesh.position == mesh.position
    @test body_mesh.faces == mesh.faces

    # Test plot_body_obs!
    fig = Makie.Figure()
    ax = Makie.Axis3(fig[1, 1])
    mesh_observable = Makie.Observable(mesh)

    plotted_mesh = WaterLily.plot_body_obs!(ax, mesh_observable)

    @test plotted_mesh !== nothing
end

@testset "isosurface_mesh with no surface" begin
    no_surface = fill(1.0, 16, 16, 16)
    empty_mesh = WaterLily.isosurface_mesh(no_surface, 0)

    @test isempty(empty_mesh.position)
    @test isempty(empty_mesh.faces)

    # empty body
    empty_body = WaterLily.get_body(no_surface, Val(true))

    @test isempty(empty_body.position)
    @test isempty(empty_body.faces)
end
