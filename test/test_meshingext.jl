using Makie, Meshing

@testset "WaterLilyMeshingExt.jl" begin
    # create a spherical signed distance function
    n = 16
    grid = range(0, n; length=n) # 16 evently spaced coordinates from 0 to n
    center = (n + 1) / 2
    radius = 5
    sdf = [
        √((i - center)^2 + (j - center)^2 + (k - center)^2) - radius
        for i ∈ grid, j ∈ grid, k ∈ grid
    ]
    # extract the zero-level surface
    mesh = WaterLily.isosurface_mesh(sdf, 0)
    @test length(mesh.position) > 0
    @test length(mesh.faces) > 0
    # check mesh points and faces
    @test all(isfinite(x) for pos ∈ mesh.position for x ∈ Tuple(pos))
    @test all(1 ≤ i ≤ length(mesh.position)
        for face ∈ mesh.faces for i ∈ Tuple(face))
    # check the distance from each point to the expected sphere
    sdf_error(p, r) = abs(√sum(abs2, p .- center) - r)
    @test maximum(sdf_error(p, radius) for p ∈ mesh.position) ≈ 0 atol=0.75
    # check that changing the level changes the radius
    shifted_mesh = WaterLily.isosurface_mesh(sdf, 1)
    @test length(shifted_mesh.position) > 0
    @test length(shifted_mesh.faces) > 0
    @test maximum(sdf_error(p, radius + 1) for p ∈ shifted_mesh.position) ≈ 0 atol=0.75
    # check get_body extracts the same zero-level mesh
    body_mesh = WaterLily.get_body(sdf, Val(true))
    @test body_mesh.position == mesh.position
    @test body_mesh.faces == mesh.faces
end

@testset "WaterLilyMeshingExt.jl no surface" begin
    # create a scalar field with no zero-level surface
    n = 16
    no_surface = fill(1.0, n, n, n)
    empty_mesh = WaterLily.isosurface_mesh(no_surface, 0)
    @test length(empty_mesh.position) == 0
    @test length(empty_mesh.faces) == 0
    # check the empty body
    empty_body = WaterLily.get_body(no_surface, Val(true))
    @test length(empty_body.position) == 0
    @test length(empty_body.faces) == 0
    @test empty_body.position == empty_mesh.position
    @test empty_body.faces == empty_mesh.faces
end
