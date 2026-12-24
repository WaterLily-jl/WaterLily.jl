# WaterLily.jl release notes

## v1.14

- **Wall-modelled LES**: the `remeasure` hook `wall_slip!` gives the band within `ϵ` of the body a log-law profile and the `udf` `wall_stress!` carries its stress, so turbulent boundary layers can run on coarse grids, e.g. `sim_step!(sim; remeasure=wall_slip!, udf=wall_stress!, body=sim.body, ϵ=sim.ϵ)`. Each wall point finds its own `ϵ⁺` from the band velocity, the model switches off where the profile is not log-like (so laminar flow is plain BDIM), and outside the band `νₜ` is Smagorinsky with constant `C` (default 0). `total_force`, `total_moment` and `total_force_and_moment` now take a `udf` and its keywords to include its force, e.g. `total_force(sim; udf=wall_stress!, body=sim.body, ϵ=sim.ϵ)`. The internal `face_momentum` takes `f` as its second argument.
- **Hand-off to resolved turbulence**: the `remeasure` hook `wall_kick!` adds a random divergence-free velocity just outside the wall-model band, scaled with the local wall stress, so the outer boundary layer becomes turbulent and carries the stress the model hands over. Use it after `wall_slip!`, e.g. `remeasure=(sim,t)->(wall_slip!(sim,t); wall_kick!(sim,t))`.
- **Random noise**: `WaterLily.noise(x,period,seed)` is smooth random noise with zero mean, unit variance and unit length scale, optionally periodic. It is a continuous function of position (and time, as an extra coordinate) that stores nothing, so it works inside GPU kernels.
- **`remeasure` hook**: `sim_step!(sim; remeasure=f)` calls `f(sim,t)` before every step in place of `measure!(sim,t)`, with `t` the end of the step, and `viz!` and `sim_gif!` pass it on. Use it to move the body, for example from the fluid forces, and then call `measure!(sim,t)`. This replaces redefining `WaterLily.measure!(sim::Simulation,t)` in a script.

## v1.13

- **The `Simulation` keeps the time** in `sim.clock`, an immutable `Clock` with `t`, `it`, `Δt` (next step) and `Δt⁰` (last step), replacing `flow.Δt::Vector`: `sim.flow.Δt[end]` is `sim.clock.Δt` and `sum(sim.flow.Δt[1:end-1])` is `sim.clock.t`. `mom_step!` returns the next step, flow-level functions take the time as an argument, and older JLD2 checkpoints no longer load. Companion PRs: BiotSavartBCs 1.3, WaterLilyMeshBodies 0.3, LilyPad, ParametricBodies, Pathlines, CoupledSimulations and WaterLily-Examples ([#426](https://github.com/WaterLily-jl/WaterLily.jl/pull/426)).
- **Momentum-balance forces**: `total_force` and `total_moment` now sum the momentum the body gives the control volume within `sim.ϵ` of the body. This greatly improves the viscous force accounting and ensures consistent solving and measurement of the flow.
- **Closed pressure integrals**: `pressure_force` and `pressure_moment` now sum the pressure term `μ₀∇p` over the faces, so a uniform pressure gives exactly zero (#369).
- **Breaking:** the deprecated `uλ` keyword of `Simulation` and `Flow` is removed: pass the initial velocity as `u0`.
- **Viscous integrals**: Deprecation warning for `viscous_force` and `viscous_moment` since they are now defined as the difference of `total` and `pressure`, which should be called separately instead.
- **Aqua.jl checks** ([#420](https://github.com/WaterLily-jl/WaterLily.jl/pull/420)): a new `aqua` test set runs [Aqua.jl](https://github.com/JuliaTesting/Aqua.jl) on the package with no exclusions. To pass it, every dependency and weak dependency has a compat entry, the undefined `Bodies` export and the `Base.eps` method for `ForwardDiff.Dual` types are removed, and `loc(i,I,T)` takes an integer `i`. **Breaking:** the pirated `Base.front` and `Base.last` methods for a `CartesianIndex` are removed too: split a component index `Ii` with `CartesianIndex(Base.front(Tuple(Ii)))` and `last(Tuple(Ii))` (inside `@loop` use `Tuple(Ii)`, not `Ii.I`).
- **LES models** ([#418](https://github.com/WaterLily-jl/WaterLily.jl/pull/418), **breaking** for `sgs!` users): `sgs!` and the eddy viscosity models `smagorinsky`, `vreman` and `wale` are exported, e.g. `sim_step!(sim; udf=sgs!, νₜ=wale)`, with optional keywords `C` and `Δ`. A model is now `νₜ(I,u;Δ,kwargs...)` and builds the velocity gradient in the kernel, so the `S` buffer and the `S` and `Cs` keywords are gone (`Cs` is now `C`). `mom_step!` no longer allocates with a `udf`.
- **`sgs!` fixes** ([#416](https://github.com/WaterLily-jl/WaterLily.jl/pull/416)): the SGS flux is now the full `2νₜS̅ᵢⱼ` and includes the domain boundaries, `νₜ` is interpolated to each flux (second-order accurate) and a call is 2 to 4 times faster. Results of runs that use `sgs!` change.
- **Faster red-black smoother** ([#366](https://github.com/WaterLily-jl/WaterLily.jl/pull/366)): `gauss_rb` sweeps each colour with stride 2 along the first dimension, so the pressure solver reads memory in order. The result is unchanged.
- **GPU projection regression fixed** ([#417](https://github.com/WaterLily-jl/WaterLily.jl/pull/417), [@KristianHolme](https://github.com/KristianHolme)): `project_source` inlines the `δv` tuple again, so GPU cases of 2M cells or more are 5 to 16% faster than on v1.12.0.

## v1.12

- **Breaking:** `δv(L,I)` replaces `δv(D,I)` and `diagonal`, so a domain face zeroed by `BC!` no longer counts as solid where a body crosses it; the projection source is `project_source(I,u,V,L)` ([#395](https://github.com/WaterLily-jl/WaterLily.jl/pull/395)). BiotSavartBCs needs [#41](https://github.com/WaterLily-jl/BiotSavartBCs.jl/pull/41).
- **Load a saved flow onto a new grid**: `load!(sim; scale)` interpolates a JLD2-saved flow or `MeanFlow` onto `scale`× the resolution and/or a larger domain, preserving `sim_time`.
- **Repository tooling** ([#372](https://github.com/WaterLily-jl/WaterLily.jl/pull/372)): a Lint workflow runs pre-commit checks and a link checker, a Downstream workflow runs the tests of LilyPad, BiotSavartBCs, WaterLilyNarrowBand, ParametricBodies and WaterLilyMeshBodies on PRs that change the source. New `AGENTS.md` (instructions for AI coding agents), `AUTHORS.md`, `CITATION.cff` and `.github/CONTRIBUTING.md` with a policy for LLM-assisted contributions. The test dependencies moved to `test/Project.toml`, so `julia --project=test` gives the test environment.
- **Default branch renamed to `main`**: GitHub redirects links to `master` and moved the open PRs. Update a local clone with `git branch -m master main && git fetch origin && git branch -u origin/main main && git remote set-head origin -a`.
- **Faster forward-mode AD on CUDA** ([#408](https://github.com/WaterLily-jl/WaterLily.jl/pull/408)): kernels over `ForwardDiff.Dual`s are compiled fully inlined, through the new `@loop` hook `WaterLily.kernel_backend(backend,T)`, since Julia stops inlining `@fastmath` `Dual` arithmetic beyond 5 partials. A step is about 30 % shorter from 6 partials on and 6 to 13 % shorter below (TGV 128³, laptop GPU).

## v1.11

### Highlights

- **Multithreading on PoCL** ([#365](https://github.com/WaterLily-jl/WaterLily.jl/pull/365)). WaterLily now supports KernelAbstractions 0.10, which runs CPU kernels on [PoCL](https://portablecl.org) threads instead of Julia tasks, compiling them like GPU kernels. KA 0.9 is still supported. Functions used inside kernels (`u0`, `uBC`, body `sdf` and `map`, ...) must now be GPU-compatible on the CPU too.
- **Faster steps.** With KA 0.10 the multithreaded CPU backend is 4 to 17% faster on large grids, and with CUDA.jl 6.5 the GPU is 9 to 26% faster. Small grids can be slower on few threads, where the PoCL launch cost dominates. On Julia 1.13 the kernel launches no longer allocate. The serial SIMD backend is unchanged.
- **Pressure solver control** ([#245](https://github.com/WaterLily-jl/WaterLily.jl/pull/245), [@marinlauber](https://github.com/marinlauber)). `sim_step!(sim; poisson_kwargs=(;tol=1e-4, itmx=10))` sets the tolerance and iteration limit of the pressure solve.
- **Exact pressure operator for large coefficient ratios** ([#375](https://github.com/WaterLily-jl/WaterLily.jl/pull/375), [@TzuYaoHuang](https://github.com/TzuYaoHuang)). `mult` now maps a constant field exactly to zero, so multiphase runs with large density ratios no longer lose volume of the light fluid.
- **AcceleratedKernels.jl reductions on GPUs** [1.11.1] ([#380](https://github.com/WaterLily-jl/WaterLily.jl/pull/380)). [AcceleratedKernels.jl](https://github.com/JuliaGPU/AcceleratedKernels.jl) is now a dependency: on GPUs, `perdot`, `L₂` and the fused residual norms `L₁L∞` are single `AK.mapreduce` reductions.
- **Allocation-free time steps** [1.11.2] ([#277](https://github.com/WaterLily-jl/WaterLily.jl/pull/277), [@TzuYaoHuang](https://github.com/TzuYaoHuang); [#388](https://github.com/WaterLily-jl/WaterLily.jl/pull/388); [#391](https://github.com/WaterLily-jl/WaterLily.jl/pull/391)). `Flow`, `Poisson` and `Simulation` are parametric in their field types, so `mom_step!`, `measure!(sim)` and `sim_step!` no longer allocate on the SIMD backend.

### API changes across the ecosystem

- **KernelAbstractions 0.10** [1.11.0] ([#365](https://github.com/WaterLily-jl/WaterLily.jl/pull/365)): compat is `0.9.1, 0.10.2`. KA 0.10 makes `GPU` an alias of `Backend`, so backend-specific methods should dispatch on `::CPU` and `::Backend`. New internal helpers: `workgroup(backend)` sets the `@loop` workgroup size, and `zeros_on`/`ones_on` allocate on a KA backend.
- **`update!` and CUDA.jl 6.5**: CUDA.jl 6.5 exports an `update!` too, so code with `using WaterLily, CUDA` must call `WaterLily.update!`.
- **Parametric `Simulation`** [1.11.2] ([#391](https://github.com/WaterLily-jl/WaterLily.jl/pull/391)): a field can only be reassigned with a value of the same type, so swapping e.g. a `flow` with a function `uBC` needs `sim = WaterLily.setproperties(sim; flow)`.

**Companion packages**

- All downstream packages have received and update to accomodate for KA 0.10 compatibility as well.
- [1.11.2] LilyPad ([#22](https://github.com/WaterLily-jl/LilyPad.jl/pull/22)) and BiotSavartBCs ([#39](https://github.com/WaterLily-jl/BiotSavartBCs.jl/pull/39), [#40](https://github.com/WaterLily-jl/BiotSavartBCs.jl/pull/40)) keep the wrapped `Flow` and `MultiLevelPoisson` concretely typed.

## v1.10

WaterLily v1.10 is out. It follows v1.9 by only two weeks, so this note covers everything since **v1.8** (June 2026): 42 pull requests from 6 contributors.

### Performance since v1.8

Time per `sim_step!` (mean, ms) and speedup over v1.8.0:

| Case | Backend | v1.8.0 | v1.9 | v1.10 |
|---|---|---|---|---|
| Taylor-Green vortex, 64³ | CPU, 4 threads | 33.5 | 17.7 (1.89×) | **14.4 (2.33×)** |
| Moving cylinder, 0.44 M cells | CPU, 4 threads | 56.5 | 41.8 (1.35×) | **38.9 (1.45×)** |
| Jellyfish, Biot-Savart BCs, 0.13 M cells | CPU, 4 threads | 73.9 | 50.9 (1.45×) | 51.9 (1.42×) |
| Taylor-Green vortex, 128³ | GPU | 43.7 | 36.9 (1.19×) | **30.8 (1.42×)** |
| Moving cylinder, 3.5 M cells | GPU | 82.3 | 75.8 (1.09×) | **69.3 (1.19×)** |
| Jellyfish, Biot-Savart BCs, 1.0 M cells | GPU | 79.2 | 72.5 (1.09×) | **62.8 (1.26×)** |

How these were measured:

- **Hardware:** a Windows laptop with an NVIDIA RTX A2000 8GB Laptop GPU; Julia 1.11.9, Float32.
- **Method:** [WaterLily-Benchmarks](https://github.com/WaterLily-jl/WaterLily-Benchmarks), timing 5 runs of 25 steps from a developed flow (minimum of the run means).
- **Jellyfish:** each WaterLily version runs with the BiotSavartBCs.jl of the same time, so these rows include BiotSavartBCs changes too.
- **Moving bodies in v1.10:** the cylinder and jellyfish use the new `WaterLilyNarrowBand.jl` (see below).
- **v1.9 on GPU:** measured with the v1.9.0 code plus the `mom_project!` GPU fix released in v1.9.1, since v1.9.0 itself doesn't run on GPU.

### Highlights

- **A faster core solver.** Each step now makes fewer passes over memory, because `conv_diff!`, `BDIM!` and `residual!` are fused and vectorized ([#354](https://github.com/WaterLily-jl/WaterLily.jl/pull/354)). The QUICK limiter no longer branches ([#326](https://github.com/WaterLily-jl/WaterLily.jl/pull/326)), which matters on GPUs. Together with the solver changes below, this gives the speedups above.
- **Grid-independent pressure convergence** ([#307](https://github.com/WaterLily-jl/WaterLily.jl/pull/307)). The Poisson solver now stops when both the mean residual (L₁/N) and the maximum residual (L∞) pass `tol`, so convergence no longer depends on grid size. The default `tol` changed from `1e-4` to `2e-3` to match. ⚠️ If you pass `tol` yourself, check the value.
- **Bodies can limit their own work** ([#361](https://github.com/WaterLily-jl/WaterLily.jl/pull/361), [#363](https://github.com/WaterLily-jl/WaterLily.jl/pull/363)). A body can overload `WaterLily.bbox(body, R)` to return the region where it needs measuring. `measure!` and the force and moment integrals then only loop over that region. The default is the whole domain, so nothing changes unless a body opts in.
- **[WaterLilyNarrowBand.jl](https://github.com/WaterLily-jl/WaterLilyNarrowBand.jl)**, a new companion package built on this hook. `NarrowBand(body, dims)` wraps any `AbstractBody` so it is only evaluated in a thin band around its surface, giving the same BDIM fields and forces at a fraction of the measurement cost.
- **Correct pressure for deforming bodies** ([#328](https://github.com/WaterLily-jl/WaterLily.jl/pull/328), [@marinlauber](https://github.com/marinlauber)). The pressure source now excludes the BDIM stretching term from the divergence.
- **More GPUs:** Apple Metal now works ([#327](https://github.com/WaterLily-jl/WaterLily.jl/pull/327), [#329](https://github.com/WaterLily-jl/WaterLily.jl/pull/329), [@timesselens](https://github.com/timesselens)), alongside fixes for AMDGPU ([#348](https://github.com/WaterLily-jl/WaterLily.jl/pull/348)) and CUDA ([#338](https://github.com/WaterLily-jl/WaterLily.jl/pull/338), [@KristianHolme](https://github.com/KristianHolme)). GPU tests now run on every PR, on the JuliaGPU Buildkite cluster ([#342](https://github.com/WaterLily-jl/WaterLily.jl/pull/342)).

### Details

**Solver**

- **Boundary conditions** ([#339](https://github.com/WaterLily-jl/WaterLily.jl/pull/339)): now enforced in `mom_project!`.
- **CFL time step** ([#352](https://github.com/WaterLily-jl/WaterLily.jl/pull/352)): taken from the interior cells only.
- **Red-black Gauss-Seidel** ([#353](https://github.com/WaterLily-jl/WaterLily.jl/pull/353)): smooths the last interior plane for odd grid sizes.
- **`MultiLevelPoisson`** ([#308](https://github.com/WaterLily-jl/WaterLily.jl/pull/308)): no longer allocates on every V-cycle.
- **Kernel launches** ([#330](https://github.com/WaterLily-jl/WaterLily.jl/pull/330), [#345](https://github.com/WaterLily-jl/WaterLily.jl/pull/345), [#346](https://github.com/WaterLily-jl/WaterLily.jl/pull/346)): `@loop` launches are type-stable, boundary loops launch over the faces only, and the SIMD loop uses `@inbounds`.

**Bodies and metrics**

- **`RigidMap(center)`** ([#357](https://github.com/WaterLily-jl/WaterLily.jl/pull/357)): the rotation now defaults to zero.
- **Force and moment integrals** ([#361](https://github.com/WaterLily-jl/WaterLily.jl/pull/361)): these now sum in the element type of the fields.
- **Helicity density** ([#292](https://github.com/WaterLily-jl/WaterLily.jl/pull/292), [@TzuYaoHuang](https://github.com/TzuYaoHuang)): new `WaterLily.helicity(I, u, ω)`.
- **Combined bodies** ([#368](https://github.com/WaterLily-jl/WaterLily.jl/pull/368)): `body.map` returns the shared map of a `SetBody`.

**GPU**

- **Boundary and initial conditions** ([#330](https://github.com/WaterLily-jl/WaterLily.jl/pull/330)): `uBC` and `u0` tuples work on GPU.
- **Metal support** ([#329](https://github.com/WaterLily-jl/WaterLily.jl/pull/329)): `L₂` is backend-generic, and `ke` and `ω_θ` keep the field's element type.

**Flow and I/O**

- **`Flow` constructor** ([#340](https://github.com/WaterLily-jl/WaterLily.jl/pull/340)): new field-wise constructor, so `setproperties(flow; uBC)` swaps boundary conditions without reallocating the fields.
- **`load!`** ([#314](https://github.com/WaterLily-jl/WaterLily.jl/pull/314)): copies host arrays straight into place, with no transient device copy.
- **`interp`** ([#371](https://github.com/WaterLily-jl/WaterLily.jl/pull/371)): vector interpolation is 3-4x faster on GPU, speeding up Pathlines.jl's `Particles`.

**Visualization**

- **`viz!`** ([#334](https://github.com/WaterLily-jl/WaterLily.jl/pull/334)): new `isomesh` keyword for solid 3D isosurfaces.
- **`sim_gif!`** ([#323](https://github.com/WaterLily-jl/WaterLily.jl/pull/323), [@TzuYaoHuang](https://github.com/TzuYaoHuang)): takes the same field and plotting options as `viz!`.
- **Vector export** ([#319](https://github.com/WaterLily-jl/WaterLily.jl/pull/319)): volume plots are rasterized when exporting to SVG and PDF.
- **Pathlines** ([#313](https://github.com/WaterLily-jl/WaterLily.jl/pull/313), [#336](https://github.com/WaterLily-jl/WaterLily.jl/pull/336)): the Pathlines-based interactive `viz!`/`viz_step!` backend now lives in Pathlines.jl.

**Development**

- **Benchmarking PRs** ([#350](https://github.com/WaterLily-jl/WaterLily.jl/pull/350)): any PR can be benchmarked on demand with a `/benchmark` comment.

### API changes across the ecosystem

For developers of packages built on WaterLily. The WaterLily version that introduced each change is in brackets, for setting `[compat]` bounds.

**WaterLily.jl**

- **`mom_project!(a, b, w::Int, t)`** [1.9.1] ([#339](https://github.com/WaterLily-jl/WaterLily.jl/pull/339)): now applies the domain BCs (and `exitBC!` in the predictor) before the pressure solve, and divides the time step by `w` (1 in the predictor, 2 in the corrector). Overrides of `mom_predict!` and `mom_correct!` should no longer call `BC!` or `exitBC!`, and custom `mom_project!` methods need the new signature.
- **Pressure source** [1.9.1] ([#328](https://github.com/WaterLily-jl/WaterLily.jl/pull/328), [#338](https://github.com/WaterLily-jl/WaterLily.jl/pull/338)): `div(I, u) - δv(D, I)*div(I, V)`, where `D = diagonal(pois)` is a plain array, safe to pass into GPU kernels. Custom Poisson solvers that set their own source should match.
- **Poisson convergence** [1.9.0] ([#307](https://github.com/WaterLily-jl/WaterLily.jl/pull/307)): `solver!` defaults to `tol=2e-3` and stops when `L₁(p) < l1n_tol(p, tol)` and `L∞(p) < tol`. Custom solvers can reuse `L₁`, `L∞` and `l1n_tol` to match.
- **`bbox(body, R)`** [1.9.2] ([#361](https://github.com/WaterLily-jl/WaterLily.jl/pull/361)): overload for a custom `AbstractBody` to restrict `measure!` and the force integrals to the region it returns; the default returns `R`. From 1.10, `measure!` also clears the BDIM fields only over that region ([#363](https://github.com/WaterLily-jl/WaterLily.jl/pull/363)).
- **Force and moment integrals** [1.9.2] ([#361](https://github.com/WaterLily-jl/WaterLily.jl/pull/361)): each now also has `(flow, body)` and raw-array methods, e.g. `pressure_force(p, df, body, t)`, and there is a new `total_force_and_moment(x₀, sim)`. The sums run in the fields' element type; the Float64 accumulation of 1.9.0–1.9.1 is gone.
- **`@loop` over faces** [1.9.2] ([#346](https://github.com/WaterLily-jl/WaterLily.jl/pull/346)): `face(R, j)` and `face(dims, i, j, low)` return a face of the domain that `@loop` launches over directly.
- **`BDIM!(a, s=1)`** [1.9.2] ([#354](https://github.com/WaterLily-jl/WaterLily.jl/pull/354)): now divides the result by `s`, fusing in the corrector's averaging. `scale_u!` remains as a helper.
- **`Flow`** [1.9.1] ([#340](https://github.com/WaterLily-jl/WaterLily.jl/pull/340)): a field-wise constructor, so `setproperties` works on a `Flow`.
- **Vorticity** [1.9.2] ([#344](https://github.com/WaterLily-jl/WaterLily.jl/pull/344), [#347](https://github.com/WaterLily-jl/WaterLily.jl/pull/347)): `ω(I, u)` now also works in 2D (as a scalar) and is inlined. `helicity(I, u, ω)` is new [1.9.0] ([#292](https://github.com/WaterLily-jl/WaterLily.jl/pull/292)).
- **`SetBody` map** [1.10.0] ([#368](https://github.com/WaterLily-jl/WaterLily.jl/pull/368)): `body.map` returns the map shared by both parts.
- **EllipsisNotation** [1.10.0] ([#371](https://github.com/WaterLily-jl/WaterLily.jl/pull/371)): no longer a dependency.
- **Visualization** [1.9.0] ([#313](https://github.com/WaterLily-jl/WaterLily.jl/pull/313), [#336](https://github.com/WaterLily-jl/WaterLily.jl/pull/336)): `viz_step!` is exported, and `WaterLily._pathlines_viz_hook` lets a package take over `viz!` rendering, which is how Pathlines.jl plugs in.

**[BiotSavartBCs.jl](https://github.com/WaterLily-jl/BiotSavartBCs.jl)**: first registered releases, v1.0.0 and v1.0.1; requires WaterLily ≥ 1.9.2.

- **Exports:** the public API is `BiotSimulation(...; fmm=true, nonbiotfaces=(), symmetry=(), mem=Array)` and `BiotSavartPoisson`. The lower-level helpers (`MLArray`, `collect_targets`, `flatten_targets`, `fill_ω!`, `biotBC!`, `pflowBC!`) are no longer exported.
- **`symmetry` keyword** ([#20](https://github.com/WaterLily-jl/BiotSavartBCs.jl/pull/20)): marks faces as symmetry planes and includes the image vorticity across them. Needs `fmm=true` and no periodic direction.
- **Periodic in one direction** ([#19](https://github.com/WaterLily-jl/BiotSavartBCs.jl/pull/19)): set through WaterLily's `perdir`.
- **WaterLily alignment:** follows WaterLily's `mom_project!` signature and Poisson criterion, and takes the vorticity from `WaterLily.ω` ([#23](https://github.com/WaterLily-jl/BiotSavartBCs.jl/pull/23)). The kernels are also faster ([#14](https://github.com/WaterLily-jl/BiotSavartBCs.jl/pull/14), [@KristianHolme](https://github.com/KristianHolme)).

**[WaterLilyNarrowBand.jl](https://github.com/WaterLily-jl/WaterLilyNarrowBand.jl)**: new, v0.1.0; works with WaterLily ≥ 1.7, and uses `bbox` when it is available (≥ 1.9.2).

- **`NarrowBand(body, dims; k=4, interior, mem=Array)`:** wraps any `AbstractBody`; `setmap` and `update!` pass through the wrapper.
- **Hooks for body authors:** for bodies without a reliable sign or interior, such as mesh bodies, extend `WaterLilyNarrowBand.outside!(reached, body, t)` and `hasinterior(body)`.

**[LilyPad.jl](https://github.com/WaterLily-jl/LilyPad.jl)**: requires WaterLily ≥ 1.9.1.

- **`mom_project!` changes:** its `mom_predict!` and `mom_correct!` no longer apply BCs ([#3](https://github.com/WaterLily-jl/LilyPad.jl/pull/3)), and it uses the integer `w` ([#2](https://github.com/WaterLily-jl/LilyPad.jl/pull/2)).
- **`LilyFlow`:** carries `Flow`'s λ type parameter ([#1](https://github.com/WaterLily-jl/LilyPad.jl/pull/1)).

**[Pathlines.jl](https://github.com/WaterLily-jl/Pathlines.jl)**: requires WaterLily ≥ 1.9.

- **Rendering API:** now `PathlineCanvas`, `fade!` and `draw!`. `ParticleViz`, `PathViz`, `step!` and `notify!` are removed; `Particles` and `update!` are unchanged.
- **`viz!` backend** ([#3](https://github.com/WaterLily-jl/Pathlines.jl/pull/3)): hosts the pathline backend that used to be a WaterLily extension, so loading Pathlines.jl makes `viz!` render pathlines.

**[WaterLilyMeshBodies.jl](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl)**: no API changes. Fixes the mapping Jacobian in `measure` ([#12](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl/pull/12), [@marinlauber](https://github.com/marinlauber)).

**[ParametricBodies.jl](https://github.com/WaterLily-jl/ParametricBodies.jl)**: no changes since v1.8.

### Thanks

To everyone who contributed since v1.8: [@b-fg](https://github.com/b-fg), [@TzuYaoHuang](https://github.com/TzuYaoHuang), [@KristianHolme](https://github.com/KristianHolme), [@marinlauber](https://github.com/marinlauber), [@timesselens](https://github.com/timesselens) and [@weymouth](https://github.com/weymouth).
