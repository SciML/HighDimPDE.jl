"""
Algorithm for solving Kolmogorov Equations.

# Fields
- `chain`: Lux neural network trained to approximate the terminal-value expectation.
- `opt`: Optimization.jl / Optimisers.jl optimizer used to train `chain`.

 # Arguments
- `chain`: Lux neural network with a d-dimensional output.
- `opt`: optimizer used to train the neural network.

# Examples
```julia
alg = NNKolmogorov(Lux.Chain(Lux.Dense(2 => 1)))
```

[1]Beck, Christian, et al. "Solving stochastic differential equations and Kolmogorov equations by means of deep learning." arXiv preprint arXiv:1806.00421 (2018).
"""
struct NNKolmogorov{C, O} <: HighDimPDEAlgorithm
    chain::C
    opt::O
end
NNKolmogorov(chain; opt = Adam(0.1)) = NNKolmogorov(chain, opt)

"""
$(TYPEDSIGNATURES)

Returns a `PIDESolution` object.

# Arguments

- `sdealg`: a SDE solver from [DifferentialEquations.jl](https://diffeq.sciml.ai/stable/solvers/sde_solve/). 
    If not provided, the plain vanilla [DeepBSDE](https://arxiv.org/abs/1707.02568) method will be applied.
    If provided, the SDE associated with the PDE problem will be solved relying on 
    methods from DifferentialEquations.jl, using [Ensemble solves](https://diffeq.sciml.ai/stable/features/ensemble/) 
    via `sdealg`. Check the available `sdealg` on the 
    [DifferentialEquations.jl doc](https://diffeq.sciml.ai/stable/solvers/sde_solve/).
- `maxiters`: The number of training epochs. Defaults to `300`
- `trajectories`: The number of trajectories simulated for training. Defaults to `100`
- Extra keyword arguments passed to `solve` will be further passed to the SDE solver.
"""
function solve(
        prob::ParabolicPDEProblem,
        pdealg::HighDimPDE.NNKolmogorov,
        sdealg;
        ensemblealg = EnsembleThreads(),
        abstol = 1.0f-6,
        verbose = false,
        maxiters = 300,
        trajectories = 1000,
        save_everystep = false,
        use_gpu = false,
        dt,
        dx,
        rng = default_rng(),
        adtype = AutoZygote(),
        kwargs...
    )
    tspan = prob.tspan
    sigma = prob.σ
    μ = prob.μ

    noise_rate_prototype = get(prob.kwargs, :noise_rate_prototype, nothing)
    phi = prob.g

    xspan = prob.kwargs.xspan

    xspans = isa(xspan, Tuple) ? [xspan] : xspan

    d = length(xspans)
    ts = tspan[1]:dt:tspan[2]
    xs = map(xspans) do xspan
        xspan[1]:dx:xspan[2]
    end
    N = size(ts)
    T = tspan[2]

    #hidden layer
    chain = pdealg.chain
    opt = pdealg.opt
    xi = mapreduce(x -> rand(x, 1, trajectories), vcat, xs)
    #Finding Solution to the SDE having initial condition xi. Y = Phi(S(X , T))
    sdeproblem = SDEProblem(
        μ,
        sigma,
        xi[:, 1],
        tspan,
        noise_rate_prototype = noise_rate_prototype
    )

    function prob_func(prob, ctx)
        return SDEProblem(
            prob.f,
            xi[:, ctx.sim_id],
            prob.tspan,
            noise_rate_prototype = prob.noise_rate_prototype
        )
    end
    output_func(sol, ctx) = (sol.u[end], false)
    ensembleprob = EnsembleProblem(
        sdeproblem,
        prob_func = prob_func,
        output_func = output_func
    )
    sim = solve(
        ensembleprob,
        sdealg,
        ensemblealg,
        dt = dt,
        trajectories = trajectories,
        adaptive = false
    )

    x_sde = Array(sim)

    y = reduce(hcat, phi.(eachcol(x_sde)))

    cdev = cpu_device()
    dev = use_gpu ? gpu_device() : cdev
    Tel = eltype(xi)
    ps, st = setup(rng, chain)
    ps = _convert_eltype(Tel, ps)
    st = _convert_eltype(Tel, st)
    θ0 = ComponentVector(ps) |> dev
    st_ref = Ref(st |> dev)

    y = dev(y)
    xi = dev(xi)

    losses = AbstractFloat[]

    optf = OptimizationFunction(adtype) do θ, _
        ŷ, st_new = apply(chain, xi, θ, st_ref[])
        Zygote.ignore() do
            st_ref[] = st_new
        end
        return _mse(ŷ, y)
    end
    optprob = OptimizationProblem(optf, θ0)
    cb = function (state, l)
        push!(losses, l)
        verbose && @info "Current Epoch: $(state.iter) Current Loss: $l"
        return l < abstol
    end
    res = solve(optprob, opt; maxiters = maxiters, callback = cb, save_best = false)

    trained = StatefulLuxLayer{true}(chain, res.u, testmode(st_ref[]))
    chainout = trained(xi)
    return PIDESolution(xi, ts, losses, chainout, trained, nothing)
end
