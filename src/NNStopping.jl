"""
```julia
NNStopping(models; opt = Adam(0.1))
NNStopping(models, opt)
```

[Deep Optimal Stopping](https://arxiv.org/pdf/1908.01602.pdf), S Becker, P Cheridito, A Jentzen3, and T Welti.

# Fields
- `m`: collection of Lux neural networks, one for each exercise time.
- `opt`: Optimization.jl / Optimisers.jl optimizer used to train the stopping models.

## Arguments
- `models`: A collection of `Lux` models where each model corresponds to a specific timestep from the timespan (tspan). The overall length should be `length(timesteps) - 1`.
- `opt`: the optimization algorithm to be used to optimize the neural networks. Defaults to `Adam(0.1)`.

## Example
```julia
d = 3 # Number of assets in the stock
r = 0.05 # interest rate
beta = 0.2 # volatility
T = 3 # maturity
u0 = fill(90.0, d) # initial stock value
delta = 0.1 # delta
f(du, u, p, t) = du .= (r - delta) * u # drift
sigma(du, u, p, t) = du .= beta * u # diffusion
tspan = (0.0, T)
N = 9 # discretization parameter
dt = T / (N)
K = 100.00 # strike price

# payoff function
function g(x, t)
    return exp(-r * t) * (max(maximum(x) - K, 0))
end

prob = PIDEProblem(f, sigma, u0, tspan; payoff = g)
models = [Lux.Chain(Lux.Dense(d + 1 => 32, tanh), Lux.BatchNorm(32, tanh), Lux.Dense(32 => 1, sigmoid))
          for i in 1:N]

opt = Adam(0.01)
alg = NNStopping(models, opt)

sol = solve(prob, alg, SRIW1(); dt = dt, trajectories = 1000, maxiters = 1000, verbose = true)
```
"""
struct NNStopping{M, O}
    m::M
    opt::O
end

NNStopping(m; opt = Adam(0.1)) = NNStopping(m, opt)

function _stopping_weighted_payoff(pred, payoffs)
    u_sum = pred[1]
    payout = u_sum * payoffs[2]
    for i in 2:(length(payoffs) - 1)
        res = pred[i] * (1 - u_sum)
        u_sum += res
        payout += res * payoffs[i + 1]
    end
    return payout
end

"""
$(TYPEDSIGNATURES)

Returns a NamedTuple with `payoff` and `stopping_time`

Arguments: 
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
        pdealg::NNStopping,
        sdealg;
        verbose = false,
        maxiters = 300,
        trajectories = 100,
        dt = eltype(prob.tspan)(0),
        ensemblealg = EnsembleThreads(),
        rng = default_rng(),
        adtype = AutoZygote(),
        kwargs...
    )
    g = prob.kwargs[:payoff]

    sde_prob = SDEProblem(prob.μ, prob.σ, prob.x, prob.tspan)
    ensemble_prob = EnsembleProblem(sde_prob)
    sim = solve(
        ensemble_prob,
        sdealg,
        trajectories = trajectories,
        dt = dt,
        adaptive = false,
        saveat = dt
    )

    models = pdealg.m
    opt = pdealg.opt
    tspan = prob.tspan
    ts = tspan[1]:dt:tspan[2]
    N = length(ts) - 1
    T = eltype(prob.x)

    setups = [setup(rng, m_i) for m_i in models]
    ps_tuple = ntuple(i -> _convert_eltype(T, setups[i][1]), length(models))
    st_init = [_convert_eltype(T, setups[i][2]) for i in eachindex(models)]
    mkeys = ntuple(i -> Symbol(:m, i), length(models))
    θ0 = ComponentVector(NamedTuple{mkeys}(ps_tuple))
    st_ref = Ref(st_init)

    G = reduce(hcat, map(u -> map(i -> g(u.u[i], u.t[i]), 1:(N + 1)), sim.u))
    X = Array(sim)
    XG = cat(X, reshape(G, 1, size(G)...), dims = 1)
    XG_slices = eachslice(XG, dims = 2)[2:end]

    function nn_loss(θ)
        st_cur = st_ref[]
        outs = map(eachindex(models)) do i
            apply(models[i], XG_slices[i], getproperty(θ, mkeys[i]), st_cur[i])
        end
        Zygote.ignore() do
            st_ref[] = [o[2] for o in outs]
        end
        preds = reduce(vcat, [o[1] for o in outs])
        un_gs = map(_stopping_weighted_payoff, eachcol(preds), eachcol(G))
        return -1 * mean(un_gs)
    end

    optf = OptimizationFunction((θ, _) -> nn_loss(θ), adtype)
    optprob = OptimizationProblem(optf, θ0)
    cb = function (state, l)
        verbose && @info "Current Epoch : $(state.iter)  Current Loss :$l"
        return false
    end
    res = solve(optprob, opt; maxiters = maxiters, callback = cb, save_best = false)

    st_eval = testmode.(st_ref[])
    final_outs = map(eachindex(models)) do i
        first(apply(models[i], XG_slices[i], getproperty(res.u, mkeys[i]), st_eval[i]))
    end
    final_preds = reduce(vcat, final_outs)
    un_gs = map(eachcol(final_preds), eachcol(G)) do pred, g_
        local u_sum = pred[1]
        uns = map(1:N) do i
            i == 1 && return pred[i]
            res = pred[i] * (1 - u_sum)
            u_sum += res
            return res
        end
        uns
    end

    ns = map(un_gs) do un
        argmax(cumsum(un) + un .>= 1)
    end

    tss = getindex.(Ref(ts), ns .+ 1)
    payoff = mean(map((t, u) -> g(u(t), t), tss, sim.u))
    return (payoff = payoff, stopping_time = tss)
end
