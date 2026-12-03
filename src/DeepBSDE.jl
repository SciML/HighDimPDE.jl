"""
```julia
DeepBSDE(u0, σᵀ∇u; opt = Adam(0.1))
```

[DeepBSDE algorithm](https://arxiv.org/abs/1707.02568), from J. Han, A. Jentzen and Weinan E. 

# Fields
- `u0`: Lux neural network approximating the initial value of the backward SDE.
- `σᵀ∇u`: Lux neural network approximating the diffusion-weighted solution gradient.
- `opt`: Optimization.jl / Optimisers.jl optimizer used to train both networks.

## Arguments
- `u0`: a Lux.jl `Chain` (or `AbstractLuxLayer`) with a d-dimensional input and a 1-dimensional output for the solution guess.
- `σᵀ∇u`: a Lux.jl `Chain` (or `AbstractLuxLayer`) for the BSDE gradient guess.
- `opt`: the optimization algorithm to be used to optimize the neural networks. Defaults to `Adam(0.1)`.

## Example
Black-Scholes-Barenblatt equation

```julia
d = 30 # number of dimensions
x0 = repeat([1.0f0, 0.5f0], div(d, 2))
tspan = (0.0f0, 1.0f0)
dt = 0.2f0
m = 30 # number of trajectories (batch size)

r = 0.05f0
sigma = 0.4f0
f(X, u, σᵀ∇u, p, t) = r * (sum(σᵀ∇u) / sigma - u)
g(X) = sum(X .^ 2)
μ_f(X, p, t) = zero(X) #Vector d x 1
σ_f(X, p, t) = Diagonal(sigma * X) #Matrix d x d
prob = ParabolicPDEProblem(μ_f, σ_f, x0, tspan; g, f)

hls = 10 + d #hidden layer size
opt = OptimizationOptimisers.Adam(0.01)
u0 = Lux.Chain(Lux.Dense(d => hls, tanh), Lux.Dense(hls => hls, tanh), Lux.Dense(hls => 1))
σᵀ∇u = Lux.Chain(Lux.Dense(d + 1 => hls, relu), Lux.Dense(hls => hls, relu),
    Lux.Dense(hls => hls, relu), Lux.Dense(hls => d))
pdealg = DeepBSDE(u0, σᵀ∇u; opt = opt)

solve(prob,
    pdealg,
    EM();
    verbose = true,
    maxiters = 150,
    trajectories = m,
    dt = dt,
    pabstol = 1f-6)
```
"""
struct DeepBSDE{C1, C2, O} <: HighDimPDEAlgorithm
    u0::C1
    σᵀ∇u::C2
    opt::O
end

DeepBSDE(u0, σᵀ∇u; opt = Adam(0.1)) = DeepBSDE(u0, σᵀ∇u, opt)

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
- `limits`: if `true`, upper and lower limits will be calculated, based on 
    [Deep Primal-Dual algorithm for BSDEs](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3071506).
- `maxiters`: The number of training epochs. Defaults to `300`
- `trajectories`: The number of trajectories simulated for training. Defaults to `100`
- Extra keyword arguments passed to `solve` will be further passed to the SDE solver.
"""
function solve(
        prob::ParabolicPDEProblem,
        pdealg::DeepBSDE,
        sdealg;
        verbose = false,
        maxiters = 300,
        trajectories = 100,
        dt = eltype(prob.tspan)(0),
        pabstol = 1.0f-6,
        save_everystep = false,
        limits = false,
        ensemblealg = EnsembleThreads(),
        trajectories_upper = 1000,
        trajectories_lower = 1000,
        maxiters_limits = 10,
        rng = default_rng(),
        adtype = AutoZygote(),
        kwargs...
    )
    x0 = prob.x
    T = eltype(x0)
    tspan = prob.tspan
    d = length(x0)
    g, f, μ, σ = prob.g, prob.f, prob.μ, prob.σ
    p = prob.p isa AbstractArray ? prob.p : T[]
    A = haskey(kwargs, :A) ? prob.A : nothing
    u_domain = prob.x0_sample

    #hidden layer
    opt = pdealg.opt
    u0 = pdealg.u0
    σᵀ∇u = pdealg.σᵀ∇u
    ps_u0, st_u0 = setup(rng, u0)
    ps_u0 = _convert_eltype(T, ps_u0)
    st_u0 = _convert_eltype(T, st_u0)
    ps_σ, st_σ = setup(rng, σᵀ∇u)
    ps_σ = _convert_eltype(T, ps_σ)
    st_σ = _convert_eltype(T, st_σ)

    θ0 = ComponentVector(u0 = ps_u0, σᵀ∇u = ps_σ, p = p)
    ax = getaxes(θ0)
    p3 = collect(θ0)

    re1 = p -> ComponentArray(p, ax).u0
    re2 = p -> ComponentArray(p, ax).σᵀ∇u
    re3 = p -> ComponentArray(p, ax).p

    function F(h, p, t)
        u = h[end]
        X = h[1:(end - 1)]
        t_ = eltype(X)(t)
        _σᵀ∇u = first(apply(σᵀ∇u, [X; t_], re2(p), st_σ))'
        _p = re3(p)
        _f = -f(X, u, _σᵀ∇u, _p, t_)
        return vcat(μ(X, _p, t), [_f])
    end

    function G(h, p, t)
        X = h[1:(end - 1)]
        _p = re3(p)
        t_ = eltype(X)(t)
        _σᵀ∇u = first(apply(σᵀ∇u, [X; t_], re2(p), st_σ))'
        return vcat(σ(X, _p, t), _σᵀ∇u)
    end

    # used for AD
    function F(h::Tracker.TrackedArray, p, t)
        u = h[end]
        X = h[1:(end - 1)].data
        t_ = eltype(X)(t)
        _σᵀ∇u = first(apply(σᵀ∇u, [X; t_], re2(p), st_σ))' |> collect
        _f = -f(X, u.data, _σᵀ∇u, re3(p), t_)
        return Tracker.TrackedArray(vcat(μ(X, p, t), [_f]))
    end

    function G(h::Tracker.TrackedArray, p, t)
        X = h[1:(end - 1)].data
        t_ = eltype(X)(t)
        _σᵀ∇u = first(apply(σᵀ∇u, [X; t_], re2(p), st_σ))' |> collect
        return Tracker.TrackedArray(vcat(σ(X, re3(p), t), _σᵀ∇u))
    end

    noise = zeros(T, d + 1, d)
    sde_prob = SDEProblem{false}(F, G, [x0; zero(T)], tspan, p3, noise_rate_prototype = noise)

    function neural_sde(init_cond, p)
        sde_prob = remake(sde_prob, u0 = init_cond)
        ensemble_prob = EnsembleProblem(sde_prob)
        sol = solve(
            ensemble_prob, sdealg, EnsembleSerial();
            u0 = init_cond, trajectories = trajectories, dt = dt, p = p,
            sensealg = SciMLSensitivity.TrackerAdjoint(),
            save_everystep = false,
            kwargs...
        )
        # Materialize the EnsembleSolution as a plain 3D `Array{T, 3}`
        # before slicing. Under RecursiveArrayTools v4, EnsembleSolution
        # subclasses AbstractArray, and Zygote's pullback through `sol.u`
        # collapses the cotangent to a scalar, which then breaks
        # `SciMLSensitivity.tracker_adjoint_backpass` at the
        # `eltype(ybar) <: Number && u0 isa Array` branch
        # (concrete_solve.jl:2099). Going through `Array(sol)` keeps the
        # cotangent as a 3-D `Array` end-to-end.
        arr = Array(sol)
        return [arr[:, end, i] for i in axes(arr, 3)]
    end

    function predict_n_sde(p)
        _u0, st_new = apply(u0, x0, re1(p), st_u0)
        Zygote.ignore() do
            st_u0 = st_new
        end
        init_cond = [x0; _u0]
        return neural_sde(init_cond, p)
    end

    function loss_n_sde(p)
        preds = predict_n_sde(p)
        return mean(sum(abs2, g(pred[1:(end - 1)]) - pred[end]) for pred in preds)
    end

    iters = T[]
    losses = T[]
    verbose && println("DeepBSDE")
    optf = OptimizationFunction((θ, _) -> loss_n_sde(θ), adtype)
    optprob = OptimizationProblem(optf, p3)
    cb = function (state, l)
        save_everystep && push!(iters, first(apply(u0, x0, re1(state.u), st_u0))[1])
        push!(losses, l)
        verbose && println("Current loss is: $l")
        return l < pabstol
    end
    res = solve(optprob, opt; maxiters = maxiters, callback = cb, save_best = false)
    p3 = res.u
    u0_trained = StatefulLuxLayer{true}(u0, re1(p3), testmode(st_u0))

    if !limits
        # Returning iters or simply u0(x0) and the trained neural network approximation u0
        if save_everystep
            sol = PIDESolution(x0, tspan[1]:dt:tspan[2], losses, iters, u0_trained)
        else
            sol = PIDESolution(x0, tspan[1]:dt:tspan[2], losses, u0_trained(x0)[1], u0_trained)
        end
        return sol
    else
        verbose && println("Upper limit")
        if iszero(dt) == true
            error("dt choice is required for upper and lower bound calculation ")
        end
        sdeProb = SDEProblem(μ, σ, x0, tspan, noise_rate_prototype = zeros(T, d, d))
        output_func(sol, ctx) = (sol.u[end], false)
        ensembleprob = EnsembleProblem(sdeProb, output_func = output_func)
        sim_f = solve(
            ensembleprob,
            sdealg,
            ensemblealg,
            dt = dt,
            trajectories = trajectories_upper
        )
        Xn = reduce(vcat, sim_f.u)
        Un = collect(g(X) for X in Xn)

        tspan_rev = (tspan[2], tspan[1])
        sdeProb2 = SDEProblem(
            F,
            G,
            [Xn[1]; Un[1]],
            tspan_rev,
            p3,
            noise_rate_prototype = noise
        )
        function prob_func(prob, ctx)
            i = ctx.sim_id
            return SDEProblem(
                prob.f,
                prob.g,
                [Xn[i]; Un[i]],
                prob.tspan,
                prob.p,
                noise_rate_prototype = prob.noise_rate_prototype
            )
        end

        ensembleprob2 = EnsembleProblem(
            sdeProb2,
            prob_func = prob_func,
            output_func = output_func
        )
        sim = solve(
            ensembleprob2,
            sdealg,
            ensemblealg,
            dt = dt,
            trajectories = trajectories_upper,
            output_func = output_func,
            save_everystep = false,
            sensealg = SciMLSensitivity.TrackerAdjoint()
        )

        θ_lim0 = ComponentVector(u0 = re1(p3), σᵀ∇u = re2(p3))

        function sol_high(θ_)
            return map(sim.u) do u
                u[2]
            end
        end

        loss_(θ_, _) = sum(sol_high(θ_)) / trajectories_upper

        optf_upper = OptimizationFunction(loss_, adtype)
        optprob_upper = OptimizationProblem(optf_upper, θ_lim0)
        res_upper = solve(
            optprob_upper, Adam(0.01);
            maxiters = maxiters_limits,
            callback = (state, l) -> begin
                println("Current loss is: $l")
                l < 1.0e-6
            end,
            save_best = false
        )
        u_high = res_upper.objective

        verbose && println("Lower limit")
        # Function to precalculate the f values over the domain
        function give_f_matrix(X, urange, σᵀ∇u_val, p, t)
            return map(urange.urange) do u
                f(X, u, σᵀ∇u_val, p, t)
            end
        end

        #The Legendre transform that uses the precalculated f values.
        function legendre_transform(f_matrix, a, urange)
            le = a .* (collect(urange.urange)) .- f_matrix
            return maximum(le)
        end

        # lowe
        ts = tspan[1]:dt:tspan[2]
        st_u0_eval = testmode(st_u0)
        st_σ_eval = testmode(st_σ)
        function sol_low()
            return map(1:trajectories_lower) do j
                u = first(apply(u0, x0, re1(p3), st_u0_eval))[1]
                X = x0
                I = zero(eltype(u))
                Q = zero(eltype(u))
                for i in 1:(length(ts) - 1)
                    t = ts[i]
                    _σᵀ∇u = first(apply(σᵀ∇u, [X; zero(T)], re2(p3), st_σ_eval))
                    dW = sqrt(dt) * randn(d)
                    u = u - f(X, u, _σᵀ∇u, p, t) * dt + _σᵀ∇u' * dW
                    X = X .+ μ(X, p, t) * dt .+ σ(X, p, t) * dW
                    f_matrix = give_f_matrix(X, u_domain, _σᵀ∇u, p, ts[i])
                    a_ = A[
                        findmax(
                            collect(A) .* u .-
                                collect(
                                legendre_transform(f_matrix, a, u_domain)
                                    for a in A
                            )
                        )[2],
                    ]
                    I = I + a_ * dt
                    Q = Q + exp(I) * legendre_transform(f_matrix, a_, u_domain)
                end
                I, Q, X
            end
        end
        u_low = sum(exp(I) * g(X) - Q for (I, Q, X) in sol_low()) / (trajectories_lower)
        if save_everystep
            sol = PIDESolution(
                x0,
                tspan[1]:dt:tspan[2],
                losses,
                iters,
                u0_trained,
                (u_low, u_high)
            )
        else
            sol = PIDESolution(
                x0,
                tspan[1]:dt:tspan[2],
                losses,
                u0_trained(x0)[1],
                u0_trained,
                (u_low, u_high)
            )
        end
        return sol
    end
end #pde_solve_ns
