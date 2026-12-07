# called whenever sdealg is not specified.
"""
$(TYPEDSIGNATURES)

Returns a `PIDESolution` object. 

# Arguments: 
- `maxiters`: The number of training epochs. Defaults to `300`
- `trajectories`: The number of trajectories simulated for training. Defaults to `100`

To use [SDE Algorithms](https://diffeq.sciml.ai/stable/solvers/sde_solve/) use [`DeepBSDE`](@ref)
"""
function solve(
        prob::ParabolicPDEProblem,
        alg::DeepBSDE;
        dt,
        abstol = 1.0f-6,
        verbose = false,
        maxiters = 300,
        save_everystep = false,
        trajectories,
        ensemblealg = EnsembleThreads(),
        limits = false,
        trajectories_upper = 1000,
        trajectories_lower = 1000,
        maxiters_limits = 10,
        rng = default_rng(),
        adtype = AutoZygote()
    )
    X0 = prob.x
    T = eltype(X0)
    ts = prob.tspan[1]:dt:prob.tspan[2]
    d = length(X0)
    g, f, μ, σ, p = prob.g, prob.f, prob.μ, prob.σ, prob.p

    #hidden layer
    opt = alg.opt
    u0 = alg.u0
    σᵀ∇u = alg.σᵀ∇u
    ps_u0, st_u0 = setup(rng, u0)
    ps_u0 = _convert_eltype(T, ps_u0)
    st_u0 = _convert_eltype(T, st_u0)
    N_σ = length(σᵀ∇u)
    σ_setups = [setup(rng, σᵀ∇u[i]) for i in 1:N_σ]
    ps_σ = ntuple(i -> _convert_eltype(T, σ_setups[i][1]), N_σ)
    st_σ = [_convert_eltype(T, σ_setups[i][2]) for i in 1:N_σ]
    σ_keys = ntuple(i -> Symbol(:t, i), N_σ)
    θ0 = ComponentVector(u0 = ps_u0, σᵀ∇u = NamedTuple{σ_keys}(ps_σ))

    function sol_fn(θ)
        ps_σ_nt = θ.σᵀ∇u
        return map(1:trajectories) do j
            u = first(apply(u0, X0, θ.u0, st_u0))[1]
            X = X0
            for i in 1:(length(ts) - 1)
                t = ts[i]
                _σᵀ∇u = first(apply(σᵀ∇u[i], X, getproperty(ps_σ_nt, σ_keys[i]), st_σ[i]))
                dW = sqrt(dt) * randn(d)
                u = u - f(X, u, _σᵀ∇u, p, t) * dt + _σᵀ∇u' * dW
                X = X .+ μ(X, p, t) * dt .+ σ(X, p, t) * dW
            end
            X, u
        end
    end

    function loss(θ)
        return mean(sum(abs2, g(X) - u) for (X, u) in sol_fn(θ))
    end

    iters = T[]
    losses = T[]

    optf = OptimizationFunction((θ, _) -> loss(θ), adtype)
    optprob = OptimizationProblem(optf, θ0)
    cb = function (state, l)
        save_everystep && push!(iters, first(apply(u0, X0, state.u.u0, st_u0))[1])
        push!(losses, l)
        verbose && println("Current loss is: $l")
        return l < abstol
    end
    res = solve(optprob, opt; maxiters = maxiters, callback = cb, save_best = false)
    θ_trained = res.u
    u0_trained = StatefulLuxLayer{true}(u0, θ_trained.u0, testmode(st_u0))

    if limits == false
        if save_everystep
            sol = PIDESolution(X0, ts, losses, iters, u0_trained)
        else
            sol = PIDESolution(X0, ts, losses, u0_trained(X0)[1], u0_trained)
        end
        return sol
    else
        A = haskey(prob.kwargs, :A) ? prob.kwargs.A : nothing
        u_domain = prob.x0_sample

        verbose && println("Upper limit")
        sdeProb = SDEProblem(μ, σ, X0, prob.tspan)
        ensembleprob = EnsembleProblem(sdeProb)
        sim = solve(
            ensembleprob,
            EM(),
            ensemblealg,
            dt = dt,
            trajectories = trajectories_upper,
            prob.kwargs...
        )
        function sol_high(θ)
            ps_σ_nt = θ.σᵀ∇u
            return map(sim.u) do u
                xsde = u.u
                U = g(xsde[end])
                _u0 = first(apply(u0, X0, θ.u0, st_u0))[1]
                for i in length(ts):-1:3
                    t = ts[i]
                    _σᵀ∇u = first(apply(σᵀ∇u[i - 1], xsde[i - 1], getproperty(ps_σ_nt, σ_keys[i - 1]), st_σ[i - 1]))
                    dW = sqrt(dt) * randn(d)
                    U = U .+ f(xsde[i - 1], U, _σᵀ∇u, p, t) * dt .- _σᵀ∇u' * dW
                end
                U
            end
        end

        loss_(θ, _) = sum(sol_high(θ)) / trajectories_upper

        optf_lim = OptimizationFunction(loss_, adtype)
        optprob_lim = OptimizationProblem(optf_lim, θ_trained)
        res_lim = solve(
            optprob_lim, Adam(0.01);
            maxiters = maxiters_limits,
            callback = (state, l) -> begin
                verbose && println("Current loss is: $l")
                l < abstol
            end,
            save_best = false
        )
        u_high = res_lim.objective

        verbose && println("Lower limit")
        # Function to precalculate the f values over the domain
        function give_f_matrix(X, urange, σᵀ∇u_val, p, t)
            return map(urange) do u
                f(X, u, σᵀ∇u_val, p, t)
            end
        end

        #The Legendre transform that uses the precalculated f values.
        function legendre_transform(f_matrix, a, urange)
            le = a .* (collect(urange)) .- f_matrix
            return maximum(le)
        end

        st_u0_eval = testmode(st_u0)
        st_σ_eval = testmode.(st_σ)
        function sol_low()
            ps_σ_nt = θ_trained.σᵀ∇u
            return map(1:trajectories_lower) do j
                u = first(apply(u0, X0, θ_trained.u0, st_u0_eval))[1]
                X = X0
                I = zero(eltype(u))
                Q = zero(eltype(u))
                for i in 1:(length(ts) - 1)
                    t = ts[i]
                    _σᵀ∇u = first(apply(σᵀ∇u[i], X, getproperty(ps_σ_nt, σ_keys[i]), st_σ_eval[i]))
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
            sol = PIDESolution(X0, ts, losses, iters, u0_trained(X0)[1], (u_low, u_high))
        else
            sol = PIDESolution(X0, ts, losses, u0_trained(X0)[1], u0_trained, (u_low, u_high))
        end
        return sol
    end
end #pde_solve
