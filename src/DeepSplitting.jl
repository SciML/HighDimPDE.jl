"""
    DeepSplitting(nn; K = 1, opt = Adam(0.01), λs = nothing, mc_sample = NoSampling())

Deep splitting algorithm.

# Fields
- `nn`: Lux neural-network approximation for one splitting step.
- `K`: number of Monte Carlo samples used for the nonlocal contribution.
- `opt`: Optimization.jl / Optimisers.jl optimizer used for each training phase.
- `λs`: optional learning rates applied in sequence; `nothing` retains the optimizer rule's rate.
- `mc_sample!`: Monte Carlo sampling strategy for the nonlocal term.

# Arguments
* `nn`: a [Lux.Chain](https://lux.csail.mit.edu/stable/api/Lux/layers#Lux.Chain) or any `LuxCore.AbstractLuxLayer`.
* `K`: the number of Monte Carlo integrations.
* `opt`: optimizer to be used. By default, `Adam(0.01)`.
* `λs`: the learning rates, used sequentially. Defaults to a single value taken from `opt`.
* `mc_sample::MCSampling` : sampling method for Monte Carlo integrations of the non-local term. Can be `UniformSampling(a,b)`, `NormalSampling(σ_sampling, shifted)`, or `NoSampling` (by default).

# Examples
```julia
d = 10 # size of the sample
hls = d + 50 # hidden layer size

# Neural network used by the scheme
nn = Lux.Chain(Lux.Dense(d => hls, tanh),
    Lux.Dense(hls => hls, tanh), Lux.Dense(hls => 1, x -> x^2))

alg = DeepSplitting(nn; K = 10, opt = OptimizationOptimisers.Adam(), λs = [5e-3, 1e-3],
    mc_sample = UniformSampling(zeros(d), ones(d)))
```
"""
struct DeepSplitting{NN, F, O, L, MCS} <: HighDimPDEAlgorithm
    nn::NN
    K::F
    opt::O
    λs::L
    mc_sample!::MCS # Monte Carlo sample
end

function DeepSplitting(
        nn;
        K = 1,
        opt = Adam(0.01),
        λs = nothing,
        mc_sample = NoSampling()
    )
    return DeepSplitting(nn, K, opt, λs, mc_sample)
end

"""
$(TYPEDSIGNATURES)

Returns a `PIDESolution` object.

# Arguments
- `maxiters`: number of iterations per time step. Can be a tuple, where `maxiters[1]` is used for the training of the neural network used in the first time step (which can be long) and `maxiters[2]` is used for the rest of the time steps.
- `batch_size` : the batch size.
- `abstol` : threshold for the objective function under which the training is stopped.
- `verbose` : print training information.
- `verbose_rate` : rate for printing training information (every `verbose_rate` iterations).
- `use_cuda` : set to `true` to use CUDA.
- `cuda_device` : integer, to set the CUDA device used in the training, if `use_cuda == true`.
"""
function solve(
        prob::Union{PIDEProblem, ParabolicPDEProblem},
        alg::DeepSplitting,
        dt;
        batch_size = 1,
        abstol = 1.0f-6,
        verbose = false,
        maxiters = 300,
        use_cuda = false,
        cuda_device = nothing,
        verbose_rate = 100,
        rng = default_rng(),
        adtype = AutoZygote()
    )
    cdev = cpu_device()
    if use_cuda
        if CUDACore.functional()
            @info "Training on CUDA GPU"
            GPUArraysCore.allowscalar(false)
            !isnothing(cuda_device) ? CUDA.device!(cuda_device) : nothing
            _device = gpu_device()
        else
            error("CUDA not functional, deactivate `use_cuda` and retry")
        end
    else
        @info "Training on CPU"
        _device = cdev
    end

    ## unbin stuff
    neumann_bc = prob.neumann_bc |> _device
    x0 = prob.x |> _device
    mc_sample! = alg.mc_sample! |> _device
    x0_sample! = prob.x0_sample |> _device

    d = size(x0, 1)
    K = alg.K
    opt = alg.opt
    λs = alg.λs
    g, μ, σ, p = prob.g, prob.μ, prob.σ, prob.p

    f = if isa(prob, ParabolicPDEProblem)
        (y, z, v_y, v_z, ∇v_y, ∇v_z, p, t) -> prob.f(y, v_y, ∇v_y, p, t)
    else
        prob.f
    end
    T = eltype(x0)

    # neural network model
    nn = alg.nn
    vi = g
    ps, st = setup(rng, nn)
    ps = _convert_eltype(T, ps)
    st = _convert_eltype(T, st)
    θ = ComponentVector(ps) |> _device
    st_ref = Ref(st |> _device)

    dt = convert(T, dt)
    ts = prob.tspan[1]:(dt - eps(T)):prob.tspan[2]
    N = length(ts) - 1

    usol = [g(x0 |> cdev)[]]
    nns = Any[g]
    losses = [Vector{eltype(prob.x)}() for net in 1:(N + 1)]

    # allocating
    x0_batch = repeat(x0, 1, batch_size)
    y1 = similar(x0_batch)
    y0 = similar(y1)
    z = similar(x0, d, batch_size, K) # for MC non local integration

    # checking element types
    eltype(mc_sample!) == T || !_integrate(mc_sample!) ? nothing :
        error("Element type of `mc_sample` not the same as element type of `x`")

    # TODO: for now hardcoded because of a bug in Zygote differentiation rules for adjoints
    ∇vi(x) = [zero(T)]

    function loss(θ_, y0, target)
        y_pred, st_new = apply(nn, y0, θ_, st_ref[])
        Zygote.ignore() do
            st_ref[] = st_new
        end
        u = y_pred - target
        return sum(u .^ 2) / batch_size
    end

    # calculating SDE trajectories
    function sde_loop!(y0, y1, dWall)
        randn!(dWall) # points normally distributed for brownian motion
        x0_sample!(y1) # points for initial conditions
        for i in 1:size(dWall, 3)
            t = ts[N + 1 - i]
            dW = @view dWall[:, :, i]
            y0 .= y1
            y1 .= y0 .+ μ(y0, p, t) .* dt .+ σ(y0, p, t) .* sqrt(dt) .* dW
            if !isnothing(neumann_bc)
                y1 .= _reflect(y0, y1, neumann_bc[1], neumann_bc[2])
            end
        end
        return
    end

    for net in 1:N
        # preallocate dWall
        dWall = similar(x0, d, batch_size, N + 1 - net) # for SDE

        verbose && println("Step $(net) / $(N) ")
        t = ts[net]
        # first of maxiters used for first nn, second used for the other nn
        _maxiters = length(maxiters) > 1 ? maxiters[min(net, 2)] : maxiters[]

        for λ in (isnothing(λs) ? (nothing,) : λs)
            _opt = (!isnothing(λ) && opt isa AbstractRule) ? adjust(opt, λ) : opt
            verbose && println("Training started with ", typeof(_opt), " and λ :", λ)
            optf = let vi_cur = vi, dWall = dWall, t = t
                OptimizationFunction(adtype) do θ_, _
                    target = Zygote.ignore() do
                        y1 .= x0_batch
                        sde_loop!(y0, y1, dWall)
                        if _integrate(mc_sample!)
                            mc_sample!(z, y1)
                        end
                        _int = reshape(
                            sum(
                                f(y1, z, vi_cur(y1), vi_cur(z), ∇vi(y1), ∇vi(z), p, t),
                                dims = 3
                            ),
                            1, :
                        )
                        return vi_cur(y1) + dt * _int / K
                    end
                    return loss(θ_, y0, target)
                end
            end
            cb = function (state, l)
                stop = false
                if state.iter % verbose_rate == 1
                    verbose && println("Current loss is: $l")
                    push!(losses[net], l)
                    if l < abstol
                        stop = true
                    end
                end
                if state.iter == _maxiters
                    push!(losses[net + 1], l)
                    verbose && println("Final loss for step $(net) / $(N) is: $l")
                end
                return stop
            end
            optprob = OptimizationProblem(optf, θ)
            res = solve(optprob, _opt; maxiters = _maxiters, callback = cb, save_best = false)
            θ = res.u
        end
        θ_prev = deepcopy(θ)
        st_prev = testmode(st_ref[])
        vi = x -> first(apply(nn, x, θ_prev, st_prev))
        trained_layer = StatefulLuxLayer{true}(nn, θ_prev, st_prev)
        push!(usol, cdev(vi(reshape(x0, d, 1)))[])
        push!(nns, cdev(trained_layer))
    end

    # return
    sol = PIDESolution(x0, ts, losses, usol, nns)
    return sol
end
