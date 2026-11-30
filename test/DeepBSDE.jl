using Flux, GalacticFlux, Zygote
using StochasticDiffEq
using LinearAlgebra, Statistics
println("DeepBSDE_tests")
using Test, HighDimPDE

using Random

function within_reference_error(u, reference; rtol = 0.0, atol = 1.0e-6)
    return abs(u - reference) <= max(atol, rtol * abs(reference))
end

@testset "DeepBSDE reference error controls" begin
    @test !within_reference_error(1.0e6, 1.0; rtol = 1.0)
    @test !within_reference_error(-1.0e6, 1.0; rtol = 2.0)
    @test within_reference_error(1.0, 1.0)
    @test within_reference_error(5.0e-7, 0.0)
    @test !within_reference_error(2.0e-6, 0.0)
end

@testset "DeepBSDE - deterministic constant driver" begin
    x0 = Float32[0]
    tspan = (0.25f0, 1.0f0)
    dt = 0.25f0
    g(x) = 1.0f0
    f(x, u, z, p, t) = 2.0f0
    drift(x, p, t) = zero(x)
    diffusion(x, p, t) = zeros(Float32, 1, 1)
    prob = TerminalPDEProblem(g, f, drift, diffusion, x0, tspan)

    u0 = Chain(Dense(zeros(Float32, 1, 1), Float32[2.5]))
    z = Chain(Dense(zeros(Float32, 1, 2), zeros(Float32, 1)))
    alg = DeepBSDE(u0, z; opt = Flux.Descent(0.0f0))
    sol = solve(prob, alg, EM(); dt = dt, trajectories = 1, maxiters = 1)
    @test sol.us == 2.5f0
    @test only(sol.losses) == 0.0f0
end

@testset "DeepBSDE - deterministic optimizer update" begin
    x0 = Float32[1]
    tspan = (0.0f0, 0.25f0)
    dt = 0.25f0
    g(x) = 3.0f0
    f(x, u, z, p, t) = -4.0f0 * only(x) * only(z)
    drift(x, p, t) = Float32[-8]
    diffusion(x, p, t) = zeros(Float32, 1, 1)
    prob = TerminalPDEProblem(g, f, drift, diffusion, x0, tspan)

    # Euler–Heun evaluates z = w*x at x = 1 and x = -1, so its
    # diffusion average is zero and the driver is -4w at both stages.
    # The loss is (b + w - 3)^2. From (1.5, 0.5), one step gives (2, 1).
    @testset "optimizer update with $(typeof(ensemble))" for ensemble in (EnsembleSerial(), EnsembleThreads())
        if ensemble isa EnsembleThreads && Threads.nthreads() < 2
            @info "The threaded optimizer check requires at least two Julia threads"
            @test_skip Threads.nthreads() >= 2
        else
            initial = Chain(zero, Dense(zeros(Float32, 1, 1), Float32[1.5]))
            hedge = Chain(x_t -> x_t[1:1], Dense(reshape(Float32[0.5], 1, 1), false))
            trainable = DeepBSDE(initial, hedge; opt = Flux.Descent(0.25f0))
            trained = solve(prob, trainable, EulerHeun(); dt = dt, trajectories = 4, maxiters = 1, ensemblealg = ensemble)
            @test trained.us == 2.0f0
            # The legacy ensemble training path drops the hedge gradient.
            @test_broken only(trained.losses) == 0.0f0
        end
    end
end

@testset "DeepBSDE - Black-Scholes equation with an affine payoff" begin
    x0 = Float32[1, 0.5]
    tspan = (0.0f0, 0.25f0)
    dt = 0.25f0
    r = 0.25f0
    sigma = 0.5f0
    g(x) = sum(x) + 17.0f0
    f(x, u, z, p, t) = r * (sum(z) / sigma - u)
    drift(x, p, t) = zero(x)
    identity_matrix = Matrix{Float32}(I, 2, 2)
    diffusion(x, p, t) = sigma * (identity_matrix .* x)
    u_analytical(x, t) = sum(x) + 17.0f0 * exp(-r * (tspan[2] - t))
    prob = TerminalPDEProblem(g, f, drift, diffusion, x0, tspan)

    # The EM step advances the hedge and the stock by the same increment.
    u0 = Chain(Dense(ones(Float32, 1, 2), Float32[16]))
    z = Chain(Dense(hcat(sigma * identity_matrix, zeros(Float32, 2)), false))
    alg = DeepBSDE(u0, z; opt = Flux.Descent(0.0f0))
    sol = solve(prob, alg, EM(); dt = dt, trajectories = 4, maxiters = 1, ensemblealg = EnsembleSerial())

    reference = u_analytical(x0, tspan[1])
    euler_value = sum(x0) + 17.0f0 / (1 + r * dt)
    roundoff = 8eps(g(x0))
    @test within_reference_error(sol.us, reference; atol = abs(euler_value - reference) + roundoff)
    @test only(sol.losses) <= roundoff^2
end

@testset "DeepBSDE - Black-Scholes equation with default risk" begin
    x0 = Float32[100]
    tspan = (0.0f0, 0.25f0)
    dt = 0.25f0
    r = 0.125f0
    sigma = 0.25f0
    recovery = 0.5f0
    intensity(u) = 0.0625f0 + 0.1875f0 * clamp((70.0f0 - u) / 20.0f0, 0.0f0, 1.0f0)
    g(x) = 34.0f0
    f(x, u, z, p, t) = r * sum(z) / sigma - (r + (1 - recovery) * intensity(u)) * u
    drift(x, p, t) = zero(x)
    diffusion(x, p, t) = reshape(sigma * x, 1, 1)
    u_analytical(x, t) = 34.0f0 * exp(-0.25f0 * (tspan[2] - t))
    prob = TerminalPDEProblem(g, f, drift, diffusion, x0, tspan)

    # The solution stays below 50, where the total discount rate is 0.25.
    u0 = Chain(Dense(zeros(Float32, 1, 1), Float32[32]))
    z = Chain(Dense(zeros(Float32, 1, 2), false))
    alg = DeepBSDE(u0, z; opt = Flux.Descent(0.0f0))
    sol = solve(prob, alg, EM(); dt = dt, trajectories = 4, maxiters = 1, ensemblealg = EnsembleSerial())

    reference = u_analytical(x0, tspan[1])
    euler_value = 34.0f0 / (1 + 0.25f0 * dt)
    @test within_reference_error(sol.us, reference; atol = abs(euler_value - reference))
    @test only(sol.losses) == 0.0f0
end

Random.seed!(100)

@testset "DeepBSDE - one-dimensional heat equation" begin 
    x0 = Float32[11.] # initial points
    tspan = (0.0f0,5.0f0)
    dt = 0.5 # time step
    d = 1 # number of dimensions
    m = 10 # number of trajectories (batch size)

    g(X) = sum(X.^2)   # terminal condition
    f(X,u,σᵀ∇u,p,t) = Float32(0.0)
    μ_f(X,p,t) = zero(X) #Vector d x 1
    σ_f(X,p,t) = Diagonal(ones(Float32,d)) #Matrix d x d
    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan)

    hls = 10 + d #hidden layer size
    opt = Flux.ADAM(0.005)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))
    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = Flux.Chain(Dense(d+1,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d))
    pdealg = DeepBSDE(u0, σᵀ∇u, opt=opt)

    res = solve(prob, 
                pdealg, 
                StochasticDiffEq.EM(),
                verbose=true, 
                maxiters=200, 
                trajectories=m,
                dt=dt, 
                pabstol = 1f-6)

    u_analytical(x,t) = sum(x.^2) .+ d*t
    analytical_sol = u_analytical(x0, tspan[end])
    @test within_reference_error(res.us, analytical_sol; rtol = 0.1)
end

@testset "DeepBSDE - high-dimensional heat equation" begin 
    d = 50 # number of dimensions
    x0 = fill(8.0f0,d)
    tspan = (0.0f0,2.0f0)
    dt = 0.5
    m = 50 # number of trajectories (batch size)

    g(X) = sum(X.^2)
    f(X,u,σᵀ∇u,p,t) = Float32(0.0)
    μ_f(X,p,t) = zero(X) #Vector d x 1
    σ_f(X,p,t) = Diagonal(ones(Float32,d)) #Matrix d x d
    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan)

    hls = 10 + d #hidden layer size
    #sub-neural network approximating solutions at the desired point
    opt = Flux.ADAM(0.005)  #optimizer
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))
    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = Flux.Chain(Dense(d+1,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d))
    pdealg = DeepBSDE(u0, σᵀ∇u, opt=opt)

    sol = solve(prob, 
                pdealg, 
                StochasticDiffEq.EM(),
                verbose=true, 
                maxiters=150, 
                trajectories=m,
                dt=dt, 
                pabstol = 1f-6)
                                
    u_analytical(x,t) = sum(x.^2) .+ d*t
    analytical_sol = u_analytical(x0, tspan[end])
    duration = tspan[2] - tspan[1]
    payoff_variance = 4 * duration * sum(abs2, x0) + 2 * d * duration^2
    @test within_reference_error(sol.us, analytical_sol; atol = 4 * sqrt(payoff_variance / m))
end


@testset "DeepBSDE - Allen-Cahn equation" begin
    d = 10 # number of dimensions
    x0 = fill(0.0f0,d)
    tspan = (0.3f0,0.6f0)
    dt = 0.015 # time step
    m = 20 # number of trajectories (batch size)

    g(X) = 1.0 / (2.0 + 0.4*sum(X.^2))
    f(X,u,σᵀ∇u,p,t) = u .- u.^3
    μ_f(X,p,t) = zero(X) #Vector d x 1
    σ_f(X,p,t) = Diagonal(ones(Float32,d)) #Matrix d x d
    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan)

    hls = 20 + d #hidden layer size
    opt = Flux.ADAM(5^-3)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))

    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = Flux.Chain(Dense(d+1,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d))
    pdealg = DeepBSDE(u0, σᵀ∇u, opt=opt)

    sol = solve(prob, 
            pdealg, 
            StochasticDiffEq.EM(), 
            verbose=true, 
            maxiters=150, 
            trajectories=m,
            dt=dt, 
            pabstol = 1f-6)

    analytical_sol = 0.30879
    @test within_reference_error(sol.us, analytical_sol; rtol = 0.5)
end

@testset "DeepBSDE - Hamilton Jacobi Bellman Equation" begin 
    d = 30 # number of dimensions
    x0 = fill(0.0f0,d)
    tspan = (0.0f0, 0.75f0)
    dt = 0.125
    m = 30 # number of trajectories (batch size)
    λ = 1.0f0
    #
    g(X) = log(0.5f0 + 0.5f0*sum(X.^2))
    f(X, u, σᵀ∇u, p, t) = -(λ / 2) * sum(abs2, σᵀ∇u)
    μ_f(X,p,t) = zero(X)  #Vector d x 1 λ
    σ_f(X,p,t) = Diagonal(sqrt(2.0f0)*ones(Float32,d)) #Matrix d x d
    T = tspan[2]
    reference_weight(x, t, w) = exp(-λ * g(x .+ sqrt(2 * (T - t)) .* w))

    @testset "HJB driver and Brownian reference" begin
        x = [1.0, 0.5]
        q = 1 + sum(abs2, x)
        gradient = 2x / q
        laplacian = 2length(x) / q - sum(abs2, gradient)
        u_t = λ * sum(abs2, gradient) - laplacian
        z = sqrt(2) * gradient
        @test u_t + laplacian + f(x, g(x), z, nothing, T) ≈ 0 atol = 1.0e-12

        w = [1.0, -0.5]
        for (duration, scale) in ((0.25, sqrt(0.5)), (0.5, 1.0))
            @test reference_weight(x, T - duration, w) ≈ 2 / (1 + sum(abs2, x + scale * w))
        end
    end

    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan)

    # TODO: This is a very large neural networks which size must be reduced.
    hls = 256 #hidden layer size
    opt = Flux.ADAM(0.1)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))
    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = Flux.Chain(Dense(d+1,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d))
    pdealg = DeepBSDE(u0, σᵀ∇u, opt=opt)

    @time sol = solve(prob, 
                        pdealg, 
                        EM(), 
                        verbose=true, 
                        maxiters=150, 
                        trajectories=m,
                        dt=dt, 
                        pabstol = 1f-4)

    MC = 10^5
    samples = randn(MersenneTwister(100), d, MC)
    weights = [reference_weight(x0, tspan[1], w) for w in eachcol(samples)]
    mean_weight = mean(weights)
    analytical_sol = -log(mean_weight) / λ
    sampling_error = std(weights) / (λ * mean_weight) * sqrt(1 / MC + 1 / m)
    next_mean_weight = mean(reference_weight(x0, tspan[1] + dt, w) for w in eachcol(samples))
    time_error = abs(log(next_mean_weight / mean_weight)) / λ
    @test within_reference_error(sol.us, analytical_sol; atol = 4 * sampling_error + time_error)
end

# TODO: implement a test with limits=true
