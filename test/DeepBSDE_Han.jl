using Flux, OptimizationFlux, Zygote, LinearAlgebra, Statistics
println("DeepBSDE_tests")
using Test, StochasticDiffEq
using HighDimPDE

using Random

function within_reference_error(u, reference; rtol = 0.0, atol = 1.0e-6)
    return abs(u - reference) <= max(atol, rtol * abs(reference))
end

@testset "DeepBSDE_Han reference error controls" begin
    @test !within_reference_error(1.0e6, 1.0; rtol = 1.0)
    @test !within_reference_error(-1.0e6, 1.0; rtol = 2.0)
    @test within_reference_error(1.0, 1.0)
    @test within_reference_error(5.0e-7, 0.0)
    @test !within_reference_error(2.0e-6, 0.0)
end

@testset "DeepBSDE_Han - deterministic constant driver" begin
    x0 = Float32[0]
    tspan = (0.25f0, 1.0f0)
    dt = 0.25f0
    g(x) = 1.0f0
    f(x, u, z, p, t) = 2.0f0
    drift(x, p, t) = 0.0f0
    diffusion(x, p, t) = 0.0f0
    prob = TerminalPDEProblem(g, f, drift, diffusion, x0, tspan)

    u0 = Chain(Dense(zeros(Float32, 1, 1), Float32[2.5]))
    z = Chain(Dense(zeros(Float32, 1, 1), zeros(Float32, 1)))
    alg = DeepBSDE(u0, fill(z, 3); opt = Flux.Descent(0.0f0))
    sol = solve(prob, alg; dt = dt, trajectories = 1, maxiters = 1)
    @test sol.us == 2.5f0
    @test only(sol.losses) == 0.0f0
end

Random.seed!(100)

@testset "DeepBSDE_Han - one-dimensional heat equation" begin # solving at one unique point
    # one-dimensional heat equation
    x0 = [11.0f0]  # initial points
    tspan = (0.0f0,5.0f0)
    dt = 0.5   # time step
    time_steps = div(tspan[2]-tspan[1],dt)
    d = 1      # number of dimensions
    m = 10     # number of trajectories (batch size)

    g(X) = sum(X.^2)   # terminal condition
    f(X,u,σᵀ∇u,p,t) = 0.0  # function from solved equation
    μ_f(X,p,t) = 0.0
    σ_f(X,p,t) = 1.0
    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan)

    hls = 10 + d #hidden layer size
    opt = Flux.ADAM(0.005)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))
    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = [Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d)) for i in 1:time_steps]

    alg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(prob, alg, verbose = true, abstol=1e-8, maxiters = 200, dt=dt, trajectories=m)

    u_analytical(x,t) = sum(x.^2) .+ d*t
    analytical_sol = u_analytical(x0, tspan[end])
    @test within_reference_error(sol.us, analytical_sol; rtol = 0.1)
end

@testset "DeepBSDE_Han - high-dimensional heat equation" begin # solving at one unique point
    d = 30 # number of dimensions
    x0 = fill(8.0f0,d)
    tspan = (0.0f0,2.0f0)
    dt = 0.5
    time_steps = div(tspan[2]-tspan[1],dt)
    m = 30 # number of trajectories (batch size)

    g(X) = sum(X.^2)
    f(X,u,σᵀ∇u,p,t) = 0.0
    μ_f(X,p,t) = 0.0
    σ_f(X,p,t) = 1.0
    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan)


    hls = 10 + d #hidden layer size
    opt = Flux.ADAM(0.005)
    #sub-neural network approximating solutions at the desired point
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))
    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = [Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d)) for i in 1:time_steps]

    alg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(prob, alg, verbose = true, abstol=1e-8, maxiters = 150, dt=dt, trajectories=m)

    u_analytical(x,t) = sum(x.^2) .+ d*t
    analytical_sol = u_analytical(x0, tspan[end])
    duration = tspan[2] - tspan[1]
    payoff_variance = 4 * duration * sum(abs2, x0) + 2 * d * duration^2
    @test within_reference_error(sol.us, analytical_sol; atol = 4 * sqrt(payoff_variance / m))
end

@testset "DeepBSDE_Han - Black Scholes Barenblatt equation" begin
    d = 30 # number of dimensions
    x0 = repeat([1.0f0, 0.5f0], div(d,2))
    tspan = (0.0f0,1.0f0)
    dt = 0.25
    time_steps = div(tspan[2]-tspan[1],dt)
    m = 30 # number of trajectories (batch size)

    r = 0.05
    sigma = 0.4
    f(X, u, σᵀ∇u, p, t) = r * (sum(σᵀ∇u) / sigma - u)
    g(X) = sum(X.^2)
    μ_f(X,p,t) = 0.0
    σ_f(X,p,t) = Diagonal(sigma*X)
    u_analytical(x, t) = exp((r + sigma^2) * (tspan[2] - t)) * sum(abs2, x)

    @testset "Black-Scholes terminal condition and PDE residual" begin
        x = [1.0, 0.5]
        T = tspan[2]
        @test u_analytical(x, T) ≈ g(x)
        z = σ_f(x, nothing, T)' * (2x)
        u_t = -(r + sigma^2) * sum(abs2, x)
        diffusion = sum(abs2, sigma * x)
        @test u_t + diffusion + f(x, g(x), z, nothing, T) ≈ 0 atol = 1.0e-12
    end

    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan)

    hls  = 10 + d #hide layer size
    opt = Flux.ADAM(0.001)
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))
    σᵀ∇u = [Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d)) for i in 1:time_steps]

    alg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(prob, alg, verbose = true, abstol=1e-8, maxiters = 150, dt=dt, trajectories=m)

    analytical_sol = u_analytical(x0, tspan[1])
    duration = tspan[2] - tspan[1]
    discounted_variance = exp(2 * (r + sigma^2) * duration) *
        sum(x -> x^4, x0) * expm1(4 * sigma^2 * duration)
    euler_value = sum(abs2, x0) * ((1 + sigma^2 * dt) / (1 - r * dt))^time_steps
    error_budget = 4 * sqrt(discounted_variance / m) + abs(euler_value - analytical_sol)
    @test within_reference_error(sol.us, analytical_sol; atol = error_budget)
end

@testset "DeepBSDE_Han - Allen-Cahn Equation" begin
    d = 10 # number of dimensions
    x0 = fill(0.0f0,d)
    tspan = (0.3f0,0.6f0)
    dt = 0.015 # time step
    time_steps = div(tspan[2]-tspan[1], dt)
    m = 20 # number of trajectories (batch size)

    g(X) = 1.0 / (2.0 + 0.4*sum(X.^2))
    f(X,u,σᵀ∇u,p,t) = u .- u.^3
    μ_f(X,p,t) = 0.0
    σ_f(X,p,t) = 1.0
    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan)

    hls = 10 + d #hidden layer size
    opt = Flux.ADAM(5^-4)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))

    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = [Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d)) for i in 1 : time_steps]

    alg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(prob, alg, verbose = true, abstol=1e-8, maxiters = 150, dt=dt, trajectories=m)

    analytical_sol = 0.30879
    @test within_reference_error(sol.us, analytical_sol; rtol = 0.5)
end

@testset "DeepBSDE_Han - Hamilton Jacobi Bellman Equation" begin
    d = 20 # number of dimensions
    x0 = fill(0.0f0,d)
    tspan = (0.0f0, 0.75f0)
    dt = 0.125
    ts = tspan[1]:dt:tspan[2]
    time_steps = length(ts)-1
    m = 20 # number of trajectories (batch size)
    λ = 1.0f0

    g(X) = log(0.5 + 0.5*sum(X.^2))
    f(X, u, σᵀ∇u, p, t) = -(λ / 2) * sum(abs2, σᵀ∇u)
    μ_f(X,p,t) = 0.0
    σ_f(X,p,t) = sqrt(2)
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

    hls = 12 + d #hidden layer size
    opt = Flux.ADAM(0.03)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))

    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = [Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d)) for i in 1 : time_steps]

    alg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(prob, alg, verbose = true, abstol=1e-8, maxiters = 200, dt=dt, trajectories=m)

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

@testset "DeepBSDE_Han - Nonlinear Black-Scholes Equation with Default Risk" begin
    d = 20 # number of dimensions
    x0 = fill(100.0f0,d)
    tspan = (0.0f0,1.0f0)
    dt = 0.125 # time step
    m = 20 # number of trajectories (batch size)
    time_steps = div(tspan[2]-tspan[1],dt)

    g(X) = minimum(X)
    δ = 2.0f0/3
    R = 0.02f0
    f(X,u,σᵀ∇u,p,t) = -(1 - δ)*Q(u)*u - R*u

    vh = 50.0f0
    vl = 70.0f0
    γh = 0.2f0
    γl = 0.02f0
    function Q(u)
        if u < vh
            return γh
        elseif u >= vl
            return γl
        end
        return ((γh - γl) / (vh - vl)) * (u - vh) + γh
    end

    µc = 0.02f0
    σc = 0.2f0

    μ_f(X,p,t) = µc*X #Vector d x 1
    σ_f(X,p,t) = σc*Diagonal(X) #Matrix d x d
    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan)

    hls = 10 + d #hidden layer size
    opt = Flux.ADAM(0.008)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))

    σᵀ∇u = [Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d)) for i in 1:time_steps]
    alg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(prob, alg, verbose = true, abstol=1e-8, maxiters = 100, dt=dt, trajectories=m)

    analytical_sol = 57.3
    @test within_reference_error(sol.us, analytical_sol; rtol = 0.5)
end

@testset "DeepBSDE_Han - Limit check on heat equation" begin
    x0 = [10.0f0]  # initial points
    tspan = (0.0f0,5.0f0)
    dt = 0.5   # time step
    time_steps = div(tspan[2]-tspan[1],dt)
    d = 1      # number of dimensions
    m = 10     # number of trajectories (batch size)

    g(X) = sum(X.^2)   # terminal condition
    f(X,u,σᵀ∇u,p,t) = 0.0  # function from solved equation
    μ_f(X,p,t) = 0.0
    σ_f(X,p,t) = 1.0
    u_domain = -500:0.1:500
    A = -2:0.01:2
    prob = TerminalPDEProblem(g, f, μ_f, σ_f, x0, tspan ;A = A , x0_sample = u_domain)

    hls = 10 + d # hidden layer size
    opt = Flux.ADAM(0.005)  # optimizer

    u0 = Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,1))

    σᵀ∇u = [Flux.Chain(Dense(d,hls,relu),
                    Dense(hls,hls,relu),
                    Dense(hls,d)) for i in 1:time_steps]

    alg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(prob, 
                alg, 
                verbose = true,
                abstol=1e-8,
                maxiters = 200, 
                dt=dt, 
                trajectories=m , 
                limits = true, 
                trajectories_upper = m,
                trajectories_lower = m, 
                maxiters_limits = 200)
    @test sol.limits[1] < sol.us[end] < sol.limits[2] # TODO: results seem dubious and must be confirmed
end