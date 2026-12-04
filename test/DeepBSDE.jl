using Lux, OptimizationOptimisers, Zygote
import Optimisers
import StochasticDiffEq
using LinearAlgebra, Statistics
println("DeepBSDE_tests")
using Test, HighDimPDE
using SciMLBase: solve

using Random
Random.seed!(100)

#relative error l2
function rel_error_l2(u, uanal)
    return if abs(uanal) >= 10 * eps(eltype(uanal))
        sqrt((u - uanal)^2 / u^2)
    else # overflow
        abs(u - uanal)
    end
end

@testset "DeepBSDE - one-dimensional heat equation" begin
    x0 = Float32[11.0] # initial points
    tspan = (0.0f0, 5.0f0)
    dt = 0.5f0 # time step
    d = 1 # number of dimensions
    m = 100 # number of trajectories (batch size)

    g(X) = sum(X .^ 2)   # terminal condition
    f(X, u, σᵀ∇u, p, t) = eltype(X)(0.0)
    μ_f(X, p, t) = X * 0.0f0 #Vector d x 1
    σ_f(X, p, t) = Diagonal(ones(eltype(X), d)) |> Matrix #Matrix d x d
    prob = ParabolicPDEProblem(μ_f, σ_f, x0, tspan; g, f)

    hls = 10 + d #hidden layer size
    opt = OptimizationOptimisers.Adam(0.05)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Lux.Chain(
        Dense(d => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => 1)
    )
    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = Lux.Chain(
        Dense(d + 1 => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => d)
    )
    pdealg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    res = solve(
        prob,
        pdealg,
        StochasticDiffEq.EM(),
        verbose = true,
        maxiters = 200,
        trajectories = m,
        dt = dt,
        pabstol = 1.0f-6
    )

    u_analytical(x, t) = sum(x .^ 2) .+ d * t
    analytical_sol = u_analytical(x0, tspan[end])
    error_l2 = rel_error_l2(res.us, analytical_sol)
    println("error_l2 = ", error_l2, "\n")
    @test error_l2 < 0.1
end

@testset "DeepBSDE - high-dimensional heat equation" begin
    d = 50 # number of dimensions
    x0 = fill(8.0f0, d)
    tspan = (0.0f0, 2.0f0)
    dt = 0.5f0
    m = 50 # number of trajectories (batch size)

    g(X) = sum(X .^ 2)
    f(X, u, σᵀ∇u, p, t) = Float32(0.0)
    μ_f(X, p, t) = zero(X) #Vector d x 1
    σ_f(X, p, t) = Diagonal(ones(Float32, d)) |> Matrix #Matrix d x d
    prob = ParabolicPDEProblem(μ_f, σ_f, x0, tspan; g, f)

    hls = 10 + d #hidden layer size
    opt = OptimizationOptimisers.Adam(0.005)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Lux.Chain(
        Dense(d => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => 1)
    )
    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = Lux.Chain(
        Dense(d + 1 => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => d)
    )
    pdealg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(
        prob,
        pdealg,
        StochasticDiffEq.EM(),
        verbose = true,
        maxiters = 150,
        trajectories = m,
        dt = dt,
        pabstol = 1.0f-6
    )

    u_analytical(x, t) = sum(x .^ 2) .+ d * t
    analytical_sol = u_analytical(x0, tspan[end])
    error_l2 = rel_error_l2(sol.us, analytical_sol)
    println("error_l2 = ", error_l2, "\n")
    @test error_l2 < 1.0
end

@testset "DeepBSDE - Black-Scholes-Barenblatt equation" begin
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
    σ_f(X, p, t) = Diagonal(sigma * X) |> Matrix #Matrix d x d
    prob = ParabolicPDEProblem(μ_f, σ_f, x0, tspan; g, f)

    scale = exp((r + sigma^2) * (tspan[end] - tspan[1]))
    analytical_sol = scale * g(x0)
    exact_z = 2 * sigma * scale .* abs2.(x0)
    @test f(x0, analytical_sol, exact_z', nothing, tspan[1]) ≈ r * analytical_sol

    hls = 10 + d #hide layer size
    opt = OptimizationOptimisers.Adam(0.01)
    u0 = Lux.Chain(
        Dense(d => hls, tanh),
        Dense(hls => hls, tanh),
        Dense(hls => 1)
    )
    σᵀ∇u = Lux.Chain(
        Dense(d + 1 => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => d)
    )
    pdealg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(
        prob,
        pdealg,
        StochasticDiffEq.EM(),
        verbose = true,
        maxiters = 150,
        trajectories = m,
        dt = dt,
        pabstol = 1.0f-6
    )

    error_l2 = rel_error_l2(sol.us, analytical_sol)
    println("error_l2 = ", error_l2, "\n")
    @test error_l2 < 1.0
end

@testset "DeepBSDE - Black-Scholes-Barenblatt equation" begin
    d = 10 # number of dimensions
    x0 = fill(0.0f0, d)
    tspan = (0.3f0, 0.6f0)
    dt = 0.015f0 # time step
    m = 20 # number of trajectories (batch size)

    g(X) = 1.0f0 / (2.0f0 + 0.4f0 * sum(X .^ 2))
    f(X, u, σᵀ∇u, p, t) = u .- u .^ 3
    μ_f(X, p, t) = zero(X) #Vector d x 1
    σ_f(X, p, t) = Diagonal(ones(Float32, d)) |> Matrix #Matrix d x d
    prob = ParabolicPDEProblem(μ_f, σ_f, x0, tspan; g, f)

    hls = 20 + d #hidden layer size
    opt = OptimizationOptimisers.Adam(5^-3)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Lux.Chain(
        Dense(d => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => 1; init_weight = glorot_uniform, init_bias = zeros32)
    )

    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = Lux.Chain(
        Dense(d + 1 => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => d; init_weight = glorot_uniform, init_bias = zeros32)
    )
    pdealg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    sol = solve(
        prob,
        pdealg,
        StochasticDiffEq.EM(),
        verbose = true,
        maxiters = 150,
        trajectories = m,
        dt = dt,
        pabstol = 1.0f-6
    )

    analytical_sol = 0.30879
    error_l2 = rel_error_l2(sol.us, analytical_sol)
    println("error_l2 = ", error_l2, "\n")
    @test error_l2 < 0.3
end

@testset "DeepBSDE - Hamilton Jacobi Bellman Equation" begin
    d = 30 # number of dimensions
    x0 = fill(0.0f0, d)
    tspan = (0.0f0, 1.0f0)
    dt = 0.2f0
    m = 30 # number of trajectories (batch size)
    λ = 1.0f0
    #
    g(X) = log(0.5f0 + 0.5f0 * sum(X .^ 2))
    f(X, u, σᵀ∇u, p, t) = -λ * sum(σᵀ∇u .^ 2)
    μ_f(X, p, t) = zero(X)  #Vector d x 1 λ
    σ_f(X, p, t) = Diagonal(sqrt(2.0f0) * ones(Float32, d)) #Matrix d x d
    prob = ParabolicPDEProblem(μ_f, σ_f, x0, tspan; g, f)

    # TODO: This is a very large neural networks which size must be reduced.
    hls = 256 #hidden layer size
    opt = OptimizationOptimisers.Adam(0.1)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Lux.Chain(
        Dense(d => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => 1; init_weight = glorot_uniform, init_bias = zeros32)
    )
    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = Lux.Chain(
        Dense(d + 1 => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => hls, relu; init_weight = glorot_uniform, init_bias = zeros32),
        Dense(hls => d; init_weight = glorot_uniform, init_bias = zeros32)
    )
    pdealg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    @time sol = solve(
        prob,
        pdealg,
        StochasticDiffEq.EM(),
        verbose = true,
        maxiters = 150,
        trajectories = m,
        dt = dt,
        pabstol = 1.0f-4
    )

    T = tspan[2]
    MC = 10^5
    W() = randn(d, 1)
    u_analytical(
        x,
        t
    ) = -(1 / λ) *
        log(
        mean(
            exp(-λ * g(x .+ sqrt(2.0) * abs.(T - t) .* W()))
                for _ in 1:MC
        )
    )
    analytical_sol = u_analytical(x0, tspan[1])
    error_l2 = rel_error_l2(sol.us, analytical_sol)
    println("error_l2 = ", error_l2, "\n")
    @test error_l2 < 1.0 # TODO: this is too large as a relative error
end

@testset "DeepBSDE - Nonlinear Black-Scholes Equation with Default Risk" begin
    d = 20 # number of dimensions
    x0 = fill(100.0f0, d)
    tspan = (0.0f0, 1.0f0)
    dt = 0.125f0 # time step
    m = 20 # number of trajectories (batch size)

    g(X) = minimum(X)
    δ = 2.0f0 / 3
    R = 0.02f0
    f(X, u, σᵀ∇u, p, t) = -(1 - δ) * Q_(u) * u - R * u

    vh = 50.0f0
    vl = 70.0f0
    γh = 0.2f0
    γl = 0.02f0
    function Q_(u)
        Q = 0
        if u < vh
            Q = γh
        elseif u >= vl
            Q = γl
        else  #if  u >= vh && u < vl
            Q = ((γh - γl) / (vh - vl)) * (u - vh) + γh
        end
    end

    µc = 0.02f0
    σc = 0.2f0

    μ_f(X, p, t) = µc * X #Vector d x 1
    σ_f(X, p, t) = σc * Diagonal(X) #Matrix d x d
    prob = ParabolicPDEProblem(μ_f, σ_f, x0, tspan; g, f)

    hls = 256 #hidden layer size
    opt = OptimizationOptimisers.Adam(0.008)  #optimizer
    #sub-neural network approximating solutions at the desired point
    u0 = Lux.Chain(
        Dense(d => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => 1)
    )

    # sub-neural network approximating the spatial gradients at time point
    σᵀ∇u = Lux.Chain(
        Dense(d + 1 => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => hls, relu),
        Dense(hls => d)
    )
    pdealg = DeepBSDE(u0, σᵀ∇u, opt = opt)

    @time sol = solve(
        prob,
        pdealg,
        StochasticDiffEq.EM(),
        verbose = true,
        maxiters = 100,
        trajectories = m,
        dt = dt,
        pabstol = 1.0f-6
    ) #TODO: fails

    analytical_sol = 57.3
    error_l2 = rel_error_l2(sol.us, analytical_sol)

    println("error_l2 = ", error_l2, "\n")
    @test error_l2 < 1.0 #TODO: this is a too large relative error
end
# TODO: implement a test with limits=true


@testset "DeepBSDE - Lux compatibility with Optimisers $(pkgversion(Optimisers))" begin
    prob = ParabolicPDEProblem(
        (X, _p, t) -> X * 0.0f0,
        (X, _p, t) -> Matrix{eltype(X)}(I, 1, 1),
        Float32[1.0],
        (0.0f0, 0.2f0);
        g = X -> sum(X .^ 2),
        f = (X, u, σᵀ∇u, _p, t) -> 0.0f0
    )
    pdealg = DeepBSDE(
        Lux.Chain(Lux.Dense(1 => 4, relu), Lux.Dense(4 => 1)),
        Lux.Chain(Lux.Dense(2 => 4, relu), Lux.Dense(4 => 1));
        opt = OptimizationOptimisers.Adam(0.01)
    )
    sol = solve(prob, pdealg, StochasticDiffEq.EM(); maxiters = 2, trajectories = 5, dt = 0.1f0)
    @test isfinite(sol.us)
    @test all(isfinite, sol.losses)
    @test sol.ufuns isa Lux.StatefulLuxLayer
end
