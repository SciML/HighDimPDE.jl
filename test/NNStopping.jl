using Test, Lux, OptimizationOptimisers, StochasticDiffEq, LinearAlgebra
println("Optimal Stopping Time Test")
using HighDimPDE
using SciMLBase: solve
using Statistics
using Zygote: gradient

using Random
@testset "NNStopping weighted payoff and gradient" begin
    weighted_payoff = HighDimPDE._stopping_weighted_payoff
    for T in (Float32, Float64), first_prediction in (T(0.25), one(T))
        pred = T[first_prediction, 0.5, 0.75]
        payoffs = T[100, 2, 4, 8]
        p, q, r = pred
        later_payoff = q * payoffs[3] + (1 - q) * r * payoffs[4]
        expected = p * payoffs[2] + (1 - p) * later_payoff
        expected_gradient = T[
            payoffs[2] - later_payoff,
            (1 - p) * (payoffs[3] - r * payoffs[4]),
            (1 - p) * (1 - q) * payoffs[4],
        ]
        @test weighted_payoff(pred, payoffs) ≈ expected
        @test only(gradient(p -> weighted_payoff(p, payoffs), pred)) ≈ expected_gradient
    end

    @test weighted_payoff([0.25], [100.0, 2.0]) == 0.5
    @test_throws BoundsError weighted_payoff(Float64[], [100.0])
end

Random.seed!(101)
# Bermudan Max-Call Standard Example
d = 3
r = 0.05
beta = 0.2
T = 3.0
u0 = fill(90.0, d)
delta = 0.1
f(du, u, p, t) = du .= (r - delta) * u
sigma(du, u, p, t) = du .= beta * u
tspan = (0.0, T)
N = 9
dt = T / (N)
K = 100.0
function g(x, t)
    return exp(-r * t) * (max(maximum(x) - K, 0))
end

prob = ParabolicPDEProblem(f, sigma, u0, tspan; payoff = g)
models = [
    Chain(Dense(d + 1 => 32, tanh), BatchNorm(32, tanh), Dense(32 => 1, sigmoid))
        for i in 1:N
]
opt = OptimizationOptimisers.Adam(0.01)
alg = NNStopping(models, opt)
sol = solve(
    prob,
    alg,
    SRIW1();
    dt = dt,
    trajectories = 1000,
    maxiters = 1000,
    verbose = true
)
analytical_sol = 11.278 # Ref [1]
@test abs(analytical_sol - sol.payoff) < 1.5

# Put basket option in Dupire’s local volatility model
d2 = 5
r2 = 0.05
beta2 = 0.2
T2 = 1.0
u0_2 = fill(100.0, d2)
delta2 = 0.1
f2(u, p, t) = (r2 - delta2) * u

function B2(t, x)
    return x * 0.6 * exp(-0.05 * sqrt(t)) *
        (1.2 - exp(-0.1 * t - 0.001 * (exp(-r2 * t * x - first(u0_2))^2)))
end
sigma2(u, p, t) = B2.(Ref(t), u)

tspan2 = (0.0, T2)
N = 10
dt = T2 / (N)
K2 = 100.0
function g2(x, t)
    return exp(-r2 * t) * (max(K2 - mean(x), 0))
end
prob = ParabolicPDEProblem(f2, sigma2, u0_2, tspan2; payoff = g2)
models = [
    Chain(Dense(d2 + 1 => 32, tanh), BatchNorm(32, tanh), Dense(32 => 1, sigmoid))
        for i in 1:N
]
opt = OptimizationOptimisers.Adam(0.01)
alg = NNStopping(models, opt)
sol = solve(
    prob,
    alg,
    SRIW1();
    dt = dt,
    trajectories = 1000,
    maxiters = 500,
    verbose = true
)
analytical_sol = 6.301 # Ref [2]
@test abs(analytical_sol - sol.payoff) < 1.5

### References for Analytical Payoffs:
#=
[1] Section 4.4.1: Solving high-dimensional optimal stopping problems using deep learning (https://arxiv.org/pdf/1908.01602.pdf) 
[2] Section 4.4.3: Solving high-dimensional optimal stopping problems using deep learning (https://arxiv.org/pdf/1908.01602.pdf) 
=#
