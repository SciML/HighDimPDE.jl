### testing reflect method
using Test
using CUDA
using Random
# using Revise
using Flux
using HighDimPDE

@testset "CPU reflect methods" begin
    # testing reflection on batchsize 0
    d = 10
    X0 = fill(0.0f0,d)
    X1 = X0 + randn(d)
    X11 = HighDimPDE._reflect(X0,X1,-1,1)
    @test prod(X11 .< 1) && prod(X11 .> -1)

    @testset "testing equivalence _reflect methods" begin
        batch_size = 1000
        a = repeat(X0[:],1,batch_size)
        b = a + 2 .* randn(size(a))
        a = hcat(X0,a)
        b = hcat(X1,b)
        s = -1f0; e = 1f0;
        b_gpu = HighDimPDE._reflect_GPU(a,b,s,e)
        @test prod(b_gpu .< 1) && prod(b_gpu .> -1)
        @test prod((b_gpu[:,1] .≈ X11[:,1]))
    end

    @testset "testing NaN reflect" begin
        # testing reflection on batchsize
        batch_size = 100
        y0 = repeat(X0[:],1,batch_size) 
        y1 = repeat(X0[:],1,batch_size)
        dWall = zeros(Float32, d, batch_size, 1000 )
        randn!(dWall) .* 10
        for i in 1:1000
            dW = @view dWall[:,:,i]
            y0 .= y1
            y1 .= y0 .+  dW
            y1 .= HighDimPDE._reflect_GPU(y0,y1,-1f0,1f0)
        end
        @test count(isnan.(y1)) == 0
    end
end

# testing reflection on batchsize
if CUDA.functional()
    CUDA.allowscalar(false)

    @testset "GPU reflect methods" begin 
        d = 10
        X0 = fill(0.0f0,d)
        X1 = X0 + randn(d)
        X11 = HighDimPDE._reflect(X0,X1,-1,1)
        @testset "testing equivalence cpu gpu" begin
            batch_size = 1000
            a = repeat(X0[:],1,batch_size)
            b = a + 2 .* randn(size(a))
            a = hcat(X0,a) |> gpu
            b = hcat(X1,b) |> gpu
            s = -1f0; e = 1f0;
            b_gpu = HighDimPDE._reflect_GPU(a,b,s,e)
            b_cpu = b_gpu |> cpu
            @test prod(b_cpu .< 1) && prod(b_cpu .> -1)
            @test prod((b_cpu[:,1] .≈ X11[:,1]))
        end

        @testset "testing NaN reflect" begin
            # testing reflection on batchsize
            batch_size = 10000
            y0 = repeat(X0[:],1,batch_size) |> gpu
            y1 = repeat(X0[:],1,batch_size) |> gpu
            dWall = zeros(Float32, d, batch_size, 100 ) |> gpu
            randn!(dWall)
            for i in 1:100
                dW = @view dWall[:,:,i]
                y0 .= y1
                y1 .= y0 .+  dW
                y1 .= HighDimPDE._reflect_GPU(y0,y1,-1f0,1f0)
            end
            @test count(isnan.(y1)) == 0
        end
    end
end

@testset "CPU index reflect methods" begin
    rng = MersenneTwister(3)
    d = 1000
    X0 = fill(0.0f0, d)
    X1 = X0 + randn(rng, d)
    @testset "test equivalence of index with cpu/gpu" begin
        args = (X0, X1, -1, 1)
        @test HighDimPDE._reflect(copy.(args)...) ≈ HighDimPDE._reflect_outs(copy.(args)...)
        @test HighDimPDE._reflect_GPU(copy.(args)...) ≈ HighDimPDE._reflect_outs(copy.(args)...)
    end

    @testset "coordinate-wise comparison" begin
        function reflected_coordinate(x, lower, upper)
            x = BigFloat(x)
            while x < lower || x > upper
                wall = x < lower ? lower : upper
                x = 2 * wall - x
            end
            return Float64(x)
        end

        @test HighDimPDE._reflect_outs(X0, X1, -1, 1) ≈ reflected_coordinate.(X1, -1, 1)

        lower, upper = -1.25, 0.75
        a = lower .+ (upper - lower) .* rand(rng, 4, 8)
        b = 6 .* randn(rng, size(a))
        @test HighDimPDE._reflect_outs(a, b, lower, upper) ≈ reflected_coordinate.(b, lower, upper)
    end

    overshoot = nextfloat(1.0)
    k = Int64(2)^53
    cases = (
        ("one-ULP overshoot", [0.0], [overshoot], -1.0, 1.0, [2.0 - overshoot]),
        ("one-ULP overshoot from the opposite wall", [-1.0], [overshoot], -1.0, 1.0, [2.0 - overshoot]),
        ("outward step from both walls", [-1.0, 1.0], [-overshoot, overshoot], -1.0, 1.0, [overshoot - 2.0, 2.0 - overshoot]),
        (
            "simultaneous multi-crossing batch", zeros(2, 2), [7.0 -10.25; -7.0 10.25],
            -1.0, 1.0, [-1.0 0.25; 1.0 -0.25],
        ),
        ("integer inputs", [0, 0], [2, 1], -1, 1, [0, 1]),
        ("integers beyond Float64 precision", [k, k], [k + 2, k + 7], k - 2, k + 1, [k, k + 1]),
        ("mixed bounds", [0.0], [2.0], -1, 1.0, [0.0]),
    )
    @testset "$name" for (name, a, b, lower, upper, expected) in cases
        a_before, b_before = copy(a), copy(b)
        @test HighDimPDE._reflect_outs(a, b, lower, upper) == expected
        @test a == a_before
        @test b == b_before
    end

    @testset "interval and endpoint validation" begin
        @test_throws ArgumentError HighDimPDE._reflect_outs([0.0], [0.0], -1.0, Inf)
        @test_throws ArgumentError HighDimPDE._reflect_outs([NaN], [0.0], -1.0, 1.0)
        @test_throws ArgumentError HighDimPDE._reflect_outs([0.0], [NaN], -1.0, 1.0)
        @test_throws ArgumentError HighDimPDE._reflect_outs([0.0], [1.0], 0.0, 0.0)
        @test_throws ArgumentError HighDimPDE._reflect_outs([0.0], [Inf], -1.0, 1.0)
        @test_throws ArgumentError HighDimPDE._reflect_outs([0.0], [4.0], 0.0, π)
        @test_throws ArgumentError HighDimPDE._reflect_outs([0.0], [0.25], 0.0, 1 // 2)
    end

    @testset "exactly representable bounds" begin
        a = [Float64(k + 2)]
        @test_throws ArgumentError HighDimPDE._reflect_outs(a, [k + 1], k + 1, k + 2)
        @test_throws ArgumentError HighDimPDE._reflect_outs(a, [k + 3], k + 1, k + 2)
        @test HighDimPDE._reflect_outs([a[1], a[1]], [k + 1, k + 3], big(k + 1), k + 2) == [k + 1, k + 1]
    end

    @test HighDimPDE._reflect_outs([0.0], [1.0e20], -1.0, 1.0) == [0.0]

    @testset "IEEE float rational rounding" begin
        k = Int64(2)^54
        endpoint = (k + 3) // (k + 1)
        @test HighDimPDE._reflect_outs([0.0, 0.0], [endpoint, -endpoint], 0.0, 2.0) == [1.0, 1.0]
        @test HighDimPDE._reflect_outs(Float16[0], [65537 // 65536], Float16(0), Float16(2)) == Float16[1]

        result = only(HighDimPDE._reflect_outs(Float16[0], [1 // 2^26], Float16(-1), Float16(0)))
        @test iszero(result)
        @test signbit(result)
    end

    @testset "BigFloat rational rounding" begin
        setprecision(BigFloat, 3) do
            a = [BigFloat(0)]
            @test HighDimPDE._reflect_outs(a, [31 // 11], 0, 1) == BigFloat[0.875]
            @test HighDimPDE._reflect_outs(a, [9 // 11], 0, 1) == BigFloat[0.875]
        end
    end

    @testset "floating point result precision" begin
        setprecision(BigFloat, 24) do
            for T in (Float16, Float32, Float64)
                lower, upper = zero(T), one(T)
                tiny = nextfloat(lower)
                b = [nextfloat(upper), -tiny]
                @test HighDimPDE._reflect_outs([upper, lower], b, lower, upper) == [T(2) - b[1], tiny]
            end
        end
    end
end
