### testing reflect method
using Test
using CUDA
using Random
using MLDataDevices
using HighDimPDE

const cpu = MLDataDevices.cpu_device()
const gpu = MLDataDevices.gpu_device()

@testset "CPU reflect methods" begin
    # testing reflection on batchsize 0
    d = 10
    X0 = fill(0.0, d)
    X1 = X0 + randn(d)
    X11 = HighDimPDE._reflect(X0, X1, fill(-1.0, d), fill(1.0, d))
    @test all((X11 .< 1) .& (X11 .> -1))

    @testset "testing NaN reflect" begin
        # testing reflection on batchsize
        y0 = X0[:]
        y1 = X0[:]
        dWall = zeros(Float32, d, 1000)
        randn!(dWall) .* 10
        for i in 1:1000
            dW = @view dWall[:, i]
            y0 .= y1
            y1 .= y0 .+ dW
            y1 .= HighDimPDE._reflect(y0, y1, fill(-1.0, d), fill(1.0, d))
        end
        @test count(isnan.(y1)) == 0
    end
end

# testing reflection on batchsize
if CUDA.functional()
    CUDA.allowscalar(false)

    @testset "GPU reflect methods" begin
        d = 10
        X0 = fill(0.0f0, d)
        X1 = X0 + randn(Float32, d)
        X11 = HighDimPDE._reflect(X0, X1, fill(-1.0f0, d), fill(1.0f0, d))
        @testset "testing equivalence cpu gpu" begin
            batch_size = 1000
            a = repeat(X0[:], 1, batch_size)
            b = a + 2.0f0 .* randn(Float32, size(a))
            a = hcat(X0, a) |> gpu
            b = hcat(X1, b) |> gpu
            s = -1.0f0
            e = 1.0f0
            b_gpu = HighDimPDE._reflect(a, b, s, e)
            b_cpu = b_gpu |> cpu
            @test prod(b_cpu .< 1) && prod(b_cpu .> -1)
            @test prod((b_cpu[:, 1] .≈ X11[:, 1]))
        end

        @testset "testing NaN reflect" begin
            # testing reflection on batchsize
            batch_size = 10000
            y0 = repeat(X0[:], 1, batch_size) |> gpu
            y1 = repeat(X0[:], 1, batch_size) |> gpu
            dWall = zeros(Float32, d, batch_size, 100) |> gpu
            randn!(dWall)
            for i in 1:100
                dW = @view dWall[:, :, i]
                y0 .= y1
                y1 .= y0 .+ dW
                y1 .= HighDimPDE._reflect(y0, y1, -1.0f0, 1.0f0)
            end
            @test count(isnan.(y1)) == 0
        end
    end
end

function _fold(x, s, e)
    L = e - s
    y = mod(x - s, 2L)
    return y > L ? s + 2L - y : s + y
end

@testset "CPU index reflect methods" begin
    d = 1000
    X0 = fill(0.0, d)
    X1 = X0 + randn(d)
    @testset "test equivalence of index with cpu/gpu" begin
        args = (X0, X1, -1, 1)
        vector_bounds = (X0, X1, fill(-1.0, d), fill(1.0, d))
        @test HighDimPDE._reflect(copy.(vector_bounds)...) ≈ HighDimPDE._reflect_outs(copy.(args)...)
        @test HighDimPDE._reflect(copy.(args)...) ≈ HighDimPDE._reflect_outs(copy.(args)...)
    end

    @testset "index reflect matches analytical fold" begin
        @test HighDimPDE._reflect_outs([0.0], [nextfloat(1.0)], -1, 1) == [2 - nextfloat(1.0)]

        a = [0.0, 0.25, -0.5, 0.75, 0.0, 0.5]
        b = [7.3, -5.9, 13.1, -2.7, 1024.125, 3.3]
        expected = _fold.(b, -1, 1)
        @test all(isapprox.(HighDimPDE._reflect_outs(a, b, -1, 1), expected; atol = 1.0e-12))

        a = zeros(4, 3)
        b = [
            2.5 -2.5 4.0
            2.5 2.5 -4.0
            1.5 -1.5 7.25
            0.5 3.0 -9.0
        ]
        expected = _fold.(b, -1, 1)
        @test HighDimPDE._reflect_outs(a, b, -1, 1) == expected
    end

    @testset "index reflect input handling" begin
        a = [0.0, 0.5]
        b = [3.0, -2.0]
        a0, b0 = copy(a), copy(b)
        HighDimPDE._reflect_outs(a, b, -1, 1)
        @test a == a0
        @test b == b0

        @test HighDimPDE._reflect_outs([0, 0], [2, 1], -1, 1) == [0, 1]
        @test HighDimPDE._reflect_outs([0.0], [2.0], -1, 1.0) == [0.0]
    end
end
