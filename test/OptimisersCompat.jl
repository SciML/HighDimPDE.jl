using Test

const PACKAGE_DIR = normpath(joinpath(@__DIR__, ".."))
const CONSUMER_RESOLVE_SCRIPT = raw"""
using Pkg
using TOML

consumer_dir = ARGS[1]
optimisers_version = ARGS[2]
package_dir = ARGS[3]
mkpath(consumer_dir)
open(joinpath(consumer_dir, "Project.toml"), "w") do io
    println(io, "[deps]")
    println(io, "Optimisers = ", repr("3bd65402-5787-11e9-1adc-39752487f4e2"))
    println(io)
    println(io, "[compat]")
    println(io, "Optimisers = ", repr("=" * optimisers_version))
end
Pkg.activate(consumer_dir)
try
    Pkg.develop(path = package_dir)
    Pkg.resolve()
catch err
    println("CONSUMER_RESOLVE_ERROR=", sprint(showerror, err))
    exit(2)
end
manifest = TOML.parsefile(joinpath(consumer_dir, "Manifest.toml"))
entry = only(manifest["deps"]["Optimisers"])
println("OPTIMISERS_MANIFEST_VERSION=", entry["version"])
"""

function resolve_consumer(optimisers_version)
    return mktempdir() do dir
        script = joinpath(dir, "consumer_resolve.jl")
        consumer_dir = joinpath(dir, "consumer")
        write(script, CONSUMER_RESOLVE_SCRIPT)
        stdout = IOBuffer()
        stderr = IOBuffer()
        cmd = `$(Base.julia_cmd()) --startup-file=no --color=no $script $consumer_dir $optimisers_version $PACKAGE_DIR`
        cmd = addenv(cmd, "JULIA_LOAD_PATH" => nothing)
        resolved = success(pipeline(cmd, stdout = stdout, stderr = stderr))
        output = String(take!(stdout)) * String(take!(stderr))
        return resolved, output
    end
end

@testset "Optimisers consumer compatibility" begin
    resolved_048, output_048 = resolve_consumer("0.4.8")
    if !resolved_048 || !occursin("OPTIMISERS_MANIFEST_VERSION=0.4.8", output_048)
        println(output_048)
    end
    @test resolved_048
    @test occursin("OPTIMISERS_MANIFEST_VERSION=0.4.8", output_048)

    resolved_0413, output_0413 = resolve_consumer("0.4.13")
    if resolved_0413 ||
            !occursin("Unsatisfiable requirements detected for package Optimisers", output_0413)
        println(output_0413)
    end
    @test !resolved_0413
    @test occursin("Unsatisfiable requirements detected for package Optimisers", output_0413)
end
