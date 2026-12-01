"""
    _reflect(a,b,s,e)
reflection of the vector (b-a) from a on the cube [s,e]^2
"""
function _reflect(a,b,s::Real,e::Real)
    r = 2; n = zeros(size(a))
    # first checking if b is in the hypercube
    all((a .>= s) .& (a .<= e)) ? nothing : error("a = $a not in hypercube")
    size(a) == size(b) ? nothing : error("a not same dim as b")
    #TODO: change "for i in 1:length(a)" to "for i in 1:size(a,2)"
    # right now the scheme is not efficient, as it proceeds one reflection for one batch at a time
    for i in 1:length(a)
        if b[i] < s
            rtemp = (a[i] - s) / (a[i] - b[i])
            if rtemp < r
                r = rtemp
                n .= 0
                n[i] = -1
            end
        elseif  b[i] > e
            rtemp =  (e - a[i]) / (b[i]- a[i])
            if rtemp < r
                r = rtemp
                n .= 0
                n[i] = 1
            end
        end
    end
    while r < 1
        c = a + r * ( b - a )
        # dat = hcat(a,c)
        # Plots.plot3d!(dat[1,:],dat[2,:],dat[3,:],label = "",color="blue")
        a = c
        b = b - 2 * n * ( dot(b-c,n))
        r = 2;
        for i in 1:length(a)
            if b[i] < s
                rtemp = (a[i] - s) / (a[i] - b[i])
                if rtemp < r
                    r = rtemp
                    n .= 0
                    n[i] = -1
                end
            elseif  b[i] > e
                rtemp =  (e - a[i]) / (b[i]- a[i])
                if rtemp < r
                    r = rtemp
                    n .= 0
                    n[i] = 1
                end
            end
        end
    end
    # dat = hcat(a,b)
    # Plots.plot3d!(dat[1,:],dat[2,:],dat[3,:],label = "",color="blue")
    return b
end


"""
    _reflect_GPU(a,b,s,e)
reflection of the Brownian motion `B` where `B_{t-1} = a` and  `B_{t} = b` 
on the hypercube `[s,e]^d` where `d = size(a,1)`

"""
function _reflect_GPU(a, b, s::Real, e::Real)
    all((a .>= s) .& (a .<= e)) ? nothing : error("a = $a not in hypercube")
    size(a) == size(b) ? nothing : error("a not same dim as b")
    out1 = b .< s
    out2 = b .> e
    out = out1 .| out2
    n = similar(a)
    n .= 0
    # Allocating
    while any(out)
        rtemp1 = @. (s - a) #left
        rtemp2 = @. (e - a) #right
        div = @. (out * (b-a) + !out)
        rtemp = (rtemp1 .* out1 .+ rtemp2 .* out2) ./ div .+ (.!(out1 .| out2))
        rmin = minimum(rtemp,dims=1)
        n .= rtemp .== minimum(rtemp;dims=1)
        c = @. (a + (b-a) * rmin)
        b = @. ( b - 2 * n * (b-c) )
        a = c
        @. out1 = b < s
        @. out2 = b > e
        @. out = out1 | out2
    end
    return b
end

"""
    _reflect_outs(a, b, s, e)

Reflect each coordinate of `b` into `[s, e]` without modifying either input.
The bounds must be `Integer` or `AbstractFloat` values. A floating-point result
type must represent both bounds exactly. Throws `ArgumentError` for unsupported
bounds, non-finite inputs, `s >= e`, a start outside the interval, or a result
that rounds outside it.
"""
function _reflect_outs(a, b, s, e)
    s isa Union{Integer, AbstractFloat} && e isa Union{Integer, AbstractFloat} ||
        throw(ArgumentError("reflection bounds must be Integer or AbstractFloat values"))
    isfinite(s) && isfinite(e) && s < e || throw(ArgumentError("reflection requires finite bounds with s < e"))
    all(x -> s <= x <= e, a) || throw(ArgumentError("a must lie in the reflection interval"))
    size(a) == size(b) ? nothing : error("a not same dim as b")

    T = promote_type(eltype(a), eltype(b), typeof(s), typeof(e))
    result_type = T <: Union{Integer, Rational} ? promote_type(T, BigInt) : T
    if result_type <: AbstractFloat && !(result_type(s) == s && result_type(e) == e)
        throw(ArgumentError("reflection bounds must be exactly representable as $result_type"))
    end

    # Preserve the wall offset even when the endpoint is much larger than the interval.
    lower, upper = Rational{BigInt}(s), Rational{BigInt}(e)
    width = upper - lower
    period = 2 * width
    return map(b) do x
        isfinite(x) || throw(ArgumentError("b must contain only finite values"))
        result = if s <= x <= e
            _rounded_reflection(result_type, x)
        else
            offset = mod(Rational{BigInt}(x) - lower, period)
            reflected = offset <= width ? lower + offset : upper - (offset - width)
            _rounded_reflection(result_type, reflected)
        end
        s <= result <= e || throw(ArgumentError("reflection result rounds outside the interval as $result_type"))
        return result
    end
end

_rounded_reflection(T, x) = convert(T, x)

function _rounded_reflection(::Type{BigFloat}, x::Rational)
    n, d = numerator(x), denominator(x)
    # Represent the operands exactly so only the division rounds to the active precision.
    bits = max(ndigits(n; base = 2), ndigits(d; base = 2))
    return BigFloat(n; precision = bits) / BigFloat(d; precision = bits)
end

function _rounded_reflection(::Type{T}, x::Rational) where {T <: Union{Float16, Float32, Float64}}
    iszero(x) && return zero(T)
    n, d = big(numerator(x)), big(denominator(x))
    magnitude = abs(n)
    power = ndigits(magnitude; base = 2) - ndigits(d; base = 2)
    below_power = power < 0 ? (magnitude << -power) < d : magnitude < (d << power)
    if below_power
        power -= 1
    end
    # Round the exact significand at the result type's spacing, including subnormal values.
    shift = max(power, exponent(floatmin(T))) - (precision(T) - 1)
    scaled = shift < 0 ? (magnitude << -shift) // d : magnitude // (d << shift)
    rounded = ldexp(T(round(BigInt, scaled)), shift)
    return n < 0 ? -rounded : rounded
end
