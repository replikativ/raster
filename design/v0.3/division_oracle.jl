# Emit EDN for exact comparison with the Raster probe. Preserve signed zero.
function result(f, x, y)
    try
        z = f(x, y)
        z isa Float64 && return "[:double $(reinterpret(Int64, z))]"
        z isa Int64 && return "[:long $z]"
        z isa Int32 && return "[:int $z]"
        error("unexpected result type $(typeof(z))")
    catch e
        e isa DivideError || rethrow()
        return ":divide-error"
    end
end

for T in (Int32, Int64)
    xs = T[typemin(T), typemin(T)+1, -3, -1, 0, 1, 3, typemax(T)]
    T == Int64 && append!(xs, [2^53-1, 2^53, 2^53+1])
    for x in xs, y in T[-3, -1, 0, 1, 2, 3, typemax(T)]
        println("[$(sizeof(T)*8) $x $y $(result(/, x, y)) $(result(div, x, y))]")
    end
end
