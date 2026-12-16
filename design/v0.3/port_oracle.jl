# Julia reference. Each row is [operation input-types inputs expected].
tag(::Type{Int32}) = ":i32"
tag(::Type{Int64}) = ":i64"
tag(::Type{Float32}) = ":f32"
tag(::Type{Float64}) = ":f64"
bits(x::Integer) = x
bits(x::Float32) = reinterpret(Int32, x)
bits(x::Float64) = reinterpret(Int64, x)
encode(x) = "[$(tag(typeof(x))) $(bits(x))]"
function emit(op, types, args, f)
    result = try
        encode(f())
    catch e
        e isa InexactError ? ":inexact" : e isa MethodError ? ":method-error" : rethrow()
    end
    println("[:$op [$(join(tag.(types)," "))] [$(join(args," "))] $result]")
end

route(x::Real, y::Real) = 1
route(x::Signed, y::Real) = 2
route(x::Real, y::AbstractFloat) = 3
route(x::Signed, y::AbstractFloat) = 4
route(x::Int64, y::Float64) = 5
crossed(x::Signed, y::Real) = 6
crossed(x::Real, y::AbstractFloat) = 7
struct Point
    x::Float64
    y::Float64
end
norm2(p::Point) = p.x*p.x + p.y*p.y
function squares(xs::Vector{T}) where T
    s = zero(T)
    for x in xs
        s += x*x
    end
    s
end

types = (Int32, Int64, Float32, Float64)
for A in types, B in types
    for (name, f) in (("route",route), ("add",+), ("promote",(x,y)->first(promote(x,y))))
        emit(name, (A,B), (3,-2), ()->f(A(3),B(-2)))
    end
end
emit("ambiguous", (Int64,Float64), (3,2), ()->crossed(3,2.0))
for A in (Int32,Int64)
    emit("overflow", (A,A), (typemax(A),1), ()->typemax(A)+one(A))
    for x in (0, -3, typemax(A))
        emit("widen", (A,), (x,), ()->convert(Float64,x))
    end
end
for x in (0.0, -3.0, 3.5, -0.75, 1.0e20)
    emit("narrow", (Float64,), (x,), ()->convert(Int64,x))
end
for A in (Float32,Float64)
    for xs in ([], [1.25], [-3.0,4.0], [4096.0,1.0,1.0,1.0], [0.1,-0.3,0.7])
        emit("squares", (A,), xs, ()->squares(A[xs...]))
    end
end
for (x,y) in ((0.0,-0.0),(3.0,4.0),(0.1,-0.3),(1.0e200,1.0))
    emit("point", (Float64,Float64), (x,y), ()->norm2(Point(x,y)))
end
# Expose a change of arithmetic precision even if the result is later widened.
for I in (Int32, Int64), (A,B) in ((I,Float32),(Float32,I))
    x, y = A == I ? (1,16777216) : (16777216,1)
    emit("add", (A,B), (x,y), ()->A(x)+B(y))
end

only64(x::Float64, y::Float64) = x+y
emit("missing", (Float32,Float64), (1,2), ()->only64(Float32(1),2.0))
emit("converted", (Float32,Float64), (1,2), ()->only64(Float64(Float32(1)),2.0))
