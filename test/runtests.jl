using Revise
using MarkovBlankets
using Test
using LinearAlgebra, Statistics, Random
using BenchmarkTools
using RData

BLAS.set_num_threads(14)

@testset "Initializing Solver" begin
    
    n = 5
    k = 10
    data = rand(n,k)
    
    Ai = [1,2]
    Bi = [3,4,10]

    A = view(data,:,Ai)
    B = view(data,:,Bi)
    
    linsolve = CachedQR(data)
    result = solve!(linsolve, Ai, Bi)

    residuals = getResiduals(linsolve, Bi)

    @test result ≈ A \ B
    @test all(residuals .≈ B - A*(A\B))
    @test iszero(@allocated solve!(linsolve, Ai, Bi))
    @test_throws "System will be underdetermined" solve!(linsolve,collect(1:7),Bi)

    # addcolumn(linsolve,10,:Ai)
    
    # @test all(solution(linsolve) .≈ view(data,:,[1,2,10]) \ view(data,:,[3,4]))
    
    # addcolumn(linsolve,7,:Bi)

    # @test all(solution(linsolve) .≈ view(data,:,[1,2,10]) \ view(data,:,[3,4,7]))
    
    # deletecolumn(linsolve, 1, :Ai)

    # @test all(solution(linsolve) .≈ view(data,:,[2,10]) \ view(data,:,[3,4,7]))
end

@testset "Householder Refection" begin
    
    #Example of Householder
    x = rand(5)
    v = similar(x)
    
    β = householderReflector(v,x)
    
    P = I - β*v*v'
    
    h = P*x
    @test all(i -> isapprox(i,0,atol=1e-12), h[2:end])
    
end


@testset "Conditional Independence" begin
    
    x = rand(1_000_000)
    y = rand(1_000_000)

    x .-= mean(x)
    y .-= mean(y)

    @test cor(x,y) ≈ corzeromean(x,y)

    #x and y are random, so they should be independent
    @test correlationTest(x,y) > 0.05

    @test iszero(@allocated correlationTest(x,y))
end




n = 1000
k = 1000
data = rand(n,k)
mbs = fastiamb(data)

Ai = collect(1:2:300)
Bi = collect(500:2:1000)

A = view(data,:,Ai)
B = view(data,:,Bi)

linsolve = CachedQR(data, Ai, Bi)

@benchmark solve!($linsolve)
@benchmark $A\$B


@profview solve!(linsolve)
@profview A\B



betas = load("../../Projects/Methylation_Project/data/output/betasMatrix.rds")

mbs = fastiamb(betas; α=1e-5)


@profview fastiamb(data)

@profview_allocs fastiamb(data;parallel=false) sample_rate=0.1


n = 1000
k = 1000
data = rand(n,k)
mbs = fastiamb(data; α=0.01, parallel=false, showProgress=true, verbose=false)