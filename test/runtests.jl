using Revise
using MarkovBlankets
using Test
using LinearAlgebra, Statistics, Random
using BenchmarkTools
using RData, DataFrames

BLAS.set_num_threads(1)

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


#Big test example for accuracy

# Variables: A, B, C, D, E, F

# Edges:
#  A → C, B → C (collider at C)
#  C → D, A → D
#  B → E, C → E
#  D → F, E → F

#Equations
# A = ε_A
# B = ε_B
# C = 0.7A + 0.6B + ε_C
# D = 0.5C + 0.4A + ε_D
# E = 0.6C + 0.5B + ε_E
# F = 0.8D + 0.7E + ε_F

#Markov Blankets
# MB(A) = { B, C, D }
# MB(B) = { A, C, E}
# MB(C) = { A, B, D, E }
# MB(D) = { A, C, E, F }
# MB(E) = { B, C, D, F }
# MB(F) = { D, E }

function simulate_sem(n)
    A = zeros(n)
    B = zeros(n)
    C = zeros(n)
    D = zeros(n)
    E = zeros(n)
    F = zeros(n)
    
    for i in 1:n
        ε_A, ε_B, ε_C, ε_D, ε_E, ε_F = randn(6)
        
        A[i] = ε_A
        B[i] = ε_B
        C[i] = 0.7A[i] + 0.6B[i] + ε_C
        D[i] = 0.5C[i] + 0.4A[i] + ε_D
        E[i] = 0.6C[i] + 0.5B[i] + ε_E
        F[i] = 0.8D[i] + 0.7E[i] + ε_F
    end
    
    return DataFrame(A=A, B=B, C=C, D=D, E=E, F=F)
end

@testset "Conditional Independence" begin
    Random.seed!(2)
    df = simulate_sem(1000)
    mbs = fastiamb(Matrix(df); α=1e-7)

    mbsTrue = [
        [2, 3, 4],
        [1, 3, 5],
        [1, 2, 4, 5],
        [1, 3, 5, 6],
        [2, 3, 4, 6],
        [4, 5]
    ]
        
   @test all(mbs .== mbsTrue)
end