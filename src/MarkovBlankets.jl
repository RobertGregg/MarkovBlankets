module MarkovBlankets

using LinearAlgebra, FastLapackInterface
using Statistics, StatsFuns
using OhMyThreads, ProgressMeter
using Base.Threads: nthreads

include("QR.jl")
include("CondIndTest.jl")
include("OptionsContainer.jl")
include("iamb.jl")

export 
    CachedQR,
    solve!,
    solution,
    getResiduals,
    householderReflector,

    corzeromean,
    correlationTest,

    fastiamb
end
