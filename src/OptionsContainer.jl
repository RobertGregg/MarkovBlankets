##################################################################
# Struct to hold data, markovBlanket, and options
##################################################################
mutable struct DataViewer{Q,V,D,T}

    linsolve::Q

    markovBlanket::V
    notMarkovBlanket::V
    topCandidates::D
    
    targetIndex::Int

    α::T
    maxMB::Int
    growthStepSize::Int

end


function DataViewer(data::AbstractMatrix{T}, targetIndex, α, maxMB, growthStepSize) where T
    

    markovBlanket = sizehint!(Int[],size(data,2))
    notMarkovBlanket = collect(axes(data,2))
    topCandidates = sizehint!(Dict{Int,T}(), growthStepSize)

    linsolve = CachedQR(data; cacheSize = maxMB)

    return DataViewer(
        linsolve,

        markovBlanket,
        notMarkovBlanket,
        topCandidates,

        targetIndex,

        α,
        maxMB,
        growthStepSize
        )
end


target(dv) = view(dv.linsolve.data, :, dv.targetIndex)
candidateIndices(dv) = Iterators.filter(!isequal(dv.targetIndex), dv.notMarkovBlanket)


function addMB(dv, candidate)

    insert!(dv.markovBlanket, searchsortedfirst(dv.markovBlanket, candidate), candidate)
    deleteat!(dv.notMarkovBlanket, searchsortedfirst(dv.notMarkovBlanket, candidate))
    
    return nothing
end


function removeMB(dv, candidate)
        
    insert!(dv.notMarkovBlanket, searchsortedfirst(dv.notMarkovBlanket, candidate), candidate)
    deleteat!(dv.markovBlanket, searchsortedfirst(dv.markovBlanket, candidate))

    return nothing
end