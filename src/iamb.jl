#The Incremental Association Markov Blanket (IAMB) algorithm
#This is the "fast" version which adds multiple top variables into the markov blanket in the hope that fewer conditional independence tests will be performed.

##################################################################
# Struct to hold data, markovBlanket, and options
##################################################################
struct DataViewer{Q,V,D,T}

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

##################################################################
# Main Function
##################################################################

"""
    fastiamb(data; α, maxMB, growthStepSize, verbose, showProgress, parallel)

The Incremental Association Markov Blanket (IAMB) algorithm. Determines a Markov Blanket for each variable in the data.

Assumes that data rows are observations and columns are variables.

Options:
    - α: significance threshold for conditional independence test.
    - maxMB: maximum size allowed for markov blanket.
    - growthStepSize: maximum number of variables added each iteration.
    - verbose: print information about status of algorithm.
    - showProgress: display a progress bar.
    - parallel: use multi-threading 
"""
function fastiamb(data::AbstractMatrix{T};
    α=0.05,
    maxMB=16,
    growthStepSize=2,
    verbose=false,
    showProgress=true,
    parallel=true
    ) where T

    #Number of variables (columns) in the data
    k = size(data,2)

    #conditional independence test using partial correlations is shift invariant, subtract the mean to avoid using an interecept term in the linear regressions
    for col in eachcol(data)
        colMean = mean(col)
        if !(colMean ≈ zero(T))
            col .-= colMean
        end
    end
    
    #Create a nice progress bar to get an ETA
    p = Progress(k; enabled=showProgress, showspeed=true)
    
    
    if parallel
        
        #TODO Use a Channel so you're not recreating dv every time, remove targetIndex from DataViewer
        return tmap(Vector{Int},1:k) do targetIndex
            next!(p)
            dv = DataViewer(data, targetIndex, α, maxMB, growthStepSize)
            GrowingPhase!(dv; verbose)
            ShrinkingPhase!(dv; verbose)
        end
        
    else
        
        return map(1:k) do targetIndex
            next!(p)
            dv = DataViewer(data, targetIndex, α, maxMB, growthStepSize)
            GrowingPhase!(dv; verbose)
            ShrinkingPhase!(dv; verbose)
        end

    end
end



##################################################################
# Growing the Markov Blanket
##################################################################

function GrowingPhase!(dv; verbose)


    #Get the initial markov blanket and return boolean to check if any variables could be added
    variableAdded = getInitialMB!(dv)

    #Return mb if no variables could be initially added
    !variableAdded && return dv

    while true

        #Adds the next set of variables to the markov blanket until no more can be added
        variableAdded = getNextMB!(dv)

        #TODO move to while condition?
        #Stopping criteria:
        #1. no new variables were added to mb
        #2. the only variable not in the Markov Blanket is the target variable
        #3. mb has reached max capacity
        if !variableAdded || isone(length(dv.notMarkovBlanket)) || isequal(length(dv.markovBlanket), dv.maxMB)
            break
        end
    end

    return dv
end

##################################################################
# Skrinking the Markov Blanket
##################################################################

function ShrinkingPhase!(dv; verbose)

    targetAndCandidateIndices = [0, dv.targetIndex]

    #Loop through all mb variables
    #Test is removing one leads to target being conditionally dependent 
    for candidateIndex in dv.markovBlanket

        targetAndCandidateIndices[1] = candidateIndex

        removeMB(dv, candidateIndex)
        
        k = length(dv.markovBlanket)
        
        solve!(dv.linsolve, dv.markovBlanket, targetAndCandidateIndices)
        residuals = getResiduals(dv.linsolve, targetAndCandidateIndices)
                
        pvalue = correlationTest(view(residuals,:,1), view(residuals,:,2); k)
        
        #If the test passed, add it back to the MB
        if pvalue < dv.α
            addMB(dv, candidateIndex)
        end
    end

    if verbose
        println("Markov Blanket for $(dv.targetIndex): $(dv.markovBlanket)")
    end

    return dv.markovBlanket
end

##################################################################
# Get the first Markov Blanket
##################################################################

function getInitialMB!(dv)
    
    variableAdded = false
   
    #Populate topCandidates
    for candidateIndex in candidateIndices(dv)

        candidate = view(dv.linsolve.data,:,candidateIndex)
        pvalue = correlationTest(target(dv), candidate)
        insertIfTopCandidate!(dv, candidateIndex, pvalue)
    end

    #Add variables to mb if significantly associated and mb is not full
    for (candidateIndex, pvalue) in dv.topCandidates
        if pvalue < dv.α && length(dv.markovBlanket) < dv.maxMB
            addMB(dv,candidateIndex)
            variableAdded = true
        end
    end
    
    empty!(dv.topCandidates)
    
    return variableAdded
end


function getNextMB!(dv)
    
    variableAdded = false
    
    #Calculate regressions for all notMarkovBlanket variables using current markovBlanket as predictor(s)
    solve!(dv.linsolve, dv.markovBlanket, dv.notMarkovBlanket)
    residuals = getResiduals(dv.linsolve, dv.notMarkovBlanket)

    #Figure out which residual columns is for the current target
    residualTargetIndex = searchsortedfirst(dv.notMarkovBlanket, dv.targetIndex)
    residualTarget = view(residuals, :, residualTargetIndex)

    #Populate topCandidates using the residuals
    for (residualCandidateIndex, candidateIndex) in enumerate(dv.notMarkovBlanket)

        if isequal(dv.targetIndex, candidateIndex)
            continue
        end

        residualCandidate = view(residuals, :, residualCandidateIndex)
        pvalue = correlationTest(residualTarget, residualCandidate; k=length(dv.markovBlanket))

        insertIfTopCandidate!(dv, candidateIndex, pvalue)
    end

    #Add variables to mb if significantly associated and mb is not full
    for (candidateIndex, pvalue) in dv.topCandidates
        if pvalue < dv.α  &&  length(dv.markovBlanket) < dv.maxMB
            addMB(dv,candidateIndex)
            variableAdded = true
        end
    end

    empty!(dv.topCandidates)

    return variableAdded

end


##################################################################
# Insert function for a "Top N" Dictionary
##################################################################

function insertIfTopCandidate!(dv, candidateIndex, pvalue)
    
    topCandidates = dv.topCandidates
    growthStepSize = dv.growthStepSize

    #Just add candidate if we are not at capacity
    if length(topCandidates) < growthStepSize
        topCandidates[candidateIndex] = pvalue
    end
    
    #Find the worst saved candidate
    p,i = findmax(topCandidates)

    #If the current candidate is better, then replace
    if pvalue < p
        delete!(topCandidates,i)
        topCandidates[candidateIndex] = pvalue
    end
end
