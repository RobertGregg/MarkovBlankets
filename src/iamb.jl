#The Incremental Association Markov Blanket (IAMB) algorithm
#This is the "fast" version which adds multiple top variables into the markov blanket in the hope that fewer conditional independence tests will be performed.

#In general target refers to the variable whose markov blanket we are trying to determine and candidate refers to a variable not in the markov blanket that is being tested to see if it should be in the markov blanket. 

##################################################################
# Main Function
##################################################################

"""
    fastiamb(data; α, maxMB, growthStepSize, showProgress, parallel)

The Incremental Association Markov Blanket (IAMB) algorithm. Determines a Markov Blanket for each variable in the data.

Assumes that data rows are observations and columns are variables.

Options:
- α: significance threshold for conditional independence test.
- maxMB: maximum size allowed for markov blanket.
- growthStepSize: maximum number of variables added each iteration.
- showProgress: display a progress bar.
- parallel: use multi-threading
"""
function fastiamb(data::AbstractMatrix{T};
    α=0.05,
    maxMB=16,
    growthStepSize=2,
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

        dvType = typeof(DataViewer(rand(2,2), 1, α, maxMB, growthStepSize))

        #Use the maximum number of threads available 
        nbuffers = nthreads()

        #Create Channels based on the number of threads
        channel = Channel{dvType}(nbuffers)

        #Put the buffer into each channel
        foreach(1:nbuffers) do _
            put!(channel,  DataViewer(data, 1, α, maxMB, growthStepSize))
        end
        
        return tmap(Vector{Int},1:k) do targetIndex

            #increment the progress meter
            next!(p)

            #Take a buffer and set the target index
            dv = take!(channel)
            dv.targetIndex = targetIndex
            
            
            GrowingPhase!(dv)
            mb = ShrinkingPhase!(dv)
            
            #Put the buffer back
            put!(channel, dv)
            
            copy(mb)
        end
        
    else

        
        return map(1:k) do targetIndex
            next!(p)
            dv = DataViewer(data, targetIndex, α, maxMB, growthStepSize)
            GrowingPhase!(dv)
            mb = ShrinkingPhase!(dv)
            copy(mb)
        end

    end
end



##################################################################
# Growing the Markov Blanket
##################################################################

function GrowingPhase!(dv)


    #Get the initial markov blanket and return boolean to check if any variables could be added
    variableAdded = getInitialMB!(dv)

    #Return mb if no variables could be initially added
    !variableAdded && return dv

    while true

        #Adds the next set of variables to the markov blanket until no more can be added
        variableAdded = getNextMB!(dv)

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

function ShrinkingPhase!(dv)

    targetAndCandidateIndices = [0, dv.targetIndex]

    #Loop through all mb variables
    #Test if removing a mb variable leads to target being conditionally dependent 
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

    return dv.markovBlanket
end

##################################################################
# Get the first Markov Blanket
##################################################################

function getInitialMB!(dv)
    
    variableAdded = false
   
    #Populate topCandidates
    #There the conditioning set is empty so we can input the data directly into the correlation test
    for candidateIndex in candidateIndices(dv)

        candidate = view(dv.linsolve.data,:,candidateIndex)
        pvalue = correlationTest(target(dv), candidate)
        #Populates a dictionary (dv.topCandidates) with the candidates that have the lowest p-value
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


#This gets a little confusing because the indices of the residuals do not match the indices of the data (the markov blanket variables and target are skipped)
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
