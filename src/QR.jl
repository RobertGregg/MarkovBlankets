
"""
    CachedQR(data::AbtractMatrix)

Stores space to solve Ax=B where where A = data[:, Ai] and B = data[:, Bi]. Ai and Bi are inputed using the solve! interface.

The QR factorization is stored in a compact form:

QRCompact = [ r11  r12  r13;     ← Upper triangle = R matrix
              v21  r22  r23;     
              v31  v32  r33;      
              v41  v42  v43 ]    ← Lower triangle = Householder vectors

This is the typical output from qr() and is the desired form for LAPACK functions. Additionally, workspaces are stored using the FastLapackInterface to avoid additional allocations from repreated factorizations.
"""
mutable struct CachedQR{M, W1, W2}

    data::M

    QRCompact::M
    QᵀB::M

    workspaceQR::W1
    workspaceQᵀB::W2

    residuals::M
end


function CachedQR(data; cacheSize = typemax(Int))

    n, k = size(data)

    QRCompact = similar(data, n, min(k, cacheSize))
    QᵀB = similar(data)
    
    workspaceQR = QRPivotedWs(QRCompact)
    
    #Multiply on the 'L'eft and 'T'ranspose Q
    workspaceQᵀB =  QROrmWs(workspaceQR, 'L', 'T', data, data)

    residuals = similar(data)

    return CachedQR(
        data,
        QRCompact,
        QᵀB,
        workspaceQR,
        workspaceQᵀB,
        residuals)
end


function Base.show(io::IO, linsolve::CachedQR)

    n,k = size(linsolve.data)
    print(io, " ")
    println(io,"$n×$k CachedQR for $(typeof(linsolve.data))")
end


"""
    solution(linsolve::CachedQR, Ai, Bi)

Return x for the problem A*x = B where A = data[:, Ai] and B = data[:, Bi]. Assumes `solve!` has already been called.
"""
solution(linsolve::CachedQR, Ai, Bi) = view(linsolve.QᵀB, axes(Ai,1), axes(Bi,1))
    
"""
    getA(linsolve::CachedQR, Ai)

Return A for the problem A*x = B where A = data[:, Ai] and B = data[:, Bi].
"""
getA(linsolve::CachedQR, Ai) = view(linsolve.data, :, Ai)

"""
    getB(linsolve::CachedQR, Bi)

Return B for the problem A*x = B  where A = data[:, Ai] and B = data[:, Bi].
"""
getB(linsolve::CachedQR, Bi) = view(linsolve.data, :, Bi)


"""
    getResiduals(linsolve::CachedQR)

Return the residuals B̂ = B-Ax for the problem A*x = B  where A = data[:, Ai] and B = data[:, Bi].
"""
getResiduals(linsolve::CachedQR, Bi) =  view(linsolve.residuals, axes(getB(linsolve, Bi))...)


"""
    x = solve!(linsolve::CachedQR, Ai, Bi)

Return x for the problem A*x = B for x where A = data[:, Ai] and B = data[:, Bi].
    """
function solve!(linsolve::CachedQR, Ai, Bi)
    
    if length(Ai) > size(linsolve.data,1)
        error("System will be underdetermined. The number of columns choosen for A needs to be less than the number of observations in the data.")
    end

    #Number of columns needed for A and B
    AiRange = axes(Ai,1)
    BiRange = axes(Bi,1)
    
    QRCompact = view(linsolve.QRCompact, :, AiRange)
    

    #Copy A from the data and store into the QRCompact matrix
    copyto!(QRCompact, getA(linsolve, Ai))
    
    #Compute the QR factorization and store into QRCompact, overwriting QRCompact
    # QR(LAPACK.geqrf!(linsolve.workspaceQR, QRCompact)...)
    QRPivoted(LAPACK.geqp3!(linsolve.workspaceQR, QRCompact)...)

    #Copy B from the data and store in QᵀB
    QᵀB = view(linsolve.QᵀB, :, BiRange)
    copyto!(linsolve.QᵀB, getB(linsolve, Bi))
    
    #Use QRCompact to get Qᵀ and multiply by B, overwriting QᵀB
    LAPACK.ormqr!(linsolve.workspaceQᵀB, 'L', 'T', QRCompact, QᵀB)
    
    #Extract the R matrix from the QRCompact
    #R is stored in the UpperTriangular, Householder vectors in the LowerTriangular
    R = UpperTriangular(view(QRCompact, AiRange, AiRange))
    
    #The solution is size(A,2) × size(B,2)
    x = view(QᵀB, AiRange, BiRange)
    
    #Compute x = QᵀB \ R
    ldiv!(R, x)

    #Finally, calculate the residuals B - Ax
    residuals = getResiduals(linsolve, Bi)

    #residuals = getB(linsolve) - getA(linsolve) * x
    T = eltype(linsolve.data)
    copyto!(residuals, getB(linsolve, Bi))
    mul!(residuals, getA(linsolve, Ai), x, -one(T), one(T))
    
    return x
end


"""
β = householderReflector(v,x)

Function to compute a Householder reflector for a vector x. 

The resulting vector is stored in v, which should be initialized as a vector the same length as x. Additionally β = 2/dot(v,v) is returned. This is useful as the Householder Matrix that performs the reflection takes the form P = I - βvvᵀ. The algorithm is adapted from Algorithm 5.1.1 in [1].

1. Golub, G. H. & Van Loan, C. F. Matrix Computations. (The Johns Hopkins University Press, Baltimore, 2013).
"""
function householderReflector(v, x)
    
    x₁ = first(x)
    σ = dot(x,x) - x₁^2
    
    if iszero(σ)
        return ifelse(x₁ ≥ 0, 0, -2)
    end
    
    μ = sqrt(x₁^2 + σ)
    
    if x₁ ≤ 0
        v₁ = x₁ - μ
    else
        v₁ = -σ/(x₁ + μ)
    end
    
    v[1] = 1
    
    #rdiv!() ?
    for i in Iterators.drop(eachindex(x),1)
        v[i] = x[i] / v₁
    end
    
    
    return 2v₁^2 / (σ + v₁^2)
end
        
        
#TODO Don't recompute the QR from scratch
# """
#     addcolumn(linsolve, column::Int, columnSetName; runSolve=true)

# Add a column to A or B and compute the new solution to Ax=b.

# The `columnSetName` needs to be either `:Ai` or `:Bi` corresponding to the columns indices stored in `linsolve`. If the column is in the other set, then it will be removed from the other set. For example, if Ai = [1,3,5] and Bi = [6,8,9] and we add column 8 to Ai, it will be removed from Bi. The new `x` can be obtained using @[ref](solution). 

# Set runSolve to not solve for the new solution.
# """
# function addcolumn(linsolve, column, columnSetName; runSolve=true)
        
#     columnSet = getproperty(linsolve, columnSetName)
        
#     #Check if column is already in columnSet
#     if insorted(column, columnSet)
#         return nothing
#     end
    
#     #If column is in the other column set, remove it 
#     otherColumnSetName = columnSetName == :Ai ? :Bi : :Ai    
#     deletecolumn(linsolve, column, otherColumnSetName; runSolve=false)
    
    
#     #Now we can add the column
#     i = searchsortedfirst(columnSet, column)
#     insert!(columnSet, i, column)
    
#     #And find the new solution
#     if runSolve
#         #If we are adding a column to Ai, then we need to recompute the QR factorization
#         solve!(linsolve, Ai, Bi)
#     end
    
#     return nothing
# end


# """
#     deletecolumn(linsolve, column::Int, columnSetName; runSolve=true)

# Delete the column from A or B and compute the new solution to Ax=b.

# The `columnSetName` needs to be either `:Ai` or `:Bi` corresponding to the columns indices stored in `linsolve`

# Set runSolve to not solve for the new solution.
# """
# function deletecolumn(linsolve, column, columnSetName; runSolve=true)
    
#     columnSet = getproperty(linsolve, columnSetName) 
    
#     #Column is not in columnSet
#     if !insorted(column, columnSet)
#         return nothing
#     end

#     i = searchsortedfirst(columnSet, column)
#     deleteat!(columnSet, i)

#     if runSolve
#         solve!(linsolve)
#     end

#     return nothing
# end





# #TODO the columns indices should  not be ordered to make QR update easier 
# function incrementQR(linsolve, column)

#     originalColumnCount = length(linsolve.Ai)

#     #Get the QRCompact matrix
#     QRCompact = view(linsolve.QRCompact, axes(linsolve.Ai)...)

#     #Copy the new column to the right of QRCompact in the buffer [QRCompact 0 Anew]
#     #We're assuming A will never have all the columns in data
#     Anew = view(linsolve.QRCompact, :, originalColumnCount+2)
#     copyto!(Anew,  view(linsolve.data,:,column))

#     #Use QRCompact to get Qᵀ and multiply by Anew, overwriting Anew
#     LAPACK.ormqr!(linsolve.workspaceQᵀB, 'L', 'T', QRCompact, Anew)


#     addcolumn(linsolve, column, :Ai; runSolve=false)

#     #Get the location for where the column is inserted
#     n = searchsortedfirst(linsolve.Ai, column)


#     #Shift the columns in QRCompact to make room for new column
#     @views copyto!(linsolve.QRCompact[:, n+1:end], linsolve.QRCompact[:, n:end-1])

#     Vnew = view(linsolve.QRCompact, :, n)
#     householderReflector(Vnew, Anew)


#     #Zero out subdiagonal of new column
# end