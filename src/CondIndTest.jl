##################################################################
# Conditional Independence Test 
##################################################################

"""
    corzeromean(x,y)

Return correlation between vectors x and y. Assumes the mean of x and y are both zero.

About twice as fast as `cor()` because we do not calculate means.
"""
function corzeromean(x,y)
    @inbounds begin
        # Initialize the accumulators
        xx = zero(first(x))
        yy = zero(first(y))
        xy = zero(xx * yy)

        @simd for i in eachindex(x, y)
            xi = x[i]
            yi = y[i]
            xx += abs2(xi)
            yy += abs2(yi)
            xy += xi * yi
        end
    end

    return xy / max(xx, yy) / sqrt(min(xx, yy) / max(xx, yy))
end


"""
    correlationTest(residualX, residualY, k=0)

Tests whether x is independent of y given Z (x ⫫ y | Z). 

NOTE: The inputs to this function are the residuals of x and y after regression onto Z. k is the number of variables in the conditioning set Z. 

Given some normality assumptions, the partial correlation ρxy·Z is zero if and only if x is conditionally independent from y given z.

H₀:  ρxy·Z = 0
Hₐ:  ρxy·Z ≠ 0

A small p-value indicates that x and y are **dependent** given Z.  
"""
function correlationTest(residualX, residualY; k=0)
    
    r = corzeromean(residualX, residualY)
    n = length(residualX)
    z = sqrt(n - 3 - k) * log((1+r)/(1-r))/2
    return 2normccdf(0,1,abs(z))
end