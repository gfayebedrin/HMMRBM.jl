"""
    Distribution

An emission distribution of one hidden state. Subtypes must implement:
- `family(::T)::DistributionFamily{T} where T<:Distribution`
- `parameter(::T) where T<:Distribution`
- `Random.rand(::AbstractRNG, dist::T) where T<:Distribution`
- `DensityInterface.logdensityof(dist::T, obs) where T<:Distribution`
"""
abstract type Distribution end

"""
    DistributionFamily{T<:Distribution}

A parametric family of emission distributions: it fixes everything except the parameter
that is learned and shared across sequences. In HMMRBM a family holds one sequence's RBM,
and the parameter is a state's hidden vector. Subtypes must implement:
- `distribution(::DistributionFamily{T}, parameter)::T where T<:Distribution`
- `baum_value_gradient(family::DistributionFamily, obs_seq, γ)`, see
  [`baum_value_gradient`](@ref).
"""
abstract type DistributionFamily{T<:Distribution} end

"""
    distribution(family, parameter)

Return the member of `family` with the given `parameter`.
"""
function distribution end

"""
    family(dist)

Return the family that `dist` belongs to.
"""
function family end

"""
    parameter(dist)

Return the parameter of `dist` within its family. Training updates this array in place.
"""
function parameter end

"""
    baum_value_gradient(dist, obs_seq, γ)

Objective of the emission step of Baum-Welch for one state and one sequence.

`γ` holds the posterior probabilities of the state at each time step of `obs_seq`. The
objective is `x ↦ sum(γ[t] * logdensityof(distribution(family, x), obs_seq[t]))`, minus any
penalty on `x`, and is to be maximised. The objectives of all sequences are summed before
optimising, because the parameter is shared.

Returns `(f, grad!)`, where `f(x)` is the objective at `x` and `grad!(∇, x)` writes its
gradient into `∇`.

When Julia runs with several threads, the states are fitted in parallel, so
functions returned by different calls must not share mutable state.
"""
function baum_value_gradient end
baum_value_gradient(dist::Distribution, obs_seq, γ) = baum_value_gradient(family(dist), obs_seq, γ)
