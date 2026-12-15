"""
    struct SingleSeqHMM{T,I<:Integer} <: AbstractHMM

The HMM of one sequence of a `MultiSeqHMM`, as a `HiddenMarkovModels.AbstractHMM`. It is a
view: it holds the parent and the sequence index, and reads all parameters from the parent.
"""
struct SingleSeqHMM{T,I<:Integer} <: AbstractHMM
    parent::T
    sequence_index::I
end

"""
    struct MultiSeqHMM{T,F,AV,AM,Aθ} <: AbstractVector{SingleSeqHMM{MultiSeqHMM{T,F,AV,AM,Aθ},Int}}

A set of HMMs, one per observed sequence, with the same number of states and shared
emission parameters. Each sequence `s` has its own initial distribution, transition matrix
and emission family. The emission distribution of state `j` in sequence `s` is
`distribution(emissions[s], selectdim(θ, 1, j))`, so state `j` means the same thing in
every sequence even when the families differ (for example one RBM per recording).

`hmm[s]` is the `SingleSeqHMM` of sequence `s`, which can be used with the functions of
`HiddenMarkovModels.jl`.

`F` is the emission family type, see [`DistributionFamily`](@ref).
"""
struct MultiSeqHMM{T,F,AV,AM,Aθ} <: AbstractVector{SingleSeqHMM{MultiSeqHMM{T,F,AV,AM,Aθ},Int}}
    inits::Vector{AV}
    loginits::Vector{AV}
    transitions::Vector{AM}
    logtransitions::Vector{AM}
    emissions::Vector{F}
    θ::Aθ
    hyperparameters::NamedTuple

    """
        MultiSeqHMM(inits, transitions, emissions, θ, hyperparameters=(;))

    With `S` sequences and `N` states:
    - `inits`: `S` probability vectors of length `N`.
    - `transitions`: `S` row-stochastic `N × N` matrices (row = current state).
    - `emissions`: `S` emission families.
    - `θ`: shared emission parameters, with first dimension `N`. Slice `j` along the first
      dimension is the parameter of state `j`.
    - `hyperparameters`: a `NamedTuple` (RBM emissions need `l2`).

    The log versions of `inits` and `transitions` are computed here and kept in sync by
    training.
    """
    function MultiSeqHMM(
        inits::Vector{AV},
        transitions::Vector{AM},
        emissions::Vector{F},
        θ::Aθ,
        hyperparameters::NamedTuple=(;)
    ) where {T<:Real,F<:DistributionFamily,AV<:AbstractVector{T},AM<:AbstractMatrix{T},Aθ<:AbstractArray{T}}

        number_of_submodels = length(inits)
        @argcheck number_of_submodels == length(transitions) "Number of inits and transitions must match"
        @argcheck number_of_submodels == length(emissions) "Number of inits, transitions, and emissions must match"

        Ns = Int[]
        for (s, (π, A_mat)) in enumerate(zip(inits, transitions))
            nA, mA = size(A_mat)
            @argcheck nA == mA "Transition matrix $s must be square, got $nA×$mA"
            @argcheck length(π) == nA "Init vector $s length $(length(π)) ≠ transition size $nA"
            push!(Ns, nA)
        end

        N = Ns[1]
        @argcheck all(Ns .== N) "Sequences have inconsistent number of states: $(Ns)"
        @argcheck size(θ, 1) == N "θ first dimension $(size(θ,1)) must match number of states $N"

        @argcheck eltype(first(inits)) == eltype(first(transitions)) == eltype(θ) "Element types of inits, transitions, θ must match"
        @argcheck typeof(first(inits)) <: AbstractArray && typeof(first(transitions)) <: AbstractArray "Init and transition arrays must be concrete AbstractArrays"

        for (s, π) in enumerate(inits)
            @argcheck HiddenMarkovModels.valid_prob_vec(π) "Init vector $s is not a valid probability vector"
        end
        for (s, A_mat) in enumerate(transitions)
            @argcheck HiddenMarkovModels.valid_trans_mat(A_mat) "Transition matrix $s is not a valid transition matrix"
        end

        loginits = [log.(π) for π in inits]
        logtransitions = [log.(trans) for trans in transitions]

        return new{T,F,AV,AM,Aθ}(inits, loginits, transitions, logtransitions, emissions, θ, hyperparameters)
    end
end


"""
    inits(hmm::MultiSeqHMM)

Initial state distributions, one vector per sequence.
"""
inits(hmm::MultiSeqHMM) = hmm.inits

"""
    loginits(hmm::MultiSeqHMM)

Elementwise log of [`inits`](@ref), one vector per sequence.
"""
loginits(hmm::MultiSeqHMM) = hmm.loginits

"""
    transitions(hmm::MultiSeqHMM)

Transition matrices, one per sequence. Entry `(i, j)` is the probability of going from state `i` to state `j`.
"""
transitions(hmm::MultiSeqHMM) = hmm.transitions

"""
    logtransitions(hmm::MultiSeqHMM)

Elementwise log of [`transitions`](@ref), one matrix per sequence.
"""
logtransitions(hmm::MultiSeqHMM) = hmm.logtransitions

"""
    emissions(hmm::MultiSeqHMM)

Emission families, one per sequence.
"""
emissions(hmm::MultiSeqHMM) = hmm.emissions

"""
    emission_parameters(hmm)

The emission parameters shared by all sequences, as one array whose first dimension
indexes the states. For RBM emissions this is `n_states × n_hidden` (one hidden vector per
state), or `n_states × n_mix × (n_hidden + 1)` for mixtures (see [`RBMMultiEmission`](@ref)).
"""
emission_parameters(hmm::MultiSeqHMM) = hmm.θ

"""
    hyperparameters(hmm)

The `NamedTuple` of hyperparameters, for example `(; l2)` for RBM emissions.
"""
hyperparameters(hmm::MultiSeqHMM) = hmm.hyperparameters

"""
    state_count(hmm)

Number of hidden states.
"""
state_count(hmm::MultiSeqHMM) = size(emission_parameters(hmm), 1)

Base.size(hmm::MultiSeqHMM) = (length(inits(hmm)),)
Base.getindex(hmm::MultiSeqHMM, s::Integer) = SingleSeqHMM(hmm, Int(s))

function Adapt.adapt_structure(to, m::MultiSeqHMM)
    MultiSeqHMM(
        [adapt(to, x) for x in m.inits],
        [adapt(to, x) for x in m.transitions],
        [adapt(to, x) for x in m.emissions],
        adapt(to, m.θ),
        m.hyperparameters,
    )
end

function DensityInterface.logdensityof(hmm::MultiSeqHMM)
    sum(logdensityof.(hmm))
end

function HiddenMarkovModels.valid_hmm(hmm::MultiSeqHMM)
    all(HiddenMarkovModels.valid_hmm, hmm)
end

function SingleSeqHMM(
    parent::MultiSeqHMM,
    sequence_index::I
) where {I<:Integer}

    S = length(parent)
    @argcheck 1 <= sequence_index <= S "sequence_index $sequence_index out of bounds (1 ≤ index ≤ $S)"

    return SingleSeqHMM{typeof(parent),I}(parent, sequence_index)
end

"""
    parent(hmm::SingleSeqHMM)

The `MultiSeqHMM` that `hmm` is a view of.
"""
parent(hmm::SingleSeqHMM) = hmm.parent

"""
    sequence_index(hmm::SingleSeqHMM)

Index of the sequence of `hmm` within its parent.
"""
sequence_index(hmm::SingleSeqHMM) = hmm.sequence_index

"""
    emission(hmm::SingleSeqHMM)

Emission family of the sequence of `hmm`.
"""
emission(hmm::SingleSeqHMM) = emissions(parent(hmm))[sequence_index(hmm)]

emission_parameters(hmm::SingleSeqHMM) = emission_parameters(parent(hmm))

hyperparameters(hmm::SingleSeqHMM) = hyperparameters(parent(hmm))

state_count(hmm::SingleSeqHMM) = state_count(parent(hmm))

function HiddenMarkovModels.initialization(hmm::SingleSeqHMM)
    return inits(parent(hmm))[sequence_index(hmm)]
end

function HiddenMarkovModels.log_initialization(hmm::SingleSeqHMM)
    return loginits(parent(hmm))[sequence_index(hmm)]
end

function HiddenMarkovModels.transition_matrix(hmm::SingleSeqHMM)
    return transitions(parent(hmm))[sequence_index(hmm)]
end

function HiddenMarkovModels.log_transition_matrix(hmm::SingleSeqHMM)
    return logtransitions(parent(hmm))[sequence_index(hmm)]
end

function HiddenMarkovModels.obs_distributions(hmm::SingleSeqHMM)
    θ = emission_parameters(parent(hmm))
    return [
        distribution(
            emissions(parent(hmm))[sequence_index(hmm)],
            selectdim(θ, 1, s)
        )
        for s in 1:size(θ, 1)
    ]
end
