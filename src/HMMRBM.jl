module HMMRBM

using Adapt
using ArgCheck
using Base.Math: log1p, exp
using DensityInterface
using HiddenMarkovModels
using LinearAlgebra
using Optim
using Random
using Distributions: Categorical
using RestrictedBoltzmannMachines
using StatsAPI
using StatsFuns

include("HMM/utils.jl")
include("HMM/AbstractDistributions.jl")
export Distribution
export DistributionFamily
export distribution
export family
export parameter
export baum_value_gradient

include("HMM/MultiSeqHMM.jl")
export MultiSeqHMM
export SingleSeqHMM
export inits
export loginits
export transitions
export logtransitions
export emission
export emissions
export emission_parameters
export hyperparameters
export state_count
export parent
export sequence_index

include("HMM/inference.jl")
export baum_welch_transition_update!

include("RBMDistribution/utils.jl")
include("RBMDistribution/rbm_gradients.jl")
include("RBMDistribution/RBMDistribution.jl")
export RBMEmission
export RBMEmissionFamily
include("RBMDistribution/RBMMultiDistribution.jl")
export RBMMultiEmission
export RBMMultiEmissionFamily
include("RBMDistribution/constructors.jl")

include("ConstrainedTransitions/GroupedTransitions.jl")
export GroupedTransitions
export group_count
export states_per_group

include("ConstrainedTransitions/SparseTransitions.jl")
export SparseTransitions

include("ConstrainedTransitions/AnnealedTransitions.jl")
export AnnealedTransitions

include("ConstrainedTransitions/broadcasting.jl")

include("hmm.jl")
export hmm_rbm

export MultiSeqHMM_to_group!
export MultiSeqHMM_from_group
export save_hmm
export load_hmm

"""
    MultiSeqHMM_to_group!(group, hmm; kwargs...)

Write `hmm` into an HDF5 file or group. Available after `using HDF5`.

Layout: `inits/init_s` and `transitions/trans_s` for each sequence `s`,
`emission_parameters` for the shared parameter array, `hyperparameters/<name>` for each
hyperparameter, and `info/<key>` for each keyword argument (free-form metadata).

The emission families (the RBMs) are not saved. Constrained transition matrices are
saved as dense matrices, so they load back as plain `Matrix`.
"""
function MultiSeqHMM_to_group! end
"""
    MultiSeqHMM_from_group(group; emissions)

Read a `MultiSeqHMM` written by [`MultiSeqHMM_to_group!`](@ref). `emissions` is the
vector of emission families (one per sequence, in the saved order), which the file does
not contain. Available after `using HDF5`.
"""
function MultiSeqHMM_from_group end
"""
    save_hmm(hmm, filename; kwargs...)

Write `hmm` to a new HDF5 file. Keyword arguments are stored as metadata, see
[`MultiSeqHMM_to_group!`](@ref). Available after `using HDF5`.
"""
function save_hmm end
"""
    load_hmm(filename; emissions)

Read a `MultiSeqHMM` from a file written by [`save_hmm`](@ref), using the given emission
families. Available after `using HDF5`.
"""
function load_hmm end

end
