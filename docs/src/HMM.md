# Multi-sequence hidden Markov models

A `MultiSeqHMM` holds `S` HMMs with the same `N` states. Each sequence has its own
initial distribution and transition matrix. The emission parameters are one array `θ`
whose first dimension indexes the states and which is shared by all sequences. Each
sequence turns `θ` into emission distributions through its own emission family (for RBM
emissions, its own RBM).

`hmm[s]` is a `SingleSeqHMM`, a view of sequence `s` that implements the
`HiddenMarkovModels.jl` interface, so the usual inference functions apply to it.

## Types

```@docs
HMMRBM.MultiSeqHMM
HMMRBM.SingleSeqHMM
HMMRBM.Distribution
HMMRBM.DistributionFamily
```

## Functions

```@docs
HMMRBM.inits
HMMRBM.loginits
HMMRBM.transitions
HMMRBM.logtransitions
HMMRBM.emissions
HMMRBM.emission
HMMRBM.emission_parameters
HMMRBM.hyperparameters
HMMRBM.parent
HMMRBM.sequence_index
HMMRBM.hmm_rbm
HMMRBM.distribution
HMMRBM.family
HMMRBM.parameter
HMMRBM.state_count
HMMRBM.baum_value_gradient
HMMRBM.baum_welch_transition_update!
```

## Saving

These functions are defined by a package extension, loaded with `using HDF5`
([HDF5.jl](https://juliaio.github.io/HDF5.jl/stable/)).

```@docs
HMMRBM.MultiSeqHMM_to_group!
HMMRBM.MultiSeqHMM_from_group
HMMRBM.save_hmm
HMMRBM.load_hmm
```
