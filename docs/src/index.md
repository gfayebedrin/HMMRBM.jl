# HMMRBM.jl

HMMRBM.jl fits hidden Markov models (HMMs) whose emission distributions are given by
pre-trained restricted Boltzmann machines (RBMs). It builds on
[`HiddenMarkovModels.jl`](https://gdalle.github.io/HiddenMarkovModels.jl/stable/) and
[`RestrictedBoltzmannMachines.jl`](https://cossio.github.io/RestrictedBoltzmannMachines.jl/stable/).

Each hidden state is described by a real vector `h` in the hidden-unit space of the RBM.
In that state, the observations are drawn from the RBM's visible layer with the hidden
units clamped to `h`, that is from `P(v | h)`. Training learns one such vector per state
(or a small mixture of them).

Several sequences can be fitted together. Each sequence has its own RBM, initial
distribution and transition matrix, but the hidden vectors of the states are shared, so
state `j` has the same meaning in every sequence. This requires RBMs whose hidden units
correspond to each other across sequences.

Trained models can be saved to and loaded from HDF5 files with
[HDF5.jl](https://juliaio.github.io/HDF5.jl/stable/).

## Installation

HMMRBM.jl is registered in the [BrainRegistry.jl](https://github.com/gfayebedrin/BrainRegistry.jl) registry.

To add the registry, run

```julia
using Pkg
pkg"registry add https://github.com/gfayebedrin/BrainRegistry.jl"
```

This only needs to be done once per Julia installation.

To install the package, run

```julia
using Pkg
Pkg.add("HMMRBM")
Pkg.add("HDF5") # Optional
```
