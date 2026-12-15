# HMMRBM.jl

[![](https://img.shields.io/badge/docs-stable-blue.svg)](https://gfayebedrin.github.io/HMMRBM.jl/stable)
[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://gfayebedrin.github.io/HMMRBM.jl/dev)
[![Build Status](https://github.com/gfayebedrin/HMMRBM.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/gfayebedrin/HMMRBM.jl/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25241875.svg)](https://doi.org/10.5281/zenodo.25241875)

HMMRBM.jl fits hidden Markov models (HMMs) whose emission distributions are given by
pre-trained Restricted Boltzmann Machines (RBMs). Each hidden state is described by a
vector in the RBM's hidden-unit space, and emits visible configurations from the RBM
conditioned on that vector.

Several sequences can be fitted together, each with its own RBM, initial distribution and
transition matrix. The hidden vectors of the states are shared by all sequences, so a
state has the same meaning in every sequence. This needs RBMs with the same number of
hidden units whose hidden units correspond to each other.

The package builds on [HiddenMarkovModels.jl](https://github.com/gdalle/HiddenMarkovModels.jl)
and [RestrictedBoltzmannMachines.jl](https://github.com/cossio/RestrictedBoltzmannMachines.jl).

## Features
- `MultiSeqHMM`: several HMMs with shared emission parameters. `hmm[s]` is the HMM of
  sequence `s` and works with the `HiddenMarkovModels.jl` functions (`forward_backward`,
  `viterbi`, `logdensityof`, ...).
- Emissions from one hidden vector per state (`RBMEmission`), or from a mixture of hidden
  vectors per state (`RBMMultiEmission`), with an optional ℓ2 penalty on the hidden vectors.
- Baum-Welch training: closed-form updates for the initial distributions and transition
  matrices, numerical optimisation (`Optim.jl`) for the hidden vectors.
- Constrained transition matrices: `GroupedTransitions`, `SparseTransitions`,
  `AnnealedTransitions`.
- Saving and loading to HDF5 (package extension, loaded with `using HDF5`).

## Installation

HMMRBM.jl lives in the [BrainRegistry.jl](https://github.com/gfayebedrin/BrainRegistry.jl)
registry. The setup only needs to be run once per Julia installation:

```julia
using Pkg
pkg"registry add https://github.com/gfayebedrin/BrainRegistry.jl"
Pkg.add("HMMRBM")
```

To enable HDF5 serialization helpers, also install `HDF5.jl`; loading it activates the
package extension automatically.

## Quick start

```julia
using HMMRBM
using HiddenMarkovModels

# One trained RBM per sequence, all with the same number of hidden units.
rbms = [...]  # Vector of RestrictedBoltzmannMachines.RBM

# One observation sequence per RBM. A sequence is a vector of visible configurations,
# for example eachcol(V) for a matrix V of size visible units × time steps.
obs_sequences = [...]

hmm0 = hmm_rbm(rbms, 3; l2=1e-2)  # 3 states, penalty 1e-2 on the hidden vectors

hmm_est, logL = baum_welch(hmm0, obs_sequences; max_iterations=50)

emission_parameters(hmm_est)  # 3 × n_hidden: the hidden vector of each state
transitions(hmm_est)          # one 3 × 3 transition matrix per sequence
viterbi(hmm_est[1], obs_sequences[1])  # most likely state path of sequence 1
```

## Citing

If you use HMMRBM.jl in your research, please cite it with the metadata in
[CITATION.cff](CITATION.cff) (GitHub shows it under "Cite this repository").

## License

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE) for details.
