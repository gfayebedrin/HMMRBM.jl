# Sparse transition matrices

`SparseTransitions` is a transition matrix whose Baum-Welch update subtracts `λ` from
the expected count of each off-diagonal transition (clipping at a tiny positive value)
before normalising the rows. Larger values of `λ` favour self-transitions and remove rare
transitions. `λ` is a number of expected transitions, so the same value has less effect
on longer sequences.

```julia
julia> trans = HMMRBM.SparseTransitions(4, 0.2);

julia> size(trans)
(4, 4)

julia> trans[1, 4]
0.25
```

A `SparseTransitions` can be used as a transition matrix of a `MultiSeqHMM`. Training then
updates it with the method of `HMMRBM.baum_welch_transition_update!` below.

## Constructors

```@docs
HMMRBM.SparseTransitions
```

## Accessors

```@docs
HMMRBM.state_count(::HMMRBM.SparseTransitions)
```

## Training support

```@docs
HMMRBM.baum_welch_transition_update!(::HMMRBM.SparseTransitions, ::HMMRBM.SparseTransitions, ::AbstractMatrix)
```

# Annealed transition matrices

`AnnealedTransitions` is a transition matrix whose Baum-Welch update raises each row of
the usual update to the power `β` and renormalises it. `β > 1` gives sparser rows and
`β < 1` more uniform rows.

## Constructors

```@docs
HMMRBM.AnnealedTransitions
```

## Accessors

```@docs
HMMRBM.state_count(::HMMRBM.AnnealedTransitions)
```

## Training support

```@docs
HMMRBM.baum_welch_transition_update!(::HMMRBM.AnnealedTransitions, ::HMMRBM.AnnealedTransitions, ::AbstractMatrix)
```
