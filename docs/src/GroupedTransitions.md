# Grouped transition matrices

`GroupedTransitions` is a transition matrix for states split into equally sized groups.
Transitions inside a group are free parameters. Transitions from a group to another
group share one probability per pair of groups. This reduces the number of parameters to
fit, and the Baum-Welch update keeps the matrix row-stochastic.

```julia
julia> trans = HMMRBM.GroupedTransitions(3, 2);  # 3 groups, 2 states each

julia> size(trans)
(6, 6)

julia> trans[1, 4]
0.16666666666666666
```

A `GroupedTransitions` can be used as a transition matrix of a `MultiSeqHMM`. Training
then updates it with the method of `HMMRBM.baum_welch_transition_update!` below, which
keeps the grouped structure.

## Constructors

```@docs
HMMRBM.GroupedTransitions
```

## Accessors

```@docs
HMMRBM.group_count
HMMRBM.states_per_group
HMMRBM.state_count(::HMMRBM.GroupedTransitions)
```

## Training support

```@docs
HMMRBM.baum_welch_transition_update!(::HMMRBM.GroupedTransitions, ::HMMRBM.GroupedTransitions, ::AbstractMatrix)
```
