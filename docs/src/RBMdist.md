# RBM emission families

An `RBMEmission` is the distribution `P(v | h)` of the visible units of a fixed RBM when
the hidden units are clamped to a real vector `h`. In an HMM, `h` is the parameter of a
state. An `RBMMultiEmission` is a mixture of such distributions, with one weight and one
hidden vector per component.

## API reference

```@docs
HMMRBM.RBMEmissionFamily
HMMRBM.RBMEmission
HMMRBM.RBMMultiEmissionFamily
HMMRBM.RBMMultiEmission
HMMRBM.baum_value_gradient(::HMMRBM.RBMEmissionFamily, ::AbstractVector, ::AbstractVector)
```
