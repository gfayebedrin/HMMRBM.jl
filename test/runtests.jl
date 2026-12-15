using Test

include("sets/utils_tests.jl")
include("sets/emission_tests.jl")
include("sets/emission_gradient_tests.jl")
include("sets/hmm_tests.jl")
include("sets/grouped_transitions_tests.jl")
include("sets/sparse_transitions_tests.jl")
include("sets/annealed_transitions_tests.jl")
include("sets/hdf5_tests.jl")
include("sets/rbm_gradients_tests.jl")
# include("sets/cuda_tests.jl")  # opt-in: needs CUDA added to the test environment
