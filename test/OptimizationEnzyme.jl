using HighDimPDE
import OptimizationBase
using Test

# Loading HighDimPDE brings in Enzyme and ChainRulesCore through SciMLSensitivity.
@test Base.get_extension(OptimizationBase, :OptimizationEnzymeExt) !== nothing
