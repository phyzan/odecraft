#include <odecraft/Chaos/CraftedChaos.hpp>

// The implementations this unit instantiates. _impl.hpp files do not include one
// another, so the translation unit names every layer: the base of the stepper, the
// stepper itself, the events on top of it, then the variational layer. Only this one
// stepper is needed -- the other five are extern-declared in Chaos/CraftedChaos.hpp.
#include <odecraft/Interpolation/Univariate/StateInterp_impl.hpp>
#include <odecraft/Core/BaseSolver/BaseSolver_impl.hpp>
#include <odecraft/Steppers/BDF/BDF_impl.hpp>
#include <odecraft/Objectives/Dynamic/DynamicEventStepper_impl.hpp>
#include <odecraft/Chaos/VariationalSolvers_impl.hpp>

// Variational BDF, for every scalar type. One unit per stepper: each one compiles the whole
// BDF algorithm again for the augmented 2N system, so keeping them apart lets that work
// run in parallel instead of serialising into a single translation unit.

ODECRAFT_FOR_EACH_SCALAR(ODECRAFT_DEFINE_VARIATIONAL, BDF)
