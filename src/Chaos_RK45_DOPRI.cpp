#include <odecraft/Chaos/CraftedChaos.hpp>

// The implementations this unit instantiates. _impl.hpp files do not include one another, so
// the translation unit names every layer: the base of the stepper, the shared explicit-RK
// machinery, the stepper itself, the events on top of it, then the variational layer. Only this
// one stepper is needed -- the others are extern-declared in Chaos/CraftedChaos.hpp.
#include <odecraft/Interpolation/Univariate/StateInterp_impl.hpp>
#include <odecraft/Core/BaseSolver/BaseSolver_impl.hpp>
#include <odecraft/Steppers/DOPRI/DOPRI_impl.hpp>
#include <odecraft/Steppers/DOPRI/RK45/RK45_DOPRI_impl.hpp>
#include <odecraft/Objectives/Dynamic/DynamicEventStepper_impl.hpp>
#include <odecraft/Chaos/VariationalSolvers_impl.hpp>

ODECRAFT_FOR_EACH_SCALAR(ODECRAFT_DEFINE_VARIATIONAL, RK45)
