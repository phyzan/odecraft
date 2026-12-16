#include <odecraft/Steppers/RK4/CraftedRK4.hpp>

// The implementations this unit instantiates. _impl.hpp files do not include one
// another, so the translation unit names every layer it needs: the base of the
// stepper, the stepper itself, then the events on top of it.
#include <odecraft/Interpolation/Univariate/StateInterp_impl.hpp>
#include <odecraft/Core/BaseSolver/BaseSolver_impl.hpp>
#include <odecraft/Steppers/RK4/RK4_impl.hpp>
#include <odecraft/Objectives/Dynamic/DynamicEventStepper_impl.hpp>

ODECRAFT_FOR_EACH_SCALAR(ODECRAFT_DEFINE_STEPPER, RK4)
