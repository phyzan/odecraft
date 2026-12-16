#include <odecraft/Steppers/DOPRI/RK45/CraftedRK45.hpp>

// The implementations this unit instantiates. _impl.hpp files do not include one another, so
// the translation unit names every layer it needs: the base of the stepper, the explicit-RK
// machinery RK45 shares with the other Dormand-Prince steppers, RK45 itself, then the events
// on top of it.
#include <odecraft/Interpolation/Univariate/StateInterp_impl.hpp>
#include <odecraft/Core/BaseSolver/BaseSolver_impl.hpp>
#include <odecraft/Steppers/DOPRI/DOPRI_impl.hpp>
#include <odecraft/Steppers/DOPRI/RK45/RK45_DOPRI_impl.hpp>
#include <odecraft/Objectives/Dynamic/DynamicEventStepper_impl.hpp>

ODECRAFT_FOR_EACH_SCALAR(ODECRAFT_DEFINE_STEPPER, RK45)
