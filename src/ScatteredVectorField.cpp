#include <odecraft/Interpolation/MultiDim/CraftedNdInterp.hpp>

// As in src/NdInterpolators.cpp, every layer is named explicitly. The stepper and driver
// implementations are needed on top of the interpolation ones: VectorField::streamline
// builds an ODE over a closure that calls back into the field, and that system type is
// compiled nowhere else, so the solvers behind it are instantiated here.
#include <odecraft/Interpolation/Univariate/StateInterp_impl.hpp>
#include <odecraft/Interpolation/MultiDim/NdInterpolator_impl.hpp>
#include <odecraft/Interpolation/MultiDim/VectorFields/VectorFields_impl.hpp>
#include <odecraft/Core/BaseSolver/BaseSolver_impl.hpp>
#include <odecraft/Steppers/Steppers_impl.hpp>
#include <odecraft/Objectives/Dynamic/DynamicEventStepper_impl.hpp>
#include <odecraft/DenseOde/OdeInt_impl.hpp>
#include <odecraft/Interpolation/MultiDim/Scattered/Delaunay_impl.hpp>
#include <odecraft/Interpolation/MultiDim/Scattered/ScatteredNdInterpolator_impl.hpp>

ODECRAFT_ND_SCATTERED_FIELD_SET(template)
