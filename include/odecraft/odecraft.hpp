#pragma once


#include "Toolkit/Toolkit.hpp" // IWYU pragma: keep
#include "DenseOde/OdeInt_impl.hpp" // IWYU pragma: keep
#include "Core/BaseSolver/BaseSolver_impl.hpp" // IWYU pragma: keep
#include "Events/Events_impl.hpp" // IWYU pragma: keep
#include "Objectives/Dynamic/DynamicEventStepper_impl.hpp" // IWYU pragma: keep
#include "Objectives/Static/StaticEventStepper_impl.hpp" // IWYU pragma: keep
#include "OdeResult/OdeResult_impl.hpp" // IWYU pragma: keep
#include "Interpolation/MultiDim/NdInterpolator_impl.hpp" // IWYU pragma: keep
#include "Interpolation/MultiDim/Regular/Grids_impl.hpp" // IWYU pragma: keep
#include "Interpolation/MultiDim/Regular/RegularGridInterpolator_impl.hpp" // IWYU pragma: keep
#include "Interpolation/MultiDim/Scattered/Delaunay_impl.hpp" // IWYU pragma: keep
#include "Interpolation/MultiDim/Scattered/ScatteredNdInterpolator_impl.hpp" // IWYU pragma: keep
#include "Interpolation/Univariate/StateInterp_impl.hpp" // IWYU pragma: keep
#include "Interpolation/MultiDim/VectorFields/VectorFields_impl.hpp" // IWYU pragma: keep
#include "OdeSystem/Factory.hpp" // IWYU pragma: keep
#include "VectorFields/VectorFields.hpp" // IWYU pragma: keep
#include "Steppers/Steppers_impl.hpp" // IWYU pragma: keep
#include "Chaos/VariationalSolvers_impl.hpp" // IWYU pragma: keep
#include "Contracts/DenseDescriptor.hpp" // IWYU pragma: keep

/**
 * @file odecraft.hpp
 * @brief Main umbrella for the odecraft library.
 */
