#pragma once

/**
 * @file Core/CraftedBase.hpp
 * @brief The abstract solver interfaces every compiled stepper is reached through.
 *
 * Header-only: OdeSolver and OdeEventSolver are pure interfaces with nothing to compile, and the
 * classes that implement them are compiled with the stepper they hold. So is BaseSolver, which is
 * parameterised on the solver built on it: no two steppers could share an instantiation. Its
 * templated member functions do come in here, so that a stepper held by its concrete type still
 * accepts an arbitrary observer or checkpoint container.
 */

#include <odecraft/Events/CraftedEvents.hpp>
#include <odecraft/Objectives/Dynamic/DynamicEventStepper.hpp> // IWYU pragma: keep

#include "SolverFactory.hpp"
#include "VirtualBase.hpp"
#include "BaseSolver/BaseSolver_mem_impl.hpp" // IWYU pragma: keep


/**
 * @brief Every instantiation one stepper class needs, for one scalar type.
 *
 * @param SPEC `extern template` in a Crafted header, `template` in the matching src/ unit.
 * @param CLS  Unqualified stepper class name in namespace ode, e.g. RK45.
 * @param T    Scalar type.
 *
 * Every stepper is shipped with events, behind the OdeEventSolver interface: the solver is a
 * DynamicEventStepper, held by a DerivedEventSolver. Both are compiled along with their bases.
 */
#define ODECRAFT_STEPPER_ARGS(T) T, ::ode::crafted::SD, ::ode::crafted::ode_t<T>

#define ODECRAFT_STEPPER_SOLVER(CLS, T) ode::DynamicEventStepper<::ode::tags::CLS, ODECRAFT_STEPPER_ARGS(T)>

#define ODECRAFT_STEPPER_SET(SPEC, CLS, T)                                                                                              \
    SPEC class ode::BaseSolver<ODECRAFT_STEPPER_SOLVER(CLS, T), ODECRAFT_STEPPER_ARGS(T)>;                                              \
    SPEC class ode::CLS<ODECRAFT_STEPPER_ARGS(T), ODECRAFT_STEPPER_SOLVER(CLS, T)>;                                                     \
    SPEC class ODECRAFT_STEPPER_SOLVER(CLS, T);                                                                                         \
    SPEC class ode::detail::OdeSolverImpl<ODECRAFT_STEPPER_SOLVER(CLS, T), T, ::ode::crafted::SD, ::ode::crafted::OdeEventSolver<T>>;   \
    SPEC class ode::detail::EventSolverImpl<ODECRAFT_STEPPER_SOLVER(CLS, T), T, ::ode::crafted::SD, ::ode::crafted::OdeEventSolver<T>>; \
    SPEC class ode::DerivedEventSolver<ODECRAFT_STEPPER_SOLVER(CLS, T), T, ::ode::crafted::SD>;

/// @brief Declare a stepper's instantiations as provided by the library (Crafted headers).
/// Scalar first, so it can be driven straight from ODECRAFT_FOR_EACH_SCALAR.
#define ODECRAFT_EXTERN_STEPPER(T, CLS) ODECRAFT_STEPPER_SET(extern template, CLS, T)

/// @brief Define them (src/ units). Must appear after the matching declarations.
#define ODECRAFT_DEFINE_STEPPER(T, CLS)  ODECRAFT_STEPPER_SET(template, CLS, T)

/**
 * @brief MACRO(CLS, args...) for every stepper the compiled interface ships, by class name.
 *
 * These are the steppers of the built-in catalog ode::Steppers, the ones a Steppers::Id can
 * name: keep the two lists in step.
 */
#define ODECRAFT_FOR_EACH_STEPPER(MACRO, ...)                   \
    MACRO(Euler __VA_OPT__(,) __VA_ARGS__)                      \
    MACRO(RK4 __VA_OPT__(,) __VA_ARGS__)                        \
    MACRO(RK23 __VA_OPT__(,) __VA_ARGS__)                       \
    MACRO(RK45 __VA_OPT__(,) __VA_ARGS__)                       \
    MACRO(DOP853 __VA_OPT__(,) __VA_ARGS__)                     \
    MACRO(BDF __VA_OPT__(,) __VA_ARGS__)


namespace ode::crafted{


template<typename T>
using OdeSolver = ::ode::OdeSolver<T, SD>;

template<typename T>
using OdeEventSolver = ::ode::OdeEventSolver<T, SD>;

/// @brief Owning handle to an OdeEventSolver.
template<typename T>
using BoxedEventSolver = ::ode::BoxedEventSolver<T, SD>;

/// @brief Owning handle to a dense-output interpolant.
template<typename T, typename D = SD>
using BoxedInterp = ::ode::BoxedInterp<T, D>;

} // namespace ode::crafted
