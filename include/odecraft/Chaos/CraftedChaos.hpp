#pragma once

/**
 * @file Chaos/CraftedChaos.hpp
 * @brief Variational integration and Lyapunov exponents. Compiled by src/Chaos.cpp.
 *
 * Links last: builds on ODE and on every stepper.
 *
 * A variational solver integrates the original system alongside its variational equations,
 * renormalising the deviation vector every `period` time units, which yields the largest
 * Lyapunov exponent. The state it exposes is a VarState<T>: `.main`, the system state, and
 * `.variation`, the deviation vector.
 *
 * @note The variational equations need the Jacobian of the original system. With the
 *       type-erased ode_t<T> there is no autodiff to fall back on, so supplying a Jacobian is
 *       strongly recommended here; otherwise everything is finite-differenced, with steps
 *       that follow the scale of the system.
 */

#include <odecraft/DenseOde/CraftedODE.hpp>

#include "VariationalSolvers_mem_impl.hpp" // IWYU pragma: keep


namespace ode::crafted{

/// @brief Abstract variational solver: an OdeEventSolver that also reports Lyapunov data.
template<typename T>
using ChaoticEventSolver = ::ode::chaos::ChaoticEventSolver<T, SD>;

/// @brief Owning handle to a ChaoticEventSolver.
template<typename T>
using BoxedChaoticEventSolver = ::ode::chaos::BoxedChaoticEventSolver<T, SD>;

/**
 * @brief ODE driver that additionally records renormalisation times and Lyapunov values.
 *
 * Pinned to ode_t<T> for the same reason as crafted::ODE -- see the note there.
 *
 * @param ode      Rhs and (strongly recommended) Jacobian of the *original* system.
 * @param t0       Initial time.
 * @param q0       Initial state: `.main` of the original system, and `.variation` the initial
 *                 deviation vector, of the same shape.
 * @param period   Time between renormalisations of the deviation vector.
 * @param rtol     Relative error tolerance, per component of @p q0.
 * @param atol     Absolute error tolerance, per component of @p q0. Must be positive.
 * @param method   The stepper for the augmented system: its id in Steppers.
 * @see crafted::ODE for the remaining parameters.
 */
template<typename T>
class VariationalODE : public ::ode::chaos::VariationalODE<T, SD>{

public:

    using Base = ::ode::chaos::VariationalODE<T, SD>;

    // Same constructor as the base, but only for ode_t<T>, and with the stepper chosen at runtime.
    VariationalODE(
        ode_t<T> ode,
        T t0,
        VarState<T> q0,
        T period,
        VarState<T> rtol,
        VarState<T> atol,
        T min_step = 0,
        T max_step = 0,
        T stepsize = 0,
        int dir = 1,
        EventList<T, VarState<T>> events = {},
        Steppers::Id method = Steppers::id<tags::RK45>
    ) : Base(Steppers::from_stepper<Base>(method, [&]<typename S>(){
            return Base(S{}, std::move(ode), t0, std::move(q0), period, std::move(rtol), std::move(atol), min_step, max_step, stepsize, dir, std::move(events));
        })) {}

    DEFAULT_RULE_OF_FOUR(VariationalODE)
};


/**
 * @brief Construct a variational solver of the requested method.
 * @param method   Which stepper to use for the augmented system: its id in Steppers.
 * @param events   Events to monitor during integration, none of them masked; {} for none.
 * @param ode      Rhs and (strongly recommended) Jacobian of the *original* system.
 * @param t0       Initial time.
 * @param q0       Initial state: `.main` of the original system, and `.variation` the initial
 *                 deviation vector, of the same shape.
 * @param period   Time between renormalisations of the deviation vector.
 * @param rtol     Relative error tolerance, per component of @p q0.
 * @param atol     Absolute error tolerance, per component of @p q0. Must be positive.
 * @see make_event_stepper for the step-size parameters.
 */
template<typename T>
BoxedChaoticEventSolver<T> make_variational_event_solver(
    Steppers::Id method,
    EventList<T, VarState<T>> events,
    ode_t<T> ode,
    T t0,
    VarState<T> q0,
    T period,
    VarState<T> rtol,
    VarState<T> atol,
    T min_step = 0,
    T max_step = 0,
    T stepsize = 0,
    int dir = 1
);

#define ODECRAFT_EXTERN_CHAOS_FACTORY(T)                                                \
    extern template BoxedChaoticEventSolver<T> make_variational_event_solver<T>(        \
        Steppers::Id, EventList<T, VarState<T>>, ode_t<T>, T, VarState<T>, T, VarState<T>, VarState<T>, T, T, T, int);

ODECRAFT_FOR_EACH_SCALAR(ODECRAFT_EXTERN_CHAOS_FACTORY)

#undef ODECRAFT_EXTERN_CHAOS_FACTORY

} // namespace ode::crafted


/**
 * @brief Every instantiation one variational stepper needs, for one scalar type.
 *
 * @param SPEC `extern template` (header) or `template` (src unit).
 * @param CLS  The stepper class driving the augmented system, e.g. RK45, whose tag is tags::CLS.
 * @param T    Scalar type.
 *
 * As ODECRAFT_STEPPER_SET, with one more layer on each side: the solver is a VariationalSolver on a
 * DynamicEventStepper, held by a DerivedChaoticEventSolver.
 */
#define ODECRAFT_VARIATIONAL_ARGS(T)                                                                                        \
    T, ::ode::crafted::VarSD, ::ode::chaos::VariationalOdeSystem<T, ::ode::crafted::SD, ::ode::crafted::ode_t<T>>

#define ODECRAFT_VARIATIONAL_SOLVER(CLS, T)                                                                                 \
    ode::chaos::VariationalSolver<::ode::EventTag<::ode::tags::CLS>, T, ::ode::crafted::SD, ::ode::crafted::ode_t<T>>

#define ODECRAFT_VARIATIONAL_EVENT_IMPL(CLS, T)                                                                             \
    ode::detail::EventSolverImpl<ODECRAFT_VARIATIONAL_SOLVER(CLS, T), T, ::ode::crafted::VarSD, ::ode::crafted::ChaoticEventSolver<T>>

#define ODECRAFT_VARIATIONAL_SET(SPEC, CLS, T)                                                                                                   \
    SPEC class ode::BaseSolver<ODECRAFT_VARIATIONAL_SOLVER(CLS, T), ODECRAFT_VARIATIONAL_ARGS(T)>;                                               \
    SPEC class ode::CLS<ODECRAFT_VARIATIONAL_ARGS(T), ODECRAFT_VARIATIONAL_SOLVER(CLS, T)>;                                                      \
    SPEC class ode::DynamicEventStepper<::ode::tags::CLS, ODECRAFT_VARIATIONAL_ARGS(T), ODECRAFT_VARIATIONAL_SOLVER(CLS, T)>;                    \
    SPEC class ODECRAFT_VARIATIONAL_SOLVER(CLS, T);                                                                                              \
    SPEC class ode::detail::OdeSolverImpl<ODECRAFT_VARIATIONAL_SOLVER(CLS, T), T, ::ode::crafted::VarSD, ::ode::crafted::ChaoticEventSolver<T>>; \
    SPEC class ODECRAFT_VARIATIONAL_EVENT_IMPL(CLS, T);                                                                                          \
    SPEC class ode::chaos::detail::ChaoticSolverImpl<T, ::ode::crafted::SD, ODECRAFT_VARIATIONAL_EVENT_IMPL(CLS, T)>;                            \
    SPEC class ode::chaos::DerivedChaoticEventSolver<ODECRAFT_VARIATIONAL_SOLVER(CLS, T), T, ::ode::crafted::SD>;


#define ODECRAFT_DECLARE_VARIATIONAL(T, CLS) ODECRAFT_VARIATIONAL_SET(extern template, CLS, T)
#define ODECRAFT_DEFINE_VARIATIONAL(T, CLS)  ODECRAFT_VARIATIONAL_SET(template, CLS, T)

// ODECRAFT_FOR_EACH_STEPPER passes the class first
#define ODECRAFT_DECLARE_VARIATIONAL_OF(CLS, T) ODECRAFT_DECLARE_VARIATIONAL(T, CLS)

/// @brief Every stepper's variational set for one scalar, plus the driver.
#define ODECRAFT_VARIATIONAL_ALL(T)                                             \
    ODECRAFT_FOR_EACH_STEPPER(ODECRAFT_DECLARE_VARIATIONAL_OF, T)               \
    extern template class ::ode::chaos::VariationalODE<T, ::ode::crafted::SD>;


ODECRAFT_FOR_EACH_SCALAR(ODECRAFT_VARIATIONAL_ALL)



namespace ode::chaos{


// The constructors crafted::VariationalODE dispatches over, one per compiled stepper
#define ODECRAFT_VARIATIONAL_ODE_CTOR(CLS, SPEC, T)                                                 \
    SPEC VariationalODE<T, crafted::SD>::VariationalODE(                                            \
        ::ode::tags::CLS, crafted::ode_t<T>, T, crafted::VarState<T>, T, crafted::VarState<T>, crafted::VarState<T>, T, T, T, int, crafted::EventList<T, crafted::VarState<T>>);

#define ODECRAFT_EXTERN_VARIATIONAL_ODE(T) ODECRAFT_FOR_EACH_STEPPER(ODECRAFT_VARIATIONAL_ODE_CTOR, extern template, T)

ODECRAFT_FOR_EACH_SCALAR(ODECRAFT_EXTERN_VARIATIONAL_ODE)

#undef ODECRAFT_EXTERN_VARIATIONAL_ODE

} // namespace ode::chaos
