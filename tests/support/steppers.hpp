#pragma once

/**
 * @file steppers.hpp
 * @brief How the tests build a solver of a built-in stepper.
 */

#include "problems.hpp"
#include "settings.hpp"
#include "states.hpp"

namespace odetest {

/**
 * @brief A solver of the stepper, as the tests usually build one.
 *
 * The tolerances and the step come from `settings`. `problem` is an ode::OdeSystem, or a problem
 * that as_system turns into one, with the default scale.
 */
template<typename Stepper, typename SD, typename T, typename Problem>
auto make_solver(Problem problem, const T& t0, const state_t<T, SD>& q0, int dir = 1){
    const Settings<T> s = settings<Stepper, T>();
    return ode::getSolver<Stepper, T, SD>(as_system<SD, T>(std::move(problem), q0), t0, q0,
        uniform_like<SD, T>(q0, s.rtol), uniform_like<SD, T>(q0, s.atol), T(0), T(0), s.stepsize, dir);
}

/// @brief As make_solver, with events.
template<typename Stepper, typename SD, typename T, typename Problem>
auto make_event_solver(ode::EventList<T, state_t<T, SD>> events, Problem problem, const T& t0, const state_t<T, SD>& q0, int dir = 1, T max_step = 0){
    const Settings<T> s = settings<Stepper, T>();
    return ode::getEventStepper<Stepper, T, SD>(std::move(events), as_system<SD, T>(std::move(problem), q0), t0, q0,
        uniform_like<SD, T>(q0, s.rtol), uniform_like<SD, T>(q0, s.atol), T(0), max_step, s.stepsize, dir);
}

} // namespace odetest
