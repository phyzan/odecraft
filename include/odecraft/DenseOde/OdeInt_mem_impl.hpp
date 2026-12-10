#pragma once

#include "OdeInt.hpp"
#include <odecraft/Core/SolverFactory.hpp>
#include <odecraft/Core/VirtualBase.hpp>
#include <odecraft/Events/Events.hpp>
#include <algorithm>
#include <utility>


namespace ode{

template<typename T, typename SD>
template<typename Stepper, hasRhsFunc<T, state_t<T, SD>, rhs_t<T, SD>> OdeType>
ODE<T, SD>::ODE(Stepper /*stepper*/, OdeType ode, T t0, State q0, RealState rtol, RealRhs atol, T min_step, T max_step, T stepsize, int dir, EventList<T, State> events){
    this->init(Stepper{}, std::move(ode), std::move(t0), std::move(q0), std::move(rtol), std::move(atol), std::move(min_step), std::move(max_step), std::move(stepsize), dir, std::move(events));
}

template<typename T, typename SD>
ODE<T, SD>::ODE(BoxedSolver<T, SD, UtilPolicy::RichVirtual> stepper){
    this->init(std::move(stepper));
}

} // namespace ode
