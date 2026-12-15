#pragma once

#include <algorithm>
#include <utility>

#include "OdeInt.hpp"


namespace ode{

template<typename T, typename SD>
template<typename Stepper, typename OdeSys>
ODE<T, SD>::ODE(Stepper /*stepper*/, OdeSys ode, T t0, State q0, RealState rtol, RealState atol, T min_step, T max_step, T stepsize, int dir, EventList<T, State> events){
    this->init(Stepper{}, std::move(ode), std::move(t0), std::move(q0), std::move(rtol), std::move(atol), std::move(min_step), std::move(max_step), std::move(stepsize), dir, std::move(events));
}

template<typename T, typename SD>
ODE<T, SD>::ODE(BoxedSolver<T, SD, UtilPolicy::RichVirtual> stepper){
    this->init(std::move(stepper));
}

} // namespace ode
