#pragma once

#include "odecraft/Toolkit/Tools.hpp"
#include "Euler.hpp"

namespace ode{

namespace detail{

template<typename T, typename SD>
real_state_t<T, SD> alloc_real_state(const state_t<T, SD>& proto){
    real_state_t<T, SD> real_state;
    SD::state_dtor::resize_like(real_state, proto);
    for_each<typename SD::state_dtor>([&](T& elem){
        elem = 0;
    }, real_state);
    return real_state;
}

template<typename T, typename SD>
real_rhs_t<T, SD> alloc_real_rhs(const state_t<T, SD>& proto){
    real_rhs_t<T, SD> real_rhs;
    SD::resize_like(real_rhs, proto);
    for_each<typename SD::rhs_dtor>([&](T& elem){
        elem = 0;
    }, real_rhs);
    return real_rhs;
}

} // namespace ode::detail


template<typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
Euler<T, SD, OdeType, SP, Derived>::Euler(OdeType ode, T t0, const State& q0, T stepsize, int dir, EventList<T, State> events) : Base(std::move(ode), std::move(t0), q0, detail::alloc_real_state<T, SD>(q0), detail::alloc_real_rhs<T, SD>(q0), 0, 0, stepsize, dir, std::move(events)), ydot_scratch_(rhs_like<SD>(q0)) {}

template<typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
Euler<T, SD, OdeType, SP, Derived>::Euler(OdeType ode, T t0, State q0, RealState rtol, RealRhs atol, T /*min_step*/, T /*max_step*/, T stepsize, int dir, EventList<T, State> events) : Base(std::move(ode), std::move(t0), std::move(q0), std::move(rtol), std::move(atol), 0, 0, stepsize, dir, std::move(events)), ydot_scratch_(rhs_like<SD>(this->vector_ics())) {}

template<typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
StepResult Euler<T, SD, OdeType, SP, Derived>::adapt_impl(T& t_new, T& habs_new, State& q_new, const T& t, const T& habs, const State& q){
    const T h = habs * this->direction();
    t_new = t + h;
    habs_new = habs;

    decltype(auto) f = ydot_scratch_.get();
    this->rhs(f, t, q);
    mixed_for_each<SD>([&h](value_t<T, SD>& qi_new, const value_t<T, SD>& qi, const value_t<T, SD>& fi){
        qi_new = qi + fi * h;
    }, std::forward_as_tuple(q_new, q), std::forward_as_tuple(f));
    if (!all_are_finite<T, SD>(q_new)){
        return StepResult::NonFiniteError;
    }else{
        return StepResult::Success;
    }
}

template<typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
auto Euler<T, SD, OdeType, SP, Derived>::local_interp_impl() const{
    return make_light_functor([](State& out, const T& t, const auto& t1, const auto& t2, const auto& y1, const auto& y2){
        return lin_interp<T, SD>(out, t, t1, t2, y1, y2);
    }, this->t_old(), this->t_new(), this->vector_old(), this->vector_new());
}


} // namespace ode
