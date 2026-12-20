#pragma once

#include "Euler.hpp"

namespace ode{

namespace detail{

template<typename T, typename SD>
real_state_t<T, SD> alloc_real_state(const state_t<T, SD>& proto){
    real_state_t<T, SD> real_state;
    SD::state_dtor::resize_like(real_state, proto);
    for_each<typename SD::state_dtor>([&](T& elem){
        elem = std::numeric_limits<T>::epsilon(); // a fixed step needs no tolerances, but the base requires a positive atol
    }, real_state);
    return real_state;
}

} // namespace ode::detail


template<typename T, typename SD, typename OdeSys, typename Derived>
Euler<T, SD, OdeSys, Derived>::Euler(OdeSys ode, T t0, const State& q0, T stepsize, int dir) : Euler(std::move(ode), std::move(t0), q0, detail::alloc_real_state<T, SD>(q0), detail::alloc_real_state<T, SD>(q0), 0, 0, stepsize, dir) {}

template<typename T, typename SD, typename OdeSys, typename Derived>
Euler<T, SD, OdeSys, Derived>::Euler(OdeSys ode, T t0, State q0, RealState rtol, RealState atol, T min_step, T max_step, T stepsize, int dir) : Base(std::move(ode), std::move(t0), std::move(q0), std::move(rtol), std::move(atol), min_step, max_step, stepsize, dir), ydot_scratch_(rhs_like<T, SD>(this->vector_ics())) {
    if (stepsize == 0){
        throw std::runtime_error("The stepsize argument cannot be zero in Euler, because its step is fixed");
    }
}

template<typename T, typename SD, typename OdeSys, typename Derived>
bool Euler<T, SD, OdeSys, Derived>::SetICs(T t0, State y0, T stepsize, int direction){
    return Base::SetICs(std::move(t0), std::move(y0), stepsize == 0 ? this->stepsize() : stepsize, direction);
}

template<typename T, typename SD, typename OdeSys, typename Derived>
StepResult Euler<T, SD, OdeSys, Derived>::adapt_impl(T& t_new, T& habs_new, State& q_new, const T& t, const T& habs, const State& q){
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

template<typename T, typename SD, typename OdeSys, typename Derived>
auto Euler<T, SD, OdeSys, Derived>::local_interp_impl() const{
    return make_light_functor([](State& out, const T& t, const auto& t1, const auto& t2, const auto& y1, const auto& y2){
        return lin_interp<T, SD>(out, t, t1, t2, y1, y2);
    }, this->t_old(), this->t_new(), this->vector_old(), this->vector_new());
}


} // namespace ode
