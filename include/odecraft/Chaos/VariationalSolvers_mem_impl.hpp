#pragma once

#include <odecraft/DenseOde/OdeInt_mem_impl.hpp>

#include "VariationalSolvers.hpp"


namespace ode::chaos{

template<typename Stepper, typename T, typename SD, typename OdeSys, typename Derived>
template<typename... Args>
VariationalSolver<Stepper, T, SD, OdeSys, Derived>::VariationalSolver(OdeSys ode, T t0, State q0, T period, Args&&... args) :
    Base(VariationalOdeSystem<T, SD, OdeSys>(std::move(ode)), std::move(t0), normalized_ics(std::move(q0)), std::forward<Args>(args)...),
    flag_state_(this->vector_ics()), period_(checked_period(std::move(period))) {
    this->restart();
}

template<typename Stepper, typename T, typename SD, typename OdeSys, typename Derived>
template<typename... Args>
VariationalSolver<Stepper, T, SD, OdeSys, Derived>::VariationalSolver(EventList<T, State> events, OdeSys ode, T t0, State q0, T period, Args&&... args) :
    Base(std::move(events), VariationalOdeSystem<T, SD, OdeSys>(std::move(ode)), std::move(t0), normalized_ics(std::move(q0)), std::forward<Args>(args)...),
    flag_state_(this->vector_ics()), period_(checked_period(std::move(period))) {

    //make sure there are no masked events, as they would interfere with the renormalization times.
    for (size_t i=0; i<this->event_col().size(); i++){
        if (this->event_col().event(i).is_masked()){
            throw std::runtime_error("VariationalSolver does not support masked events, as they would interfere with the renormalization times.");
        }
    }
    this->restart();
}


template<typename T, typename SD>
template<typename Stepper, typename OdeSys>
VariationalODE<T, SD>::VariationalODE(Stepper /*stepper*/, OdeSys ode, T t0, State q0, T period, RealState rtol, RealState atol, T min_step, T max_step, T stepsize, int dir, EventList<T, State> events) {
    // Must create solver BEFORE register_state(), since it accesses solver_
    this->solver_ = make_variational_event_solver<Stepper, T, SD>(std::move(events), std::move(ode), std::move(t0), std::move(q0), std::move(period), std::move(rtol), std::move(atol), std::move(min_step), std::move(max_step), std::move(stepsize), dir);

    const EventCollection<T, State>& event_coll = this->solver()->get_event_col();

    this->cached_idx_.resize(event_coll.size(), 0);
    Base::register_state();
    for (size_t i=0; i<event_coll.size(); i++){
        this->event_data_.allocate_event(event_coll.event(i).name());
    }
}


} // namespace ode::chaos
