#include <odecraft/Steppers/CraftedSteppers.hpp>


namespace ode::crafted{

template<typename T>
BoxedEventSolver<T> make_event_stepper(
    Steppers::Id method,
    EventList<T> events,
    ode_t<T> ode,
    T t0,
    State<T> q0,
    State<T> rtol,
    State<T> atol,
    T min_step,
    T max_step,
    T stepsize,
    int dir
){
    return Steppers::make_event_stepper<T, SD>(method, std::move(events), std::move(ode), std::move(t0), std::move(q0), std::move(rtol), std::move(atol), std::move(min_step), std::move(max_step), std::move(stepsize), dir);
}


#define ODECRAFT_INSTANTIATE_SOLVER_FACTORY(T)                                  \
    template BoxedEventSolver<T> make_event_stepper<T>(                         \
        Steppers::Id, EventList<T>, ode_t<T>, T, State<T>, State<T>, State<T>, T, T, T, int);

ODECRAFT_FOR_EACH_SCALAR(ODECRAFT_INSTANTIATE_SOLVER_FACTORY)

#undef ODECRAFT_INSTANTIATE_SOLVER_FACTORY

} // namespace ode::crafted
