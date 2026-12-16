#pragma once

#include <array>
#include <cstddef>
#include <tuple>

#include <odecraft/Core/BaseSolver/BaseSolver.hpp>

namespace ode{

template<typename T, typename Callable>
struct ObjFunData{

    Callable func;
    T ftol = 0; // tolerance for root finding (0 means machine precision)
    int dir = 0; // 0 means any direction, 1 means increasing, -1 means decreasing

};

// Explicit guides, so that ObjFunData{func, ftol} and ObjFunData{func, ftol, dir} deduce their
// types on every compiler: Clang 16 and older have no CTAD for aggregates
template<typename Callable, typename T>
ObjFunData(Callable, T) -> ObjFunData<T, Callable>;

template<typename Callable, typename T>
ObjFunData(Callable, T, int) -> ObjFunData<T, Callable>;

/*
StaticEventStepper passes itself as the Derived type to the base solver class,
and as a result it is the most derived class in the CRTP hierarchy.
That means that any class deriving from StaticEventStepper that overrides functions like `PerformStep` will not have those overrides called by the base solver class, so it is best not to override any of the base solver functions, but only extend the functionality.
*/
template<typename Stepper, typename T, typename SD, typename OdeSys, typename... ObjFun>
class StaticEventStepper : public Stepper::template type<T, SD, OdeSys, StaticEventStepper<Stepper, T, SD, OdeSys, ObjFun...>>{

    ODECRAFT_DERIVED_STEPPER;

    using Base = typename Stepper::template type<T, SD, OdeSys, StaticEventStepper<Stepper, T, SD, OdeSys, ObjFun...>>;

public:
    using State = state_t<T, SD>;
    
    static_assert((isObjFun<ObjFun, T, State> && ...), "At least one invalid objective function");

    static constexpr size_t NOBJ = sizeof...(ObjFun);

    template<typename... Args>
    StaticEventStepper(std::tuple<ObjFunData<T, ObjFun>...> funcs, OdeSys ode, T t0, State q0, Args&&... args);

    template<size_t I>
    const auto& objective() const {
        return std::get<I>(obj);
    }

    void Reset();

    bool is_at_objective() const;

    int current_objective() const;

protected:

    template<typename... Args>
    bool PerformStep(Args&&... args);

    void ReAdjust(const State& new_vector);

    bool RequestTimeFloor(T& out);

private:

    bool get_nearest_floor(T& out, size_t& idx) const;

    void cache_current_signs();

    std::array<T, NOBJ> values = {};
    std::array<int, NOBJ> cached_sign = {};
    std::array<bool, NOBJ> detected = {};
    worker_t<State> yevent_scratch;
    std::tuple<ObjFunData<T, ObjFun>...> obj;
    int current_idx = -1;
};

template<typename Stepper, typename T, typename SD, typename OdeSys, typename ObjFun>
class SingleStaticEventStepper : public StaticEventStepper<Stepper, T, SD, OdeSys, ObjFun>{

    using Base = StaticEventStepper<Stepper, T, SD, OdeSys, ObjFun>;
    using State = state_t<T, SD>;
public:

    template<typename... Args>
    SingleStaticEventStepper(ObjFunData<T, ObjFun> data, OdeSys ode, Args&&... args);

    template<typename... Args>
    SingleStaticEventStepper(ObjFun obj_fun, int event_dir, OdeSys ode, T t0, State q0, Args&&... args);

};

/// @brief The stepper with the tag Stepper, with the objectives `funcs`. The other arguments are those of the stepper.
/// There is at least one objective, so {} is an empty list of events: see the other getEventStepper.
template<typename Stepper, typename T, typename SD, typename OdeSys, typename... ObjFun, typename... Args> requires (sizeof...(ObjFun) > 0)
auto getEventStepper(std::tuple<ObjFunData<T, ObjFun>...> funcs, OdeSys ode, T t0, state_t<T, SD> q0, Args&&... args);

} // namespace ode
