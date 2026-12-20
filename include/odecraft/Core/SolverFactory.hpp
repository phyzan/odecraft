#pragma once

/**
 * @file SolverFactory.hpp
 * @brief Makes a solver from a stepper tag, an ode system and its initial conditions.
 *
 * - getSolver<tags::RK45, T, SD>(ode, t0, q0, args...) is the solver itself, by its own type.
 * - make_stepper<tags::RK45, T, SD>(ode, t0, q0, args...) boxes it behind the OdeSolver interface.
 *
 * Those of a solver with events take the events first:
 *
 * - getEventStepper<tags::RK45, T, SD>(events, ode, t0, q0, args...)
 * - make_event_stepper<tags::RK45, T, SD>(events, ode, t0, q0, args...), behind OdeEventSolver.
 *
 * `args` are the other arguments of the constructor of the stepper. Those of the built-in ones are
 * rtol, atol, min_step, max_step, stepsize and direction, the first two of them required, and for Euler
 * and RK4, whose step is fixed, stepsize as well.
 *
 * A Catalog makes the same boxed solvers for a stepper chosen at runtime.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <odecraft/Objectives/Dynamic/DynamicEventStepper.hpp>

#include "VirtualBase.hpp"


namespace ode {

/// @brief A solver, by its own type.
template<typename Stepper, typename T, typename SD, typename OdeSys, typename... Args>
inline auto getSolver(OdeSys ode, T t0, state_t<T, SD> q0, Args&&... args){
    return typename Stepper::template type<T, SD, OdeSys>(std::move(ode), std::move(t0), std::move(q0), std::forward<Args>(args)...);
}


/// @brief A solver with events, by its own type. Given objective functions instead of a list of
/// events, it is a StaticEventStepper: see there.
template<typename Stepper, typename T, typename SD, typename OdeSys, typename... Args>
inline auto getEventStepper(EventList<T, state_t<T, SD>> events, OdeSys ode, T t0, state_t<T, SD> q0, Args&&... args){
    return DynamicEventStepper<Stepper, T, SD, OdeSys>(std::move(events), std::move(ode), std::move(t0), std::move(q0), std::forward<Args>(args)...);
}


/// @brief A solver, boxed behind the OdeSolver interface.
template<typename Stepper, typename T, typename SD, typename OdeSys, typename... Args>
inline BoxedSolver<T, SD> make_stepper(OdeSys ode, T t0, state_t<T, SD> q0, Args&&... args){
    using Solver = typename Stepper::template type<T, SD, OdeSys>;
    return pbox::make_box<DerivedOdeSolver<Solver, T, SD>>(std::move(ode), std::move(t0), std::move(q0), std::forward<Args>(args)...);
}


/// @brief A solver with events, boxed behind the OdeEventSolver interface.
template<typename Stepper, typename T, typename SD, typename OdeSys, typename... Args>
inline BoxedEventSolver<T, SD> make_event_stepper(EventList<T, state_t<T, SD>> events, OdeSys ode, T t0, state_t<T, SD> q0, Args&&... args){
    using Solver = DynamicEventStepper<Stepper, T, SD, OdeSys>;
    return pbox::make_box<DerivedEventSolver<Solver, T, SD>>(std::move(events), std::move(ode), std::move(t0), std::move(q0), std::forward<Args>(args)...);
}


/**
 * @brief A list of stepper tags, for choosing a stepper at runtime by its Id or its name.
 *
 * Any tags can be listed, those of user-defined steppers included, so a catalog is the
 * extensible counterpart of a fixed enum. ode::Steppers is the one of the built-in steppers.
 */
template<typename... Stepper>
class Catalog {
    
    template<typename /*Stepper*/>
    struct tag {};

    template<typename S, typename ReturnType, typename Callable>
    static ReturnType call_with(Callable&& callable) {
        return std::forward<Callable>(callable).template operator()<S>();
    }

    // The position of S in the list
    template<typename S>
    static constexpr size_t index_of() {
        constexpr std::array hit{std::is_same_v<tag<S>, tag<Stepper>>...};
        static_assert(std::ranges::count(hit, true) == 1, "Stepper must appear exactly once in the catalog");
        return static_cast<size_t>(std::ranges::find(hit, true) - hit.begin());
    }

public:

    /**
     * @brief The id of a stepper of this catalog, which wraps its position in the list.
     *
     * Only the catalog makes ids, through id<S> and getID, so an id always stands for one of its
     * steppers, and getName and from_stepper need no bounds check. Neither an integer nor
     * the id of another catalog converts to it: each catalog has an Id type of its own.
     */
    class Id {
        friend Catalog;

        size_t index_;

        constexpr explicit Id(size_t i) : index_(i) {}

    public:
        /// @brief The position of the stepper in the catalog.
        constexpr size_t index() const { return index_; }

        constexpr bool operator==(const Id&) const = default;
    };

    // Compile-time id of a stepper tag. For a case label, switch on index(): case id<S>.index().
    template<typename S>
    static constexpr Id id = Id(index_of<S>());

    // Runtime choice: as ode::make_stepper, for the stepper with id `which`.
    template<typename T, typename SD, typename OdeSys, typename... Args>
    static BoxedSolver<T, SD> make_stepper(Id which, OdeSys ode, T t0, state_t<T, SD> q0, Args&&... args) {
        return from_stepper<BoxedSolver<T, SD>>(which, [&]<typename S>(){
            return ::ode::make_stepper<S, T, SD>(std::move(ode), std::move(t0), std::move(q0), std::forward<Args>(args)...);
        });
    }

    // Runtime choice: as ode::make_event_stepper, for the stepper with id `which`.
    template<typename T, typename SD, typename OdeSys, typename... Args>
    static BoxedEventSolver<T, SD> make_event_stepper(Id which, EventList<T, state_t<T, SD>> events, OdeSys ode, T t0, state_t<T, SD> q0, Args&&... args) {
        return from_stepper<BoxedEventSolver<T, SD>>(which, [&]<typename S>(){
            return ::ode::make_event_stepper<S, T, SD>(std::move(events), std::move(ode), std::move(t0), std::move(q0), std::forward<Args>(args)...);
        });
    }

    // Id -> string
    static std::string_view getName(Id stepper){
        static constexpr std::array Names{Stepper::name...};
        return Names[stepper.index()];
    }

    // string -> Id
    static Id getID(std::string_view name){
        // v counts the entries before the first one with this name
        size_t v{};
        if (!((Stepper::name == name || (++v, false)) || ...)){
            throw std::invalid_argument("Unknown integrator: " + std::string(name));
        }
        return Id(v);
    }

    // Calls callable.template operator()<S>(), where S is the stepper tag with id `stepper`.
    template<typename ReturnType, typename Callable>
    static ReturnType from_stepper(Id stepper, Callable&& callable) {
        static constexpr std::array table{&call_with<Stepper, ReturnType, Callable>...};
        return table[stepper.index()](std::forward<Callable>(callable));
    }

};

} // namespace ode
