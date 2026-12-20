#pragma once

/**
 * @file DynamicEventStepper.hpp
 * @brief Events chosen at runtime, as a layer on top of any stepper.
 *
 * DynamicEventStepper derives from a stepper and adds the events: a list of Event objects, detected
 * inside the steps of that stepper. Objective functions known at compile time have a layer of their
 * own, StaticEventStepper.
 */

#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <odecraft/Core/BaseSolver/BaseSolver.hpp>
#include <odecraft/Events/Events.hpp>


namespace ode{

/**
 * @brief The stepper with the tag Stepper, with events.
 *
 * After each step, the events that trigger inside it are located through its interpolant. The solver
 * then stops at each of them, in the order it meets them, before it takes the next step: advance()
 * moves it to the next event, or to the end of the step if there is none left. While it is at an
 * event, at_event() is true and current_event() tells which one it is.
 *
 * An event with a mask changes the state it triggers at. The integration continues from the new
 * state, so what was left of the step is dropped.
 *
 * Of the events that trigger at exactly the same time, only the first in the list counts: the others are
 * skipped at that time, and so are their masks.
 *
 * Without events it integrates exactly as the stepper alone does.
 *
 * @tparam Stepper The tag of the stepper, e.g. tags::RK45.
 * @tparam T       Scalar type for computations (e.g., double, float).
 * @tparam SD      The System Descriptor
 * @tparam OdeSys  The ODE system, an ode::OdeSystem (see define_ode_system and the other factories).
 * @tparam Derived The class deriving from this one (CRTP pattern), or void if there is none.
 */
template<typename Stepper, typename T, typename SD, typename OdeSys, typename Derived = void>
class DynamicEventStepper : public Stepper::template type<T, SD, OdeSys, GetDerived<DynamicEventStepper<Stepper, T, SD, OdeSys, Derived>, Derived>>{

    ODECRAFT_DERIVED_STEPPER;

    using Base = typename Stepper::template type<T, SD, OdeSys, GetDerived<DynamicEventStepper<Stepper, T, SD, OdeSys, Derived>, Derived>>;

public:
    using State = state_t<T, SD>;

    /// @param events The events to detect. The other arguments are those of the stepper.
    template<typename... Args>
    DynamicEventStepper(EventList<T, State> events, OdeSys ode, T t0, State q0, Args&&... args) :
        Base(std::move(ode), std::move(t0), std::move(q0), std::forward<Args>(args)...), evt_col(std::move(events)) {
        evt_col.setup(this->t_ics(), this->vector_ics(), this->direction());
    }

    DEFAULT_RULE_OF_FOUR(DynamicEventStepper)

    // ACCESSORS
    /**
     * @brief Get a reference to the event collection.
     * @return Const reference to the internal EventCollection.
     */
    const EventCollection<T, State>&   event_col() const;

    bool                        at_event(int event_idx = -1) const;

    EventState<T, State>               current_event() const{
        if (this->at_event()){
            return EventState<T, State>{
                .event = &evt_col.event(current_idx),
                .idx = current_idx,
                .is_masked = is_at_canon_event,
                .active = true,
            };
        } else {
            return EventState<T, State>{.active = false};
        }
    }

    /**
     * @brief Get the index of a named event
     * @param name Name of the event to find.
     * @return Integer index of the event with the given name, or -1 if not found.
     */
    int                         event_idx(const std::string& name) const;

    std::vector<size_t>         toEventIdx(const std::vector<std::string>& event_names) const;

    /**
     * @brief Print the current solver state to stdout.
     *
     * Includes event information in addition to the base state output.
     */
    std::ostream&               ShowState(std::ostream& out) const;

    /// @brief Current state, serving a pending immediate mask from the event collection.
    ///
    /// An immediate mask must show its transformed state as soon as the event is reported,
    /// but the ReAdjust that writes it into the new state is deferred so that the step stays
    /// interpolable for dense output. Between those two points the masked vector is read
    /// from evt_col's MaskedState, which stores it outside the solver's state buffers.
    void                        FillCurrentState(State& out) const;

    // MODIFIERS
    /// @brief Resets the solver to its initial state, clearing any event detections.
    void                        Reset();

    /**
     * @brief Advance the solver until an event is detected.
     *
     * Repeatedly calls advance() until an event triggers or the solver
     * stops (due to error or reaching a dead state).
     *
     * @param event_idx Optional indices of specific events to advance to. If empty (default), advances to the next event regardless of type.
     * @return True if an event was reached, false if the solver stopped for other reasons.
     */
    bool                        advance_to_event(const std::vector<size_t>& event_idx = {});

    /// @brief Same as advance_to_event but with a maximum time limit.
    bool                        advance_to_event(const T& tmax, const std::vector<size_t>& event_idx = {});

    bool                        advance_to_event(const std::vector<std::string>& event_names);

    bool                        advance_to_event(const T& tmax, const std::vector<std::string>& event_names);
    /// @brief Check if the solver is currently at a canon event.
    bool                        at_canon_event() const;

protected:

    /// @brief Advance implementation with event detection.
    template<typename... Args>
    bool        PerformStep(Args&&... args);

    /// @brief Re-adjustment hook for state changes at events.
    void ReAdjust(const State& new_state);

    //================= STATIC OVERRIDES ======================

    bool    RequestTimeFloor(T& out);
    //=========================================================

private:

    /// @brief Returns true if the queue was successfully advanced to the next event, updating flags, and false nothing happened.
    bool push_event_queue();

    /// @brief Collection of events being monitored.
    EventCollection<T, State>               evt_col;
    size_t                                  current_idx = 0; //index of the currently triggered event. If not at an event, this should not be accessed.
    int                                     detection_idx = -1; //index of the currently triggered event in the detection order. At the start of an event detection this is -1, at the end of the iteration it is equal to the number of detections - 1.
    bool                                    is_at_event = false;
    bool                                    is_at_canon_event = false;
    bool                                    is_event_waiting = false;

};


/**
 * @brief The tag of the stepper with the tag Stepper, with events: a DynamicEventStepper.
 *
 * It is for the classes that are built on a stepper given by its tag, to give them events, e.g.
 * VariationalSolver<EventTag<tags::RK45>, ...>. To make such a stepper itself, see getEventStepper
 * and make_event_stepper.
 */
template<typename Stepper>
struct EventTag{
    /// @brief That of the stepper, as in method(): events do not change the method.
    static constexpr std::string_view name = Stepper::name;

    template<typename T, typename SD, typename OdeSys, typename Derived = void>
    using type = DynamicEventStepper<Stepper, T, SD, OdeSys, Derived>;
};

} // namespace ode
