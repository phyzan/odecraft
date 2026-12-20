#pragma once

/**
 * @file Events.hpp
 * @brief Event detection system for ODE integration.
 *
 * This file defines the event detection infrastructure used during ODE solving.
 * Events can trigger at specific times, periodic intervals, or when a user-defined
 * function crosses zero. Events also support masking (state transformation at trigger).
 *
 * Class hierarchy:
 * - Event<T, State>: Abstract interface for all events
 * - EventBase<Derived, ...>: CRTP base with common implementation
 *   - PreciseEvent<T, State, ...>: Zero-crossing detection with bisection
 *   - PeriodicEvent<T, State, ...>: Fixed-interval temporal events
 * - EventCollection<T, State>: Container managing multiple events
 */

#include <odecraft/Toolkit/Scratch.hpp>
#include <odecraft/Toolkit/Tools.hpp>
#include <odecraft/Toolkit/Vector.hpp>

namespace ode {

using pbox::owner;

template<typename T, typename State>
class Event;

template<typename T, typename State>
using BoxedEvent = pbox::Box<Event<T, State>>;

template<typename T, typename State>
using EventList = Vector<BoxedEvent<T, State>>;

// ============================================================================
// DECLARATIONS
// ============================================================================
struct EventOptions{
    std::string name;
    int max_events=-1;
    bool terminate=false;
    int period=1;
};


/**
 * @brief Abstract interface for ODE integration events.
 *
 * Events are triggered during integration when certain conditions are met.
 * They record when an event has occurred, and can optionally transform the state vector at the event time.
 *
 * @tparam T Scalar type for computations.
 */
template<typename T, typename State>
class Event{

public:

    virtual ~Event() = default;

    // ACCESSORS

    /// @brief Get the unique name of this event.
    virtual const std::string&          name() const = 0;

    /// @brief Check if this event has a mask function that transforms the state.
    virtual bool                        is_masked() const = 0;

    /// @brief Check if the masked (transformed) state is delayed, showing only the original.
    virtual bool                        mask_delayed() const = 0;

    /**
     * @brief Apply the mask transformation to a state.
     * @param[out] out Output state for transformed state.
     * @param[in]  t   Time at which to apply mask.
     * @param[in]  q   Input state to transform.
     */
    virtual void                        apply_mask(State& out, const T& t, const State& q) const = 0;

    /// @brief Get the number of times this event has been triggered.
    virtual size_t                      counter() const = 0;

    /// @brief Get the integration direction (+1 forward, -1 backward).
    virtual int                         direction() const = 0;

    /// @brief If the last locate() call returned true.
    virtual bool                        is_located() const = 0;
    
    /// @brief Create a dynamically allocated copy of this event.
    virtual std::unique_ptr<Event<T, State>>   clone() const = 0;


    // MODIFIERS

    /**
     * @brief Initialize the event for use with a solver.
     * @param t_start  Starting time of integration.
     * @param n_sys    Size of the ODE system.
     * @param direction Integration direction (+1 or -1).
     */
    virtual void setup(T t_start, const State& state, int direction) = 0;

    /**
     * @brief Attempt to locate when this event triggers between two states.
     * @param out    Output time of event trigger.
     * @param t_old  Time at the start of the interval.
     * @param t_new  Time at the end of the interval.
     * @param q_old  State vector at t_old.
     * @param q_new  State vector at t_new.
     * @param interp Interpolation object for intermediate states.
     * @return True if event was detected in the interval.
     */
    virtual bool locate(T& out,
        const T& t_old,
        const T& t_new,
        const State& q_old,
        const State& q_new,
        const interp_t<T, State>& interp) = 0;

    /// @brief Register the event after it has been located. If the last locate() returned True, this finalizes
    /// the event detection and returns true. Otherwise returns false and nothing happens.
    virtual bool lock() = 0;

    /// @brief Reset the event to its initial state, starting again from t_start
    virtual void reset(T t_start, int direction = 0) = 0;
};


/// @brief The base of EventBase: it derives from the Event interface, and holds the default of locate_impl.
template<typename T, typename State>
class EventHook : public Event<T, State>{

protected:

    /**
     * @brief Locate when event triggers in an interval (must be overridden).
     * @param[out] t      Output time of event trigger.
     * @param[in]  t_old  Time at interval start.
     * @param[in]  t_new  Time at interval end.
     * @param[in]  q_old  State vector at t_old.
     * @param[in]  q_new  State vector at t_new.
     * @param[in]  f Interpolation function (State& out, const T& t) -> void to compute state at intermediate times (for masked events).
     * @return True if event was found in interval.
     */
    template<isStateInterp<T, State> Callable>
    auto locate_impl(T& /*t*/,
        const T& /*t_old*/,
        const T& /*t_new*/,
        const State& /*q_old*/,
        const State& /*q_new*/,
        Callable&& /*f*/) const {
        static_assert(sizeof(T) == 0, "EventHook::locate_impl not implemented");
    }
};


/**
 * @brief CRTP base class implementing the Event interface.
 *
 * Provides common functionality for all event types including state management,
 * masking, and registration. Derived classes implement locate_impl() to define
 * when the event triggers. Methods follow the naming
 * contract in Core/BaseSolver/BaseSolver.hpp.
 *
 * @tparam Derived The derived event class (CRTP pattern).
 * @tparam T       Scalar type for computations.
 */
template<typename Derived, typename T, typename State, typename MaskFunc>
class EventBase : public EventHook<T, State>{

public:

    // ------------------------------ ACCESSORS -----------------------------------

    /// @brief Get the event name.
    const std::string&      name() const override;

    /// @brief Check if this event has a mask function.
    bool                    is_masked() const override;

    /// @brief Check if the mask is delayed (showing original state until mask is applied).
    bool                    mask_delayed() const override;

    /**
     * @brief Apply the mask transformation to a state.
     * 
     * @param out Output state
     * @param t time
     * @param q input state
     * @throws std::runtime_error if the event has no mask
     */
    void                    apply_mask(State& out, const T& t, const State& q) const override;

    /// @brief Get the trigger count.
    size_t                  counter() const override;

    /// @brief Clone this event.
    std::unique_ptr<Event<T, State>> clone() const override;

    /// @brief Get the integration direction.
    int                     direction() const override;

    /// @brief Check if event was located in last detection pass.
    bool                    is_located() const override;

    /// @brief Get the integration start time.
    const T&                t_start() const;

    // ------------------------------ MODIFIERS -----------------------------------

    /**
     * @brief Initialize event for use with solver.
     * 
     * @param t_start Starting time of event detection
     * @param proto Starting state at t_start
     * @param direction Detection direction (+/- 1)
     * @throws std::domain_error if the direction is not 1 or -1
     */
    void                    setup(T t_start, const State& state, int direction) override;

    /// @brief Attempt to locate event in an interval. `f(State& out, T t) -> void`fills the state at time t.
    template<isStateInterp<T, State> Callable>
    bool                    locate_state(T& out,
        const T& t_old,
        const T& t_new,
        const State& q_old,
        const State& q_new,
        Callable&& f);

    /// @brief Attempt to locate event in an interval.
    bool                    locate(T& out,
        const T& t_old,
        const T& t_new,
        const State& q_old,
        const State& q_new,
        const interp_t<T, State>& interp) override;

    /// @brief Register the event after location.
    bool                    lock() override;

    /// @brief Reset to initial state, starting again from t_start.
    void                    reset(T t_start, int direction = 0) override;

protected:

    /**
     * @brief Construct an unmasked event. Only available when there is no mask type to supply.
     * @param name      Unique event name.
     */
    EventBase(std::string name) requires std::is_same_v<MaskFunc, std::nullptr_t>;

    /**
     * @brief Construct an event with optional mask.
     * @param name      Unique event name.
     * @param mask      Optional mask function to transform state at trigger.
     * @param delay_mask If true, delay the application of the mask, showing the unfiltered state until the event has been processed.
     */
    EventBase(std::string name, MaskFunc mask, bool delay_mask);

    DEFAULT_RULE_OF_FOUR(EventBase)

    // locate_impl(), which derived classes must implement, is declared in EventHook

    // ============= STATIC OVERRIDE (OPTIONAL) ================

    /// @brief Called when event is registered. Override to add custom logic.
    void Register();

    /// @brief Called on reset. Override to reset derived state.
    void Reset(int direction);
    
    //==========================================================

private:
    std::string             name_;
    T                       start_;
protected:
    /// @brief Auxiliary state for intermediate calculations.
    worker_t<State>         y_scratch_;
    
private:
    MaskFunc                mask_;
    size_t                  counter_ = 0;
    int                     direction_ = 0; //+1 forward, -1 backward
    bool                    delay_mask_ = false;
    bool                    is_setup_ = false;
    bool                    is_located_ = false;

};


/**
 * @brief Event triggered when a user function crosses zero.
 *
 * Uses bisection to precisely locate the time when the objective function
 * crosses zero. The crossing direction can be specified to trigger only
 * on increasing, decreasing, or any crossing.
 *
 * @tparam T       Scalar type for computations.
 * @tparam Derived Optional derived class for further CRTP extension.
 */
template<typename T, typename State, isObjFun<T, State> Target, typename MaskFunc = std::nullptr_t, typename Derived = void>
class PreciseEvent : public EventBase<GetDerived<PreciseEvent<T, State, Target, MaskFunc, Derived>, Derived>, T, State, MaskFunc>{

    using Base = EventBase<GetDerived<PreciseEvent<T, State, Target, MaskFunc, Derived>, Derived>, T, State, MaskFunc>;
    friend Base;

public:

    /**
     * @brief Construct a zero-crossing event.
     * @param name      Unique event name.
     * @param objfun    Objective function: triggers when this crosses zero.
     * @param event_tol Tolerance for bisection root finding.
     * @param dir       Crossing direction: +1 (increasing), -1 (decreasing), 0 (any).
     */
    PreciseEvent(
        std::string name,
        Target objfun,
        T event_tol=1e-20,
        int dir=0
    ) requires std::is_same_v<MaskFunc, std::nullptr_t>;

    /**
     * @brief Construct a zero-crossing event.
     * @param name      Unique event name.
     * @param objfun    Objective function: triggers when this crosses zero.
     * @param event_tol Tolerance for bisection root finding.
     * @param dir       Crossing direction: +1 (increasing), -1 (decreasing), 0 (any).
     * @param mask      Mask function to transform state at trigger.
     * @param delay_mask If true, delay the application of the mask, showing the unfiltered state until the event has been processed.
     */
    PreciseEvent(
        std::string name,
        Target objfun,
        T event_tol,
        int dir,
        MaskFunc mask,
        bool delay_mask=false
    );

    /// @brief Evaluate the objective function at given time and state.
    T    obj_fun(const T& t, const State& q) const;

    /// @brief Get the required sign change direction (+1, -1, or 0).
    int  sign_change_dir() const;

protected:

    /// @brief Locate zero crossing using bisection.
    template<isStateInterp<T, State> Callable>
    bool locate_impl(T& t,
        const T& t_old,
        const T& t_new,
        const State& q_old,
        const State& q_new,
        Callable&& f) const;

    Target  target = nullptr;      ///< Objective function to monitor.
    int     crossing_dir = 1;        ///< Required crossing direction.
    T       ftol;           ///< Bisection tolerance.

};


/**
 * @brief Event triggered at regular time intervals.
 *
 * Fires at times t_start + n*period for n = 1, 2, 3, ...
 * This is a temporal event (state-independent).
 *
 * It fires at most once per step: if a step is longer than the period, only the first of its
 * times in that step counts, and the others are skipped. To catch every one, keep the steps
 * no longer than the period, e.g. with max_step <= period.
 *
 * @tparam T       Scalar type for computations.
 * @tparam Derived Optional derived class for further CRTP extension.
 */
template<typename T, typename State, typename MaskFunc = std::nullptr_t, typename Derived = void>
class PeriodicEvent : public EventBase<GetDerived<PeriodicEvent<T, State, MaskFunc, Derived>, Derived>, T, State, MaskFunc>{

    using Base = EventBase<GetDerived<PeriodicEvent<T, State, MaskFunc, Derived>, Derived>, T, State, MaskFunc>;
    friend Base;

public:

    /**
     * @brief Construct a periodic event.
     * @param name      Unique event name.
     * @param period    Time interval between triggers: positive, or it throws.
     */ 
    PeriodicEvent(std::string name, T period) requires std::is_same_v<MaskFunc, std::nullptr_t>;


    /**
     * @brief Construct a periodic event.
     * @param name      Unique event name.
     * @param period    Time interval between triggers: positive, or it throws.
     * @param mask      Mask function to transform state at trigger.
     * @param delay_mask If true, delay the application of the mask, showing the unfiltered state until the event has been processed.
     */ 
    PeriodicEvent(
        std::string name,
        T period,
        MaskFunc mask,
        bool delay_mask=false
    );

    /// @brief Get the period (time between triggers).
    const T&    period() const;

protected:

    /// @brief Compute time of n-th trigger.
    T           get_t(size_t n) const;

    /// @brief Locate next periodic trigger in interval.
    template<isStateInterp<T, State> Callable>
    bool        locate_impl(T& t,
        const T& t_old,
        const T& t_new,
        const State& q_old,
        const State& q_new,
        Callable&& f) const;

    /// @brief Update period counter on registration.
    void        Register();

    /// @brief Reset period counter.
    void        Reset(int direction);

private:

    // The period, which must be positive: with 0 or less the event would search for its next time forever
    static T    checked_period(T period);

    T period_;                  ///< Time interval between triggers.
    size_t n_ = 0;              ///< Current period count.
    mutable size_t n_aux_ = 0;  ///< Auxiliary counter for detection.

};


template<typename T, typename State>
struct MaskedState{
    State masked_vector;
    T time;
    size_t idx; //index of event that produced this masked state
};


template<typename T, typename State>
class EventCollection{

public:
    /// @brief Construct from vector of event pointers.
    EventCollection(EventList<T, State> evs);

    // Default constructors
    EventCollection() = default;
    EventCollection(const EventCollection& other) = default;
    EventCollection(EventCollection&& other) noexcept = default;
    EventCollection& operator=(const EventCollection& other) = default;
    EventCollection& operator=(EventCollection&& other) noexcept = default;
    ~EventCollection() = default;

    using event_t = Event<T, State>;

    // ------------------------ ACCESSORS ----------------------------

    /// @brief Get event by index.
    const event_t&          event(size_t event_idx) const;
    event_t&                event(size_t event_idx);

    T                       get_time(size_t detection_idx) const;

    const event_t*          get_event(size_t detection_idx) const;

    bool                    is_located(size_t event_idx) const;

    /// @brief Get the index of the event with the given name, or -1 if not found.
    int                     event_idx(const std::string& name) const;

    size_t                  get_event_idx(size_t detection_idx) const;

    /// @brief Get total number of events.
    size_t                  size() const;

    /// @brief Get number of events detected in last pass.
    size_t                  detection_size() const;

    /// @brief Initialize all events for use with solver.
    void                    setup(T t_start, const State& state, int direction);

    /**
     * @brief Detect all events between two states.
     *
     * Locates events, sorts by time, resolves conflicts, and prepares
     * results for iteration.
        * @param t_old Time at interval start.
        * @param t_new Time at interval end.
        * @param q_old State vector at t_old.
        * @param q_new State vector at t_new.
        * @param f Interpolation function (State& out, const T& t) -> void to compute state at intermediate times (for masked events).
     */
    template<isStateInterp<T, State> Callable>
    bool                    detect_all_between(
        const T& t_old,
        const T& t_new,
        const State& q_old,
        const State& q_new,
        Callable&& f);

    const MaskedState<T, State>*   masked_state() const;

    /// @brief Reset all events to initial state, starting again from t_start.
    void                    reset(T t_start, int direction = 0);

    std::vector<EventOptions> validate_events(const std::vector<EventOptions>& options) const;

private:


    std::unordered_map<std::string, size_t> idx_of_name;    // Map from event names to indices for quick lookup.
    std::vector<owner<event_t>>             events;
    std::vector<T>                          event_times;    // Detection time of each event. If located[i] is false, this value is invalid.
    std::vector<size_t>                     detection_order;  // Indices of events sorted by detection time after detect_all_between() is called.
    std::vector<bool>                       located;
    MaskedState<T, State>                   masked_data;
    worker_t<State>                         y_scratch_;    // Auxiliary state for intermediate calculations during detection.
    size_t                                  detections = 0;
    bool                                    has_masked_state = false;
};


template<typename T, typename State>
struct EventState{
    const Event<T, State>* event = nullptr; // Pointer to the event that triggered, or nullptr if no event is active
    size_t idx = 0; //index of the event in the event collection. garbage if the event is not active
    bool is_masked = false;
    bool active = false; //true if the solver is currently at this event

    inline operator bool() const{ return active; }
};


template<typename T, typename State, isObjFun<T, State> Target>
inline BoxedEvent<T, State> make_precise_event(std::string name, Target obj_fun, T event_tol=1e-20, int dir=0){
    return pbox::make_box<PreciseEvent<T, State, Target>>(std::move(name), std::move(obj_fun), std::move(event_tol), dir);
}

template<typename T, typename State, isObjFun<T, State> Target, isMaskFunc<T, State> MaskFunc>
inline BoxedEvent<T, State> make_precise_event(std::string name, Target obj_fun, T event_tol, int dir, MaskFunc mask, bool delay_mask=false){
    return pbox::make_box<PreciseEvent<T, State, Target, MaskFunc>>(
        std::move(name),
        std::move(obj_fun),
        std::move(event_tol),
        dir,
        std::move(mask),
        delay_mask
    );
}


template<typename T, typename State>
inline BoxedEvent<T, State> make_periodic_event(std::string name, T period){
    return pbox::make_box<PeriodicEvent<T, State>>(std::move(name), std::move(period));
}

template<typename T, typename State, isMaskFunc<T, State> MaskFunc>
inline BoxedEvent<T, State> make_periodic_event(std::string name, T period, MaskFunc mask, bool delay_mask=false){
    return pbox::make_box<PeriodicEvent<T, State, MaskFunc>>(
        std::move(name),
        std::move(period),
        std::move(mask),
        delay_mask
    );
}


/**
 * @brief Collect events into an EventList, in order of priority.
 *
 * If several events trigger at exactly the same time, only the first of them in the list counts. The others
 * are skipped at that time: they are not reported, and their masks are not applied. So it is up to the user
 * to list them in the order they prefer: an event whose mask must never be skipped goes first.
 */
template<typename T, typename State, typename... U, typename... V>
requires ((std::is_same_v<T, U> && std::is_same_v<State, V>) && ...)
inline EventList<T, State> make_event_list(BoxedEvent<U, V>... events){
    return make_vector<BoxedEvent<T, State>>(std::move(events)...);
}


} // namespace ode
