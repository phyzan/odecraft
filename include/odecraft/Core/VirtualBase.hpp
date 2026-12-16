#pragma once

/**
 * @file VirtualBase.hpp
 * @brief The abstract interfaces a solver can be reached through, and the classes implementing them.
 *
 * The solvers themselves (the steppers, and the layers on top of them) are static: they derive from
 * no interface, and have no virtual method. An interface is implemented by a class that holds a
 * solver and forwards to it: DerivedOdeSolver for OdeSolver, DerivedEventSolver for OdeEventSolver.
 *
 * OdeEventSolver extends OdeSolver, so both classes have the methods of OdeSolver to implement. They
 * get them from detail::OdeSolverImpl, which derives from whichever interface it is given. So there
 * is no diamond: the inheritance is one line, with one OdeSolver and one solver in it,
 *
 *     OdeSolver <- OdeEventSolver <- detail::OdeSolverImpl <- detail::EventSolverImpl <- DerivedEventSolver
 *
 * An interface that extends these is implemented the same way (see Chaos/VirtualChaos.hpp).
 */

#include <concepts>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <odecraft/Events/Events.hpp>
#include <odecraft/Interpolation/Univariate/StateInterp.hpp>

#include "Status.hpp"

namespace ode {

/// @brief The interface of every solver. See BaseSolver for what each method does.
template<typename T, typename SD>
class OdeSolver{

public:
    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;
    using RealState = real_state_t<T, SD>;

    // ODE PROPERTIES
    virtual void                get_rhs(RhsState& out, const T& t, const State& q) const = 0;
    virtual void                get_jac(JacMat& out, const T& t, const State& q) const = 0;
    virtual void                get_jac(JacMat& out, const T& t, const State& q, const State& dq) const = 0;

    // ACCESSORS
    virtual const T&            get_time() const = 0;
    virtual const T&            get_new_time() const = 0;
    virtual const T&            get_old_time() const = 0;
    virtual void                get_current_vector(State& out) const = 0;
    virtual const State&        get_new_vector() const = 0;
    virtual const State&        get_old_vector() const = 0;
    virtual const T&            get_ics_time() const = 0;
    virtual const State&        get_ics_vector() const = 0;
    virtual const T&            get_stepsize() const = 0;
    virtual int                 get_direction() const = 0;
    virtual const RealState&    get_rtol() const = 0;
    virtual const RealState&    get_atol() const = 0;
    virtual const T&            get_min_step() const = 0;
    virtual const T&            get_max_step() const = 0;
    virtual size_t              get_step_count() const = 0;
    virtual bool                get_is_running() const = 0;
    virtual StepperStatus       get_status() const = 0;
    virtual std::string_view    get_message() const = 0;
    virtual bool                get_validate_ics(const T& t0, const State& q0) const = 0;
    virtual bool                get_has_valid_ics() const = 0;
    virtual std::string_view    get_method() const = 0;
    virtual BoxedInterp<T, SD>  get_state_interpolator(int bdr1, int bdr2) const = 0;
    virtual T                   get_auto_step(const T& t, const State& q) const = 0;
    virtual T                   get_auto_step() const = 0;
    virtual std::ostream&       show_state(std::ostream& out) const = 0;
    virtual std::unique_ptr<OdeSolver<T, SD>> clone() const = 0;

    // MODIFIERS
    virtual bool                do_advance() = 0;
    virtual bool                do_advance_by(T interval) = 0;
    virtual bool                do_advance_until(T time) = 0;
    virtual bool                do_advance_until(T time, const observer_t<T, State>& observer) = 0;
    virtual bool                do_advance_until(T time, const observer_t<T, State>& observer, std::span<const T> checkpoints) = 0;
    virtual BoxedInterp<T, SD>  do_interpolate_until(T time) = 0;
    virtual BoxedInterp<T, SD>  do_interpolate_until(T time, const observer_t<T, State>& observer) = 0;
    virtual void                do_reset() = 0;
    virtual bool                do_set_ics(T t0, State y0, T stepsize = 0, int direction = 0) = 0;

    virtual ~OdeSolver() = default;

protected:

    OdeSolver() = default;
    OdeSolver(const OdeSolver&) = default;
    OdeSolver(OdeSolver&&) noexcept = default;
    OdeSolver& operator=(const OdeSolver&) = default;
    OdeSolver& operator=(OdeSolver&&) noexcept = default;
};


/// @brief The interface of a solver with events. See DynamicEventStepper for what each method does.
template<typename T, typename SD>
class OdeEventSolver : public OdeSolver<T, SD>{
public:
    using State = state_t<T, SD>;
    // ACCESSORS
    virtual const EventCollection<T, State>&    get_event_col() const = 0;
    virtual int                                 get_event_idx(const std::string& name) const = 0;
    virtual bool                                get_at_event(int event_idx = -1) const = 0;
    virtual EventState<T, State>                get_current_event() const = 0;
    virtual bool                                get_at_canon_event() const = 0;
    // MODIFIERS
    virtual bool                            do_advance_to_event(const std::vector<size_t>& event_idx = {}) = 0;
    virtual bool                            do_advance_to_event(const T& tmax, const std::vector<size_t>& event_idx = {}) = 0;
    virtual bool                            do_advance_to_event(const std::vector<std::string>& event_names) = 0;
    virtual bool                            do_advance_to_event(const T& tmax, const std::vector<std::string>& event_names) = 0;

protected:

    OdeEventSolver() = default;
    OdeEventSolver(const OdeEventSolver&) = default;
    OdeEventSolver(OdeEventSolver&&) noexcept = default;
    OdeEventSolver& operator=(const OdeEventSolver&) = default;
    OdeEventSolver& operator=(OdeEventSolver&&) noexcept = default;
};


/// @brief Owning handle to a solver, through the OdeSolver interface.
template<typename T, typename SD>
using BoxedSolver = pbox::Box<OdeSolver<T, SD>>;

/// @brief Owning handle to a solver with events, through the OdeEventSolver interface.
template<typename T, typename SD>
using BoxedEventSolver = pbox::Box<OdeEventSolver<T, SD>>;


namespace detail{

/**
 * @brief Implements the methods of OdeSolver with a solver that it holds. clone() is left to the
 * class deriving from this one, whose type the copy has.
 *
 * @tparam Solver    The solver: any class built on BaseSolver.
 * @tparam Interface The interface to derive from: OdeSolver<T, SD>, or one that extends it.
 */
template<typename Solver, typename T, typename SD, typename Interface>
class OdeSolverImpl : public Interface{

public:
    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;
    using RealState = real_state_t<T, SD>;

    /// @brief Builds the solver from the arguments of its own constructor, or from another solver.
    template<typename... Args> requires std::constructible_from<Solver, Args...>
    explicit OdeSolverImpl(Args&&... args) : stepper_(std::forward<Args>(args)...) {}

    /// @brief The solver behind the interface, for what the interface does not offer.
    const Solver&       stepper() const { return stepper_; }

    // ODE PROPERTIES
    void                get_rhs(RhsState& out, const T& t, const State& q) const override { stepper_.rhs(out, t, q); }
    void                get_jac(JacMat& out, const T& t, const State& q) const override { stepper_.jac(out, t, q); }
    void                get_jac(JacMat& out, const T& t, const State& q, const State& dq) const override { stepper_.jac(out, t, q, dq); }

    // ACCESSORS
    const T&            get_time() const override { return stepper_.t(); }
    const T&            get_new_time() const override { return stepper_.t_new(); }
    const T&            get_old_time() const override { return stepper_.t_old(); }
    void                get_current_vector(State& out) const override { stepper_.FillCurrentState(out); }
    const State&        get_new_vector() const override { return stepper_.vector_new(); }
    const State&        get_old_vector() const override { return stepper_.vector_old(); }
    const T&            get_ics_time() const override { return stepper_.t_ics(); }
    const State&        get_ics_vector() const override { return stepper_.vector_ics(); }
    const T&            get_stepsize() const override { return stepper_.stepsize(); }
    int                 get_direction() const override { return stepper_.direction(); }
    const RealState&    get_rtol() const override { return stepper_.rtol(); }
    const RealState&    get_atol() const override { return stepper_.atol(); }
    const T&            get_min_step() const override { return stepper_.min_step(); }
    const T&            get_max_step() const override { return stepper_.max_step(); }
    size_t              get_step_count() const override { return stepper_.step_count(); }
    bool                get_is_running() const override { return stepper_.is_running(); }
    StepperStatus       get_status() const override { return stepper_.status(); }
    std::string_view    get_message() const override { return stepper_.message(); }
    bool                get_validate_ics(const T& t0, const State& q0) const override { return stepper_.ValidateICs(t0, q0); }
    bool                get_has_valid_ics() const override { return stepper_.has_valid_ics(); }
    std::string_view    get_method() const override { return stepper_.method(); }
    BoxedInterp<T, SD>  get_state_interpolator(int bdr1, int bdr2) const override { return stepper_.state_interpolator(bdr1, bdr2); }
    T                   get_auto_step(const T& t, const State& q) const override { return stepper_.auto_step(t, q); }
    T                   get_auto_step() const override { return stepper_.auto_step(); }
    std::ostream&       show_state(std::ostream& out) const override { return stepper_.ShowState(out); }

    // MODIFIERS. An observer may be null, for none.
    bool                do_advance() override { return stepper_.advance(); }
    bool                do_advance_by(T interval) override { return stepper_.advance_by(std::move(interval)); }
    bool                do_advance_until(T time) override { return stepper_.advance_until(time); }

    bool                do_advance_until(T time, const observer_t<T, State>& observer) override {
        return observer ? stepper_.advance_until(time, observer) : stepper_.advance_until(time);
    }

    bool                do_advance_until(T time, const observer_t<T, State>& observer, std::span<const T> checkpoints) override {
        if (observer){
            return stepper_.advance_until(time, observer, checkpoints);
        }
        // The checkpoints still have to be valid ones
        return stepper_.advance_until(time, [](const T& /*t*/, const State& /*q*/, const T* /*t_ptr*/){ return true; }, checkpoints);
    }

    BoxedInterp<T, SD>  do_interpolate_until(T time) override { return stepper_.interpolate_until(time); }

    BoxedInterp<T, SD>  do_interpolate_until(T time, const observer_t<T, State>& observer) override {
        return observer ? stepper_.interpolate_until(time, observer) : stepper_.interpolate_until(time);
    }

    void                do_reset() override { stepper_.Reset(); }

    bool                do_set_ics(T t0, State y0, T stepsize = 0, int direction = 0) override {
        return stepper_.SetICs(std::move(t0), std::move(y0), std::move(stepsize), direction);
    }

protected:

    Solver stepper_;
};


/**
 * @brief Implements the methods of OdeEventSolver, on top of those of OdeSolver.
 *
 * @tparam Solver    The solver: any class built on DynamicEventStepper.
 * @tparam Interface The interface to derive from: OdeEventSolver<T, SD>, or one that extends it.
 */
template<typename Solver, typename T, typename SD, typename Interface>
class EventSolverImpl : public OdeSolverImpl<Solver, T, SD, Interface>{

    using Base = OdeSolverImpl<Solver, T, SD, Interface>;

public:
    using State = state_t<T, SD>;

    using Base::Base;

    // ACCESSORS
    const EventCollection<T, State>&    get_event_col() const override { return stepper_.event_col(); }
    int                                 get_event_idx(const std::string& name) const override { return stepper_.event_idx(name); }
    bool                                get_at_event(int event_idx = -1) const override { return stepper_.at_event(event_idx); }
    EventState<T, State>                get_current_event() const override { return stepper_.current_event(); }
    bool                                get_at_canon_event() const override { return stepper_.at_canon_event(); }

    // MODIFIERS
    bool    do_advance_to_event(const std::vector<size_t>& event_idx = {}) override { return stepper_.advance_to_event(event_idx); }
    bool    do_advance_to_event(const T& tmax, const std::vector<size_t>& event_idx = {}) override { return stepper_.advance_to_event(tmax, event_idx); }
    bool    do_advance_to_event(const std::vector<std::string>& event_names) override { return stepper_.advance_to_event(event_names); }
    bool    do_advance_to_event(const T& tmax, const std::vector<std::string>& event_names) override { return stepper_.advance_to_event(tmax, event_names); }

protected:

    using Base::stepper_;
};

} // namespace ode::detail


/// @brief Implements the OdeSolver interface with a solver that it holds: any class built on BaseSolver.
template<typename Solver, typename T, typename SD>
class DerivedOdeSolver : public detail::OdeSolverImpl<Solver, T, SD, OdeSolver<T, SD>>{

    using Base = detail::OdeSolverImpl<Solver, T, SD, OdeSolver<T, SD>>;

public:
    using Base::Base;

    std::unique_ptr<OdeSolver<T, SD>> clone() const override { return std::make_unique<DerivedOdeSolver>(*this); }
};


/// @brief Implements the OdeEventSolver interface with a solver that it holds: any class built on DynamicEventStepper.
template<typename Solver, typename T, typename SD>
class DerivedEventSolver : public detail::EventSolverImpl<Solver, T, SD, OdeEventSolver<T, SD>>{

    using Base = detail::EventSolverImpl<Solver, T, SD, OdeEventSolver<T, SD>>;

public:
    using Base::Base;

    std::unique_ptr<OdeSolver<T, SD>> clone() const override { return std::make_unique<DerivedEventSolver>(*this); }
};

} // namespace ode
