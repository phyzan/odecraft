#pragma once

#include <utility>

#include "VariationalSolvers_mem_impl.hpp" // IWYU pragma: keep


namespace ode::chaos{

// ============================ VariationalSolver ===========================

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::VariationalSolver(OdeSys ode, T t0, State q0, T period, RealState rtol, RealState atol, T min_step, T max_step, T stepsize, int dir, EventList<T, State> events) :
    Base(VariationalOdeSystem<T, SD, OdeSys>(std::move(ode)), t0, normalized_ics(std::move(q0)), std::move(rtol), std::move(atol), min_step, max_step, stepsize, dir, std::move(events)),
    flag_state_(this->vector_ics()), ycurrent_scratch_(this->vector_ics()), period_(period), t_next_(t0+period*dir), t_last_(t0) {

    if (period <= 0){
        throw std::runtime_error("The renormalization period must be positive");
    }

    if constexpr (is_rich<SP>){
        //make sure there are no masked events, as they would interfere with the renormalization times.
        for (size_t i=0; i<this->event_col().size(); i++){
            if (this->event_col().event(i).is_masked()){
                throw std::runtime_error("VariationalSolver does not support masked events, as they would interfere with the renormalization times.");
            }
        }
    }
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
auto VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::normalized_ics(State q0) -> State {
    if (detail::is_zero<T, SD>(q0.variation)){
        throw std::runtime_error("The initial deviation vector must be non-zero");
    }
    detail::normalized<T, SD>(q0.variation, q0.variation);
    return q0;
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::elapsed_time() const{
    return this->t() - this->t_ics();
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::stretching_number() const{
    if (flagged){
        // The deviation vector was just renormalized, so the new period starts at unit norm.
        // The solver holds the old one until the next PerformStep applies it.
        return T(0);
    }
    // TODO : cache the stretching number, since calling fill_current_vector interpolates every time.
    decltype(auto) q = ycurrent_scratch_.get();
    THIS->FillCurrentState(q);
    return log(detail::state_norm<T, SD>(q.variation));
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::kick() const{
    if (flagged){
        // At the renormalization time t() == t_last_: the kick of the period that just ended
        return (logksi_ - logksi_last_)/(period_*this->direction());
    }
    return stretching_number()/(this->t() - t_last_);
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::period() const{
    return period_;
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::log_ksi() const{
    return logksi_ + this->stretching_number();
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::lyapunov_exponent() const{
    return np == 0 ? T{0} : T(log_ksi()/elapsed_time());
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::Reset(){
    Base::Reset();
    t_last_ = this->t_ics();
    t_next_ = t_last_ + period_*this->direction();
    np = 0;
    flagged = false;
    logksi_ =  0;
    logksi_last_ = 0;
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
bool VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::SetICs(T t0, State y0, T stepsize, int direction){
    // A zero deviation has no direction to follow
    if (detail::is_zero<T, SD>(y0.variation)){
        return false;
    }
    return Base::SetICs(std::move(t0), normalized_ics(std::move(y0)), std::move(stepsize), direction);
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::RhsMain(MainRhsState& out, const T& t, const MainState& q) const{
    this->ode_system().main_system().rhs(out, t, q);
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::JacMain(MainJacMat& out, const T& t, const MainState& q) const{
    // The main system's own: autodiff, the user's, or finite differences, as it computes it
    this->ode_system().main_system().jac(out, t, q);
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::ReAdjust(const State& /*new_vector*/){
    // assertion, not an error, as the ReAdjust member function is restricted to the internal machinery and not intended for public use.
    assert(false && "ReAdjust is not supported in VariationalSolver because it would interfere with the renormalization process.");
}

// ----------------------------------------------------------------------------
// VIRTUAL INTERFACE ALIASES
// Overrides of the ChaoticSolver pure virtuals, forwarding to the non-virtual
// accessors above so that internal callers never pay for a virtual dispatch.
// ----------------------------------------------------------------------------

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::get_rhs_main(MainRhsState& out, const T& t, const MainState& q) const{
    RhsMain(out, t, q);
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::get_jac_main(MainJacMat& out, const T& t, const MainState& q) const{
    JacMain(out, t, q);
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::get_elapsed_time() const{
    return elapsed_time();
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::get_kick() const{
    return kick();
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::get_period() const{
    return period();
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::get_log_ksi() const{
    return log_ksi();
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::get_lyapunov_exponent() const{
    return lyapunov_exponent();
}

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::get_stretching_number() const{
    return stretching_number();
}


template<UtilPolicy UP, typename SD, typename Stepper, typename T, typename OdeSys, typename... Args>
pbox::Box<ChaoticSolver<T, SD, UP>> make_variational_solver(Stepper /*stepper*/, OdeSys ode, T t0, state_t<T, VarSD<SD>> q0, T period, Args&&... args){

    constexpr SolverPolicy SP = UP == UtilPolicy::Virtual ? SolverPolicy::Virtual : SolverPolicy::RichVirtual;

    return pbox::make_box<VariationalSolver<Stepper, T, SD, OdeSys, SP>>(std::move(ode), std::move(t0), std::move(q0), std::move(period), std::forward<Args>(args)...);
}


template<SolverPolicy SP, typename SD, typename Stepper, typename T, typename OdeSys>
auto getVariationalSolver(Stepper /*stepper*/, OdeSys ode, T t0, state_t<T, VarSD<SD>> q0, T period, real_state_t<T, VarSD<SD>> rtol, real_state_t<T, VarSD<SD>> atol, T min_step, T max_step, T stepsize, int direction, EventList<T, state_t<T, VarSD<SD>>> events){
    return VariationalSolver<Stepper, T, SD, OdeSys, SP, void>(std::move(ode), std::move(t0), std::move(q0), std::move(period), std::move(rtol), std::move(atol), min_step, max_step, stepsize, direction, std::move(events));
}


template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
template<typename... Args>
bool VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>::PerformStep(Args&&... args) {
    if (flagged){
        Base::ReAdjust(flag_state_);
        flagged = false;
    }

    const int d = this->direction();
    const bool success = Base::PerformStep(t_next_, std::forward<Args>(args)...);
    if (success && (this->t() == t_next_)){
        t_last_ = t_next_;
        t_next_ = this->t_ics() + (++np + 1UL)*period_*d;
        THIS->FillCurrentState(flag_state_);
        logksi_last_ = logksi_;
        logksi_ += log(detail::state_norm<T, SD>(flag_state_.variation));
        detail::normalized<T, SD>(flag_state_.variation, flag_state_.variation);
        flagged = true;
        return true;
    } else if (success){
        return true;
    } else {
        return false;
    }
}
// ==========================================================================


// ============================ VariationalODE ==============================

template<typename T, typename SD>
std::unique_ptr<ODE<T, VarSD<SD>>> VariationalODE<T, SD>::clone() const{
    return std::make_unique<VariationalODE<T, SD>>(*this);
}

template<typename T, typename SD>
const std::vector<T>& VariationalODE<T, SD>::renorm_times() const{
    return renorm_times_;
}

template<typename T, typename SD>
const std::vector<T>& VariationalODE<T, SD>::lyap_values() const{
    return lyap_values_;
}

template<typename T, typename SD>
const std::vector<T>& VariationalODE<T, SD>::kick_values() const{
    return kick_values_;
}

template<typename T, typename SD>
void VariationalODE<T, SD>::clear(){
    Base::clear();
    renorm_times_ = std::vector<T>{};
    lyap_values_ = std::vector<T>{};
    kick_values_ = std::vector<T>{};
}

template<typename T, typename SD>
void VariationalODE<T, SD>::reset(){
    Base::reset();
    renorm_times_ = std::vector<T>{};
    lyap_values_ = std::vector<T>{};
    kick_values_ = std::vector<T>{};
}

template<typename T, typename SD>
const ChaoticSolver<T, SD, UtilPolicy::RichVirtual>* VariationalODE<T, SD>::solver() const {
    return static_cast<const ChaoticSolver<T, SD, UtilPolicy::RichVirtual>*>(Base::solver());
}

template<typename T, typename SD>
void VariationalODE<T, SD>::register_state(){
    Base::register_state();
    renorm_times_.push_back(this->solver()->get_time());
    lyap_values_.push_back(this->solver()->get_lyapunov_exponent());
    kick_values_.push_back(this->solver()->get_kick());
}
// ==========================================================================

} // namespace ode::chaos


// TODO Inlining seems to speedup some functions noticably