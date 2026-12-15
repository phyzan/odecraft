#pragma once

#include <odecraft/DenseOde/OdeInt.hpp>
#include <odecraft/Core/RichSolver/RichBase.hpp>
#include <odecraft/OdeSystem/OdeSystem.hpp>

#include "VariationalContract.hpp"


namespace ode::chaos {

// ============================================================================
// DECLARATIONS
// ============================================================================
using contracts::VarSD;

namespace detail{

// The euclidean norm of a state of SD, such as the deviation vector
template<typename T, typename SD>
T state_norm(const state_t<T, SD>& src){
    T norm_sqr{0};
    for_each<typename SD::state_dtor>([&norm_sqr](const value_t<T, SD>& x){
        norm_sqr += SD::norm_sqr(x);
    }, src);
    return sqrt(norm_sqr);
}


// Whether every element of a state of SD is zero, such as a deviation vector with no direction
template<typename T, typename SD>
bool is_zero(const state_t<T, SD>& src){
    // value_t itself is not guaranteed to be comparable to T
    return all_true<typename SD::state_dtor>([](const value_t<T, SD>& x){
        return SD::norm_sqr(x) == 0;
    }, src);
}


template<typename T, typename SD>
state_t<T, SD>& normalized(state_t<T, SD>& out, const state_t<T, SD>& src){
    T norm = state_norm<T, SD>(src);
    for_each<typename SD::state_dtor>([&norm](value_t<T, SD>& delta_x, const value_t<T, SD>& x){
        delta_x = x / norm;
    }, out, src);
    return out;
}

} // namespace ode::chaos::detail


template<typename T, typename SD, UtilPolicy UP>
class ChaoticSolver;

template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived = void>
class VariationalSolver;

template<UtilPolicy UP, typename SD, typename Stepper, typename T, typename OdeSys, typename... Args>
pbox::Box<ChaoticSolver<T, SD, UP>> make_variational_solver(Stepper /*stepper*/, OdeSys ode, T t0, state_t<T, VarSD<SD>> q0, T period, Args&&... args);


// The solver integrates states of VarSD<SD>, the main state and its variation. MainState,
// MainRhsState and MainJacMat are those of the main system alone.
template<typename T, typename SD, UtilPolicy UP>
class ChaoticSolver : public std::conditional_t<UP==UtilPolicy::RichVirtual, OdeRichSolver<T, VarSD<SD>>, OdeSolver<T, VarSD<SD>>>{

public:

    using MainState = state_t<T, SD>;
    using MainRhsState = rhs_t<T, SD>;
    using MainJacMat = jacmat_t<T, SD>;

    // ACCESSORS
    virtual void    get_rhs_main(MainRhsState& out, const T& t, const MainState& q) const = 0;

    virtual void    get_jac_main(MainJacMat& out, const T& t, const MainState& q) const = 0;

    virtual T       get_elapsed_time() const = 0;

    virtual T       get_kick() const = 0;

    virtual T       get_period() const = 0;

    virtual T       get_log_ksi() const = 0;

    virtual T       get_lyapunov_exponent() const = 0;

    virtual T       get_stretching_number() const = 0;

};


/*
The variational equations of the main system OdeSys, an ode system of SD:

    dq/dt = f(t, q)
    d(delta_q)/dt = J(t, q) * delta_q

an ode system of VarSD<SD>, whose Jacobian is

    [         J           0 ]
    [ dJ/dq * delta_q     J ]

The main system computes each piece its own way: f and J*delta_q with rhs_and_JdotV, J and
dJ/dq*delta_q with jac_and_gradJdotV, which by default call rhs, JdotV, jac and gradJdotV. Its scale
is that of the main system, for the main state and its variation alike: the deviation is a
displacement of the main state, in its units.
*/
template<typename T, typename SD, typename OdeSys>
class VariationalOdeSystem : public BaseOdeSystem<VariationalOdeSystem<T, SD, OdeSys>, T, VarSD<SD>>{
    static_assert(traits::isOdeSystem<OdeSys, T, SD>, "The main system `OdeSys` is not an ode system of T and SD (see BaseOdeSystem)");
public:
    using Base = BaseOdeSystem<VariationalOdeSystem<T, SD, OdeSys>, T, VarSD<SD>>;
    using State = typename Base::State;
    using RhsState = typename Base::RhsState;
    using RealState = typename Base::RealState;
    using JacMat = typename Base::JacMat;

    explicit VariationalOdeSystem(OdeSys main) :
        Base(RealState{.main = main.scale(), .variation = main.scale()}),
        main_(std::move(main)) {}

    // (f, J*delta_q)
    void    rhs(RhsState& out, const T& t, const State& q) const noexcept(!::ode::detail::rhs_may_throw) {
        main_.rhs_and_JdotV(out.main, out.variation, t, q.main, q.variation);
    }

    // [[J, 0], [dJ/dq*delta_q, J]], as JacMat stores it: {J, dJ/dq*delta_q}
    void    jac(JacMat& out, const T& t, const State& q) const noexcept(!::ode::detail::rhs_may_throw) {
        main_.jac_and_gradJdotV(out[0], out[1], t, q.main, q.variation);
    }

    const OdeSys& main_system() const noexcept {
        return main_;
    }

private:
    OdeSys main_;
};


template<typename Stepper, typename T, typename SD, typename OdeSys, SolverPolicy SP, typename Derived>
class VariationalSolver : public Stepper::template type<T, VarSD<SD>, VariationalOdeSystem<T, SD, OdeSys>, SP, GetDerived<VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>, Derived>> {

    ODECRAFT_DERIVED_STEPPER;

    /**
    This solvers integrates the coupled / augmented ODE system consisting of the original system and the variational equations, a VariationalOdeSystem. The state has two halves, {main, variation}: the state of the original system and the deviation vector. The deviation vector is renormalized every "period" time units, and log_ksi keeps track of the logarithm of the stretching factor since the last renormalization. The user can retrieve the current value of the largest Lyapunov exponent using lyapunov_exponent(), which is computed as log_ksi divided by the elapsed time since the beginning of the integration.
    */

    using Base = typename Stepper::template type<T, VarSD<SD>, VariationalOdeSystem<T, SD, OdeSys>, SP, GetDerived<VariationalSolver<Stepper, T, SD, OdeSys, SP, Derived>, Derived>>;

public:
    // ChaoticSolver<T, SD, UP> for the virtual policies, through the SolverVirtualTypeTraits
    // specializations at the end of this file, and void for the static ones.
    using virtual_base = typename Base::virtual_base;
    using State = state_t<T, VarSD<SD>>; // contracts::VarState<state_t<T, SD>>
    using RealState = real_state_t<T, VarSD<SD>>; // contracts::VarState<real_state_t<T, SD>>
    using JacMat = jacmat_t<T, VarSD<SD>>;
    using MainState = state_t<T, SD>;
    using MainRhsState = rhs_t<T, SD>;
    using MainJacMat = jacmat_t<T, SD>;

    // q0.main is the initial state of the main system, and q0.variation the deviation vector, which
    // is normalized, and so must not be zero
    VariationalSolver(OdeSys ode, T t0, State q0, T period, RealState rtol, RealState atol, T min_step=0, T max_step=0, T stepsize=0, int dir = 1, EventList<T, State> events={});

    void    RhsMain(MainRhsState& out, const T& t, const MainState& q) const;
    void    JacMain(MainJacMat& out, const T& t, const MainState& q) const;

    T       elapsed_time() const;
    T       stretching_number() const;
    T       kick() const;
    T       period() const;
    T       log_ksi() const;
    T       lyapunov_exponent() const;
    void    Reset();
    bool    SetICs(T t0, State y0, T stepsize, int direction = 0);

    // VIRTUAL INTERFACE ALIASES (overrides that forward to the non-virtual accessors)
    void    get_rhs_main(MainRhsState& out, const T& t, const MainState& q) const;
    void    get_jac_main(MainJacMat& out, const T& t, const MainState& q) const;
    T       get_elapsed_time() const;
    T       get_kick() const;
    T       get_period() const;
    T       get_log_ksi() const;
    T       get_lyapunov_exponent() const;
    T       get_stretching_number() const;

protected:

    void    ReAdjust(const State& new_vector);

    template<typename... Args>
    bool PerformStep(Args&&... args);

private:

    // q0 with its variation normalized
    static State normalized_ics(State q0);

    State flag_state_; // the state at the last renormalization time, normalized, until ReAdjust applies it
    worker_t<State> ycurrent_scratch_; // the current state, for stretching_number
    T period_;
    T t_next_; // the next time at which to renormalize
    T t_last_;
    T logksi_ = 0; // log of the norm of the deviation vector at the last renormalization, used for computing the Lyapunov exponent
    T logksi_last_ = 0; // log of the norm of the deviation vector at the previous renormalization, used for computing the Lyapunov exponent
    size_t np = 0;
    bool flagged = false;
};


template<typename T, typename SD>
class VariationalODE : public ODE<T, VarSD<SD>>{

public:

    using Base = ODE<T, VarSD<SD>>;

    using State = state_t<T, VarSD<SD>>;
    using RealState = real_state_t<T, VarSD<SD>>;

    template<typename Stepper, typename OdeSys>
    VariationalODE(Stepper /*stepper*/, OdeSys ode, T t0, State q0, T period, RealState rtol, RealState atol, T min_step = 0, T max_step = 0, T stepsize = 0, int dir = 1, EventList<T, State> events = {});

    std::unique_ptr<ODE<T, VarSD<SD>>> clone() const override;

    const std::vector<T>& renorm_times() const;

    const std::vector<T>& lyap_values() const;

    const std::vector<T>& kick_values() const;

    DEFAULT_RULE_OF_FOUR(VariationalODE)

    void clear() override;

    void reset() override;

    const ChaoticSolver<T, SD, UtilPolicy::RichVirtual>* solver() const;

protected:

    void register_state() override;

private:

    std::vector<T> renorm_times_ = {};
    std::vector<T> lyap_values_ = {};
    std::vector<T> kick_values_ = {};

};


template<SolverPolicy SP, typename SD, typename Stepper, typename T, typename OdeSys>
auto getVariationalSolver(Stepper /*stepper*/, OdeSys ode, T t0, state_t<T, VarSD<SD>> q0, T period, real_state_t<T, VarSD<SD>> rtol, real_state_t<T, VarSD<SD>> atol, T min_step=0, T max_step=0, T stepsize=0, int dir=1, EventList<T, state_t<T, VarSD<SD>>> events = {});

} // namespace ode::chaos


namespace ode::traits{

// The base solver asks with the SD it integrates, VarSD<SD>
template<typename Stepper, typename T, typename SD, typename OdeSys, typename DerivedVS>
struct SolverVirtualTypeTraits<::ode::chaos::VariationalSolver<Stepper, T, SD, OdeSys, SolverPolicy::Virtual, DerivedVS>, T, chaos::VarSD<SD>, SolverPolicy::Virtual> {
    using type = chaos::ChaoticSolver<T, SD, UtilPolicy::Virtual>;
};


template<typename Stepper, typename T, typename SD, typename OdeSys, typename DerivedVS>
struct SolverVirtualTypeTraits<::ode::chaos::VariationalSolver<Stepper, T, SD, OdeSys, SolverPolicy::RichVirtual, DerivedVS>, T, chaos::VarSD<SD>, SolverPolicy::RichVirtual> {
    using type = chaos::ChaoticSolver<T, SD, UtilPolicy::RichVirtual>;
};

} // namespace ode::traits
