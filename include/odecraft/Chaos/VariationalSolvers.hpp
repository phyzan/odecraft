#pragma once

#include "odecraft/Core/SolverFactory.hpp"
#include <odecraft/Events/Events.hpp>
#include <odecraft/DenseOde/OdeInt.hpp>
#include <odecraft/Core/VirtualBase.hpp>
#include <odecraft/Core/VirtualTraits.hpp>
#include <odecraft/Steppers/Steppers.hpp>
#include <odecraft/Toolkit/Toolkit.hpp>
#include "VariationalContract.hpp"
#include "odecraft/Toolkit/Tools.hpp"
#include <odecraft/Contracts/DenseDescriptor.hpp>

namespace ode::chaos {

// ============================================================================
// DECLARATIONS
// ============================================================================
using contracts::VarSD;

namespace detail{

// The euclidean norm of an rhs-state of SD, such as the deviation vector
template<typename T, typename SD>
T rhs_norm(const rhs_t<T, SD>& src){
    T norm_sqr{0};
    for_each<typename SD::rhs_dtor>([&norm_sqr](const value_t<T, SD>& x){
        norm_sqr += SD::norm_sqr(x);
    }, src);
    return sqrt(norm_sqr);
}


template<typename T, typename SD>
rhs_t<T, SD>& normalized(rhs_t<T, SD>& out, const rhs_t<T, SD>& src){
    T norm = rhs_norm<T, SD>(src);
    for_each<typename SD::rhs_dtor>([&norm](value_t<T, SD>& delta_x, const value_t<T, SD>& x){
        delta_x = x / norm;
    }, out, src);
    return out;
}

} // namespace ode::chaos::detail


template<typename T, typename SD, UtilPolicy UP>
class ChaoticSolver;

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived = void>
class VariationalSolver;

template<UtilPolicy UP, typename SD, typename Stepper, typename T, typename OdeType, typename... Args>
pbox::Box<ChaoticSolver<T, SD, UP>> make_variational_solver(Stepper /*stepper*/, OdeType ode, T t0, state_t<T, VarSD<SD>> q0, T period, Args&&... args);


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


namespace detail{

/*
Trait templates backing the constraints on VariationalOdeSys' templated Rhs/Jac.

They live at namespace scope rather than as members of the class because an
out-of-line definition of a constrained member template must repeat its
requires-clause with the *same tokens* as the declaration, and a member-scope name
is not visible in the requires-clause that precedes the declarator. Qualifying it
there (VariationalOdeSys<...>::template Trait<Order>) yields a different token
sequence, so the definition no longer matches the declaration.
*/

// Duals of the *main* system's width (N). These guard the non-templated Rhs/Jac,
// whose duals differentiate with respect to the N original variables only.
template<int Order, typename OdeType, typename T, typename SD>
inline constexpr bool MainRhsSupportsDuals = supportsDualRhs<OdeType, Order, T, SD>;

// A dual with a single derivative component: the derivative along one direction
template<typename T, typename SD>
using dir_dual_t = xdiff::Dual<value_t<T, SD>, xdiff::StaticState<1>, 1>;

// A state of such duals, q + eps*delta_q, and the rhs-state the main Rhs writes from it
template<typename T, typename SD>
using dir_state_t = typename SD::state_dtor::template state_type<dir_dual_t<T, SD>>;

template<typename T, typename SD>
using dir_rhs_t = typename SD::rhs_dtor::template state_type<dir_dual_t<T, SD>>;

// Whether the main Rhs takes states of such duals, as its derivative along delta_q
template<typename OdeType, typename T, typename SD>
concept MainRhsSupportsDirDuals =
    requires(OdeType f, dir_rhs_t<T, SD>& out, T t, const dir_state_t<T, SD>& q) {
        { f.Rhs(out, t, q) } -> std::same_as<void>;
    };

// A dual over the main state whose scalars are directional duals along delta_q: the gradient of
// f_i holds row i of J in its values, and row i of dJ/dq*delta_q in their derivatives
template<typename T, typename SD>
using jac_dual_t = xdiff::Dual<dir_dual_t<T, SD>, typename SD::state_dtor, 1>;

// A state of such duals, the variables of the main state, and the rhs-state the main Rhs writes from it
template<typename T, typename SD>
using jac_state_t = typename SD::state_dtor::template state_type<jac_dual_t<T, SD>>;

template<typename T, typename SD>
using jac_rhs_t = typename SD::rhs_dtor::template state_type<jac_dual_t<T, SD>>;

// Whether the main Rhs takes states of such duals
template<typename OdeType, typename T, typename SD>
concept MainRhsSupportsJacDuals =
    requires(OdeType f, jac_rhs_t<T, SD>& out, T t, const jac_state_t<T, SD>& q) {
        { f.Rhs(out, t, q) } -> std::same_as<void>;
    };

} // namespace ode::chaos::detail


template<typename T, typename SD, typename OdeType>
struct VariationalOdeSys{
    static_assert(hasRhsFunc<OdeType, T, state_t<T, SD>, rhs_t<T, SD>>, "The given OdeType does not have a proper Rhs");
public:
    using State = state_t<T, VarSD<SD>>;
    using RhsState = rhs_t<T, VarSD<SD>>;
    using RealRhs = real_rhs_t<T, VarSD<SD>>;
    using JacMat = jacmat_t<T, VarSD<SD>>;
    using MainState = state_t<T, SD>;
    using MainRhsState = rhs_t<T, SD>;
    using MainRealRhs = real_rhs_t<T, SD>;
    using MainJacMat = jacmat_t<T, SD>;
    // same as in BaseSolver, but we need to redefine it here for the variational system
    static constexpr JacPolicy JP_MAIN = getJacPolicy<T, SD, OdeType>();

    /// @throws std::runtime_error if finite differences of the main system may be needed and `atol.main` contains zeros.
    VariationalOdeSys(OdeType ode, const State& q0, const RealRhs& atol);

    // Readable aliases for the namespace-scope traits above. The constraints below
    // must spell out the detail:: form (see the note there), but the function bodies
    // are free to use these.
    template<int Order>
    static constexpr bool MainRhsSupportsDuals = detail::MainRhsSupportsDuals<Order, OdeType, T, SD>;

    /*
    For the variational part, J*delta_q, the derivative of f along delta_q:
        If (JP_MAIN == Exact) : J from it, times delta_q
        else if (JP_MAIN == Nullable) use that,
            with possible fallback to a finite difference along delta_q
        else if (JP_MAIN == Autodiff) : one main Rhs call with duals that carry the derivative along delta_q
        else : a finite difference along delta_q, 2 more main Rhs calls
    */
    void    Rhs(RhsState& out, const T& t, const State& q) const;

    // Providing a Jacobian and not letting the solver use finite differences,
    // only using them here as a final fallback. Both blocks come from 2nd order duals
    // if the main Rhs accepts them, otherwise J from JacMain and dJ/dq*delta_q from delta_J.
    void    Jac(JacMat& out, const T& t, const State& q) const;

    // The Jacobian of the main system, with the same dispatch as the variational part of Rhs
    void    JacMain(MainJacMat& out, const T& t, const MainState& q) const;

    const OdeType& ode() const;

private:

    // 1st order duals give J for JacMain, and f and J*delta_q in one main Rhs call
    static constexpr bool AD_RHS = (JP_MAIN == JacPolicy::Autodiff);
    // Duals with only the derivative along delta_q do the latter at the cost of about two main Rhs calls
    static constexpr bool AD_DIR = AD_RHS && detail::MainRhsSupportsDirDuals<OdeType, T, SD>;
    // An explicit Jacobian gives J*delta_q as J times delta_q
    static constexpr bool JAC_RHS = (JP_MAIN == JacPolicy::Exact || JP_MAIN == JacPolicy::Nullable);
    // Duals over the main state with directional duals as scalars give both blocks of the full
    // Jacobian, carrying 2(n+1) numbers per element instead of the (n+1)^2 of 2nd order duals
    static constexpr bool AD_JAC_DIR = detail::MainRhsSupportsJacDuals<OdeType, T, SD>;
    // 2nd order duals do the same otherwise
    static constexpr bool AD_JAC = !AD_JAC_DIR && detail::MainRhsSupportsDuals<2, OdeType, T, SD>;

    void    jacmat_findiffs(MainJacMat& mat, const T& t, const MainState& q) const;

    // J*delta_q into out, by a central difference along delta_q: 2 main Rhs calls
    void    jvp_findiffs(MainRhsState& out, const T& t, const State& q) const;

    // Computes the bottom left matrix of the full jacobian matrix,
    // which is d(J)/dq * delta_q, of dims = (N x N)
    // by mixed central differences along each axis and along delta_q: 4 main Rhs calls per column
    void    delta_J(MainJacMat& mat, const T& t, const State& q) const;

    OdeType ode_;
    MainRealRhs atol_;
    [[no_unique_address]] ::ode::detail::scratch_if<JAC_RHS, MainJacMat> jm_scratch_;  // J, for J*delta_q
    worker_t<MainState> y_scratch_;                                              // finite differences: the shifted point,
    worker_t<MainRhsState> ydot1_scratch_, ydot2_scratch_;                       // and the evaluations around it
    worker_t<MainRhsState> col_scratch_;                                         // delta_J's column, jacmat_findiffs' steps
    [[no_unique_address]] ::ode::detail::scratch_if<AD_DIR, detail::dir_state_t<T, SD>> y_dir_scratch_;
    [[no_unique_address]] ::ode::detail::scratch_if<AD_DIR, detail::dir_rhs_t<T, SD>> ydot_dir_scratch_;
    [[no_unique_address]] ::ode::detail::scratch_if<AD_JAC_DIR, detail::jac_rhs_t<T, SD>> ydot_jac_scratch_;
    [[no_unique_address]] ::ode::detail::scratch_if<AD_RHS, dual_rhs_t<T, SD, 1>> ydot_dual1_scratch_;
    [[no_unique_address]] ::ode::detail::scratch_if<AD_JAC, dual_rhs_t<T, SD, 2>> ydot_dual2_scratch_;
    // The duals of the variables of the main state, made once, at q0: only their values change
    [[no_unique_address]] mutable ::ode::detail::concrete_if<AD_JAC_DIR, detail::jac_state_t<T, SD>> y_jac_duals_;
    [[no_unique_address]] mutable ::ode::detail::concrete_if<AD_RHS, dual_state_t<T, SD, 1>> y_duals1_;
    [[no_unique_address]] mutable ::ode::detail::concrete_if<AD_JAC, dual_state_t<T, SD, 2>> y_duals2_;
};


template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
class VariationalSolver : public Stepper::template type<T, VarSD<SD>, VariationalOdeSys<T, SD, OdeType>, SP, GetDerived<VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>, Derived>> {

    ODECRAFT_DERIVED_STEPPER;

    /**
    This solvers integrates the coupled / augmented ODE system consisting of the original system and the variational equations. The state vector has shape {main_vector, main_vector}, where the first entry corresponds to the state of the original system and the second corresponds to the deviation vector. The deviation vector is renormalized every "period" time units, and log_ksi keeps track of the logarithm of the stretching factor since the last renormalization. The user can retrieve the current value of the largest Lyapunov exponent using lyapunov_exponent(), which is computed as log_ksi divided by the elapsed time since the beginning of the integration.

    The augmented system is:

    dq/dt = f(q, t)
    d(delta_q)/dt = J(q, t) * delta_q

    The Jacobian of the original system is required to construct the variational equations.
    For implicit solvers, the Jacobian of the full system (original + variational) is also required.
    If the solver is provided with a generic Rhs function, then the Jacobian is computed using optimized automatic directional differentiation. If not, then if the original ODE system provides a jacobian function, it will be used to compute the Rhs of the augmented system. If the Rhs is not generic enough or the Jacobian is not provided, there are efficient fallbacks to compute the augmented Rhs and Jacobian using first and second order finite differences, respectively.
    
    The Jacobian of the augmented system schematically looks like:

    [           J            0  ]
    [ d(J)/dq * delta_q      J  ]

    */

    using Base = typename Stepper::template type<T, VarSD<SD>, VariationalOdeSys<T, SD, OdeType>, SP, GetDerived<VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>, Derived>>;

public:
    // ChaoticSolver<T, SD, UP> for the virtual policies, through the SolverVirtualTypeTraits
    // specializations at the end of this file, and void for the static ones.
    using virtual_base = typename Base::virtual_base;
    using State = state_t<T, VarSD<SD>>; // contracts::VarState<state_t<T, SD>, rhs_t<T, SD>>
    using RealState = real_state_t<T, VarSD<SD>>; // contracts::VarState<real_state_t<T, SD>, real_rhs_t<T, SD>>
    using RealRhs = real_rhs_t<T, VarSD<SD>>; // contracts::VarState<real_rhs_t<T, SD>, real_rhs_t<T, SD>>
    using JacMat = jacmat_t<T, VarSD<SD>>;
    using MainState = state_t<T, SD>;
    using MainRhsState = rhs_t<T, SD>;
    using MainJacMat = jacmat_t<T, SD>;

    // q0.main is the initial state of the main system, and q0.variation the deviation vector, which is normalized
    VariationalSolver(OdeType ode, T t0, State q0, T period, RealState rtol, RealRhs atol, T min_step=0, T max_step=0, T stepsize=0, int dir = 1, EventList<T, State> events={});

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
    using RealRhs = real_rhs_t<T, VarSD<SD>>;

    template<typename Stepper, hasRhsFunc<T, state_t<T, SD>, rhs_t<T, SD>> OdeType>
    VariationalODE(Stepper /*stepper*/, OdeType ode, T t0, State q0, T period, RealState rtol, RealRhs atol, T min_step = 0, T max_step = 0, T stepsize = 0, int dir = 1, EventList<T, State> events = {});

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


template<UtilPolicy UP, typename SD, typename Stepper, typename T, typename OdeType, typename... Args>
pbox::Box<ChaoticSolver<T, SD, UP>> make_variational_solver(Stepper /*stepper*/, OdeType ode, T t0, state_t<T, VarSD<SD>> q0, T period, Args&&... args);


template<SolverPolicy SP, typename SD, typename Stepper, typename T, typename OdeType>
auto getVariationalSolver(Stepper /*stepper*/, OdeType ode, T t0, state_t<T, VarSD<SD>> q0, T period, real_state_t<T, VarSD<SD>> rtol, real_rhs_t<T, VarSD<SD>> atol, T min_step=0, T max_step=0, T stepsize=0, int dir=1, EventList<T, state_t<T, VarSD<SD>>> events = {});

} // namespace ode::chaos


namespace ode::traits{

// The base solver asks with the SD it integrates, VarSD<SD>
template<typename Stepper, typename T, typename SD, typename OdeType, typename DerivedVS>
struct SolverVirtualTypeTraits<::ode::chaos::VariationalSolver<Stepper, T, SD, OdeType, SolverPolicy::Virtual, DerivedVS>, T, chaos::VarSD<SD>, SolverPolicy::Virtual> {
    using type = chaos::ChaoticSolver<T, SD, UtilPolicy::Virtual>;
};


template<typename Stepper, typename T, typename SD, typename OdeType, typename DerivedVS>
struct SolverVirtualTypeTraits<::ode::chaos::VariationalSolver<Stepper, T, SD, OdeType, SolverPolicy::RichVirtual, DerivedVS>, T, chaos::VarSD<SD>, SolverPolicy::RichVirtual> {
    using type = chaos::ChaoticSolver<T, SD, UtilPolicy::RichVirtual>;
};

} // namespace ode::traits
