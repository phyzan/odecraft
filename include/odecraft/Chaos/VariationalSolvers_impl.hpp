#pragma once

#include "VariationalSolvers.hpp"
#include "VariationalSolvers_mem_impl.hpp" // IWYU pragma: keep
#include "odecraft/Toolkit/FinDiff.hpp"
#include <utility>


namespace ode::chaos{

// ============================ VariationalODE ==============================

template<typename T, typename SD, typename OdeType>
VariationalOdeSys<T, SD, OdeType>::VariationalOdeSys(OdeType ode, const State& q0, const RealRhs& atol) : ode_(std::move(ode)), atol_(atol.main),
    y_scratch_(q0.main), ydot1_scratch_(rhs_like<SD>(q0.main)), ydot2_scratch_(rhs_like<SD>(q0.main)), col_scratch_(rhs_like<SD>(q0.main)) {

    using S = value_t<T, SD>;

    // The inputs of duals are states, and what the main Rhs writes from them rhs-states. The duals
    // of the variables are made here, at q0, and moved to each point by their values alone
    if constexpr (AD_RHS){
        decltype(auto) duals = ydot_dual1_scratch_.get();
        SD::resize_like(duals, q0.main);
        xdiff::set_variables<S, typename SD::state_dtor, 1>(y_duals1_, q0.main);
    }

    if constexpr (AD_DIR){
        decltype(auto) dir_in = y_dir_scratch_.get();
        decltype(auto) dir_out = ydot_dir_scratch_.get();
        SD::state_dtor::resize_like(dir_in, q0.main);
        SD::resize_like(dir_out, q0.main);
    }

    if constexpr (AD_JAC_DIR){
        // The values of these variables are directional duals: made with no direction, which Jac sets
        using D = detail::dir_dual_t<T, SD>;
        decltype(auto) duals = ydot_jac_scratch_.get();
        SD::resize_like(duals, q0.main);
        detail::dir_state_t<T, SD> q_dir{};
        SD::state_dtor::resize_like(q_dir, q0.main);
        for_each<typename SD::state_dtor>([](D& q_dir_i, const S& q_i){
            q_dir_i = D(q_i);
        }, q_dir, q0.main);
        xdiff::set_variables<D, typename SD::state_dtor, 1>(y_jac_duals_, q_dir);
    }

    if constexpr (JAC_RHS){
        MainJacMat J{};
        SD::JD::resize_like(J, q0.main);
        jm_scratch_ = J;
    }

    if constexpr (AD_JAC){
        decltype(auto) duals = ydot_dual2_scratch_.get();
        SD::resize_like(duals, q0.main);
        xdiff::set_variables<S, typename SD::state_dtor, 2>(y_duals2_, q0.main);
    }

    const char* err_msg = "Variational ODE systems that do not provide a Jacobian function for the main ODE system require a non-zero `atol` to compute the stepsize for finite differences";

    bool findiff_jac = (JP_MAIN == JacPolicy::Approx);
    if constexpr (JP_MAIN == JacPolicy::Nullable){
        findiff_jac = (ode_.Jac == nullptr);
    }
    if (findiff_jac && !all_true<typename SD::rhs_dtor>([](const T& a){ return a != 0; }, atol_)){
        throw std::runtime_error(err_msg);
    }
}


// ----------------------------------------------------------------------------
// VariationalOdeSys accessors
// ----------------------------------------------------------------------------

template<typename T, typename SD, typename OdeType>
const OdeType& VariationalOdeSys<T, SD, OdeType>::ode() const{
    return ode_;
}



// ----------------------------------------------------------------------------
// VariationalOdeSys Rhs
// ----------------------------------------------------------------------------

// inline: otherwise GCC keeps it out of line at -O3, and the steppers pay for the call on every evaluation
template<typename T, typename SD, typename OdeType>
inline void VariationalOdeSys<T, SD, OdeType>::Rhs(RhsState& out, const T& t, const State& q) const{
    using S = value_t<T, SD>;
    if constexpr (AD_DIR){
        // One main Rhs call with duals that carry a single derivative, along delta_q: for
        // q + eps*delta_q, f_i is the value of each, and (J*delta_q)_i its derivative
        using D = detail::dir_dual_t<T, SD>;
        decltype(auto) q_dir = y_dir_scratch_.get();
        decltype(auto) f_dir = ydot_dir_scratch_.get();
        mixed_for_each<SD>([](D& q_dir_i, const S& q_i, const S& dq_i){
            q_dir_i = D(q_i, typename D::state_type{dq_i});
        }, std::forward_as_tuple(q_dir, q.main), std::forward_as_tuple(q.variation));
        ode_.Rhs(f_dir, t, q_dir);
        for_each<typename SD::rhs_dtor>([](S& f_i, S& df_i, const D& f_dir_i){
            f_i = f_dir_i.value();
            df_i = f_dir_i.grad()[0];
        }, out.main, out.variation, f_dir);
    } else if constexpr (AD_RHS){
        // One main Rhs call with 1st order duals: f_i is the value of each, and (J*delta_q)_i
        // its gradient dotted with delta_q, without forming J
        decltype(auto) out_duals = ydot_dual1_scratch_.get();
        set_variable_values<SD>(y_duals1_, q.main);
        ode_.Rhs(out_duals, t, std::as_const(y_duals1_));
        for_each<typename SD::rhs_dtor>([&q](S& f_i, S& df_i, const dual_t<T, SD, 1>& fi){
            f_i = fi.value();
            df_i = 0;
            mixed_for_each<SD>([&df_i](const S& dfi_dqj, const S& dq_j){
                df_i += dfi_dqj * dq_j;
            }, std::forward_as_tuple(fi.grad()), std::forward_as_tuple(q.variation));
        }, out.main, out.variation, out_duals);
    } else {
        ode_.Rhs(out.main, t, q.main); // Main system filled

        // The variational part: J times delta_q if J is given, else the difference along delta_q
        if constexpr (JAC_RHS){
            if constexpr (JP_MAIN == JacPolicy::Nullable){
                if (ode_.Jac == nullptr){
                    this->jvp_findiffs(out.variation, t, q);
                    return;
                }
            }
            decltype(auto) J = jm_scratch_.get();
            ode_.Jac(J, t, q.main);
            SD::JD::linalg::dot(out.variation, J, q.variation);
        } else {
            this->jvp_findiffs(out.variation, t, q);
        }
    }
}


// ----------------------------------------------------------------------------
// VariationalOdeSys Jac
// ----------------------------------------------------------------------------

template<typename T, typename SD, typename OdeType>
void VariationalOdeSys<T, SD, OdeType>::Jac(JacMat& out, const T& t, const State& q) const{
    using S = value_t<T, SD>;
    if constexpr (AD_JAC_DIR){
        // One main Rhs call with duals over the main state, whose scalars carry the derivative
        // along delta_q. The gradient of f_i holds row i of J in its values, and row i of
        // dJ/dq*delta_q in their derivatives: no second derivatives along other directions
        using D = detail::dir_dual_t<T, SD>;
        decltype(auto) out_duals = ydot_jac_scratch_.get();
        // The variables at q + eps*delta_q, whose values carry the derivative along delta_q
        mixed_for_each<SD>([](detail::jac_dual_t<T, SD>& var_i, const S& q_i, const S& dq_i){
            var_i.value() = D(q_i, typename D::state_type{dq_i});
        }, std::forward_as_tuple(y_jac_duals_, q.main), std::forward_as_tuple(q.variation));
        ode_.Rhs(out_duals, t, std::as_const(y_jac_duals_));

        const auto row_i = [](const detail::jac_dual_t<T, SD>& fi){
            return std::tie(fi.grad());
        };
        SD::JD::for_each_row([](S& J_ij, const D& dfi_dqj){
            J_ij = dfi_dqj.value();
        }, row_i, std::tie(out[0]), out_duals);

        SD::JD::for_each_row([](S& B_ij, const D& dfi_dqj){
            B_ij = dfi_dqj.grad()[0];
        }, row_i, std::tie(out[1]), out_duals);
    } else if constexpr (AD_JAC){
        // One main Rhs call with 2nd order duals. The gradient of f_i holds row i of J in its
        // values, and row i of dJ/dq*delta_q in its own gradients, dotted with delta_q
        decltype(auto) out_duals = ydot_dual2_scratch_.get();
        set_variable_values<SD>(y_duals2_, q.main);
        ode_.Rhs(out_duals, t, std::as_const(y_duals2_));

        const auto row_i = [](const dual_t<T, SD, 2>& fi){
            return std::tie(fi.grad());
        };
        SD::JD::for_each_row([](S& J_ij, const dual_t<T, SD, 1>& dfi_dqj){
            J_ij = dfi_dqj.value();
        }, row_i, std::tie(out[0]), out_duals);

        SD::JD::for_each_row([&q](S& B_ij, const dual_t<T, SD, 1>& dfi_dqj){
            B_ij = 0;
            mixed_for_each<SD>([&B_ij](const S& d2fi_dqj_dqk, const S& dq_k){
                B_ij += d2fi_dqj_dqk * dq_k;
            }, std::forward_as_tuple(dfi_dqj.grad()), std::forward_as_tuple(q.variation));
        }, row_i, std::tie(out[1]), out_duals);
    } else {
        this->JacMain(out[0], t, q.main);
        this->delta_J(out[1], t, q);
    }
}

template<typename T, typename SD, typename OdeType>
void VariationalOdeSys<T, SD, OdeType>::JacMain(MainJacMat& out, const T& t, const MainState& q) const{
    using S = value_t<T, SD>;
    if constexpr (JP_MAIN == JacPolicy::Exact){
        ode_.Jac(out, t, q);
    } else if constexpr (JP_MAIN == JacPolicy::Nullable){
        if (ode_.Jac != nullptr){
            ode_.Jac(out, t, q);
        } else { // Finite differences fallback
            this->jacmat_findiffs(out, t, q);
        }
    } else if constexpr (JP_MAIN == JacPolicy::Autodiff){
        decltype(auto) out_duals = ydot_dual1_scratch_.get();
        set_variable_values<SD>(y_duals1_, q);
        ode_.Rhs(out_duals, t, std::as_const(y_duals1_));

        // Row i of the Jacobian is the gradient of f_i, of the shape of the state
        SD::JD::for_each_row([](S& out_ij, const S& dfi_dqj){
            out_ij = dfi_dqj;
        }, [](const dual_t<T, SD, 1>& fi){
            return std::tie(fi.grad());
        }, std::tie(out), out_duals);
    } else { // Finite differences fallback
        this->jacmat_findiffs(out, t, q);
    }
}


// ----------------------------------------------------------------------------
// VariationalOdeSys finite differences
// ----------------------------------------------------------------------------

template<typename T, typename SD, typename OdeType>
void VariationalOdeSys<T, SD, OdeType>::jacmat_findiffs(MainJacMat& mat, const T& t, const MainState& q) const{
    decltype(auto) y = y_scratch_.get();
    decltype(auto) ydot1 = ydot1_scratch_.get();
    decltype(auto) ydot2 = ydot2_scratch_.get();
    decltype(auto) dq = col_scratch_.get(); // the steps, which follow atol
    fill_findiff_steps<T, SD>(dq, q, atol_);
    jac_approx<T, SD>([this, &t](MainRhsState& out_, const MainState& q_){
        this->ode_.Rhs(out_, t, q_);
    }, mat, y, ydot1, ydot2, q, dq);
}

template<typename T, typename SD, typename OdeType>
void VariationalOdeSys<T, SD, OdeType>::jvp_findiffs(MainRhsState& out, const T& t, const State& q) const{
    // A central difference along delta_q, with the step that moves q by sqrt(EPS) of its scale,
    // max(atol, |q|) in the rms sense, as each column of jac_approx does along one axis
    using S = value_t<T, SD>;
    const T EPS_SQRT = sqrt(std::numeric_limits<T>::epsilon());

    T scale_sqr = 0;
    T dq_sqr = 0;
    mixed_for_each<SD>([&scale_sqr, &dq_sqr](const S& q_i, const S& dq_i, const T& atol_i){
        const auto atol_sqr = atol_i*atol_i;
        const auto qi_sqr = SD::norm_sqr(q_i);
        if (atol_sqr > qi_sqr){
            scale_sqr += atol_sqr;
        } else {
            scale_sqr += qi_sqr;
        }
        dq_sqr += SD::norm_sqr(dq_i);
    }, std::forward_as_tuple(q.main), std::forward_as_tuple(q.variation, atol_));

    if (dq_sqr == 0){
        for_each<typename SD::rhs_dtor>([](S& out_i){
            out_i = 0;
        }, out);
        return;
    }

    const T h = EPS_SQRT * sqrt(scale_sqr/dq_sqr);
    decltype(auto) y = y_scratch_.get();
    decltype(auto) ydot = ydot1_scratch_.get();

    mixed_for_each<SD>([&h](S& y_i, const S& q_i, const S& dq_i){
        y_i = q_i + h*dq_i;
    }, std::forward_as_tuple(y, q.main), std::forward_as_tuple(q.variation));
    ode_.Rhs(out, t, y);

    mixed_for_each<SD>([&h](S& y_i, const S& q_i, const S& dq_i){
        y_i = q_i - h*dq_i;
    }, std::forward_as_tuple(y, q.main), std::forward_as_tuple(q.variation));
    ode_.Rhs(ydot, t, y);

    const T two_h = 2*h;
    for_each<typename SD::rhs_dtor>([&two_h](S& out_i, const S& ydot_i){
        out_i = (out_i - ydot_i) / two_h;
    }, out, ydot);
}

template<typename T, typename SD, typename OdeType>
void VariationalOdeSys<T, SD, OdeType>::delta_J(MainJacMat& mat, const T& t, const State& q) const{
    /*
    Column j of the block is d/dq_j of J*delta_q: the mixed second derivative of f along the axis j
    and along delta_q. A 4-point stencil over these two directions gives it in 4 rhs evaluations,
    so the block takes 4n of them.
    */
    using S = value_t<T, SD>;

    const T EPS = std::numeric_limits<T>::epsilon();
    // Second derivatives amplify roundoff by 1/h^2, so the sqrt(EPS) step used for
    // first derivatives (see jac_approx) would leave no signal at all here:
    // the roundoff error would be ~ EPS/h^2 = O(1). The optimal step for a
    // second difference balances truncation O(h^2) against roundoff O(EPS/h^2),
    // giving h ~ EPS^(1/4) and an error of ~ sqrt(EPS).
    const T EPS_4TH = sqrt(sqrt(EPS));

    decltype(auto) y = y_scratch_.get();
    decltype(auto) ydot1 = ydot1_scratch_.get();
    decltype(auto) ydot2 = ydot2_scratch_.get();
    decltype(auto) col = col_scratch_.get();

    // The step along delta_q moves q by EPS^(1/4) of its scale, max(atol, |q|) in the rms sense
    T scale_sqr = 0;
    T dq_sqr = 0;
    mixed_for_each<SD>([&scale_sqr, &dq_sqr](const S& q_i, const S& dq_i, const T& atol_i){
        const T w_i = max_ref(atol_i, T(abs(q_i)));
        scale_sqr += w_i*w_i;
        dq_sqr += SD::norm_sqr(dq_i);
    }, std::forward_as_tuple(q.main), std::forward_as_tuple(q.variation, atol_));

    if (dq_sqr == 0){
        // J*delta_q is zero for every q, and so is its derivative
        for_each<typename SD::rhs_dtor>([](S& col_i){
            col_i = 0;
        }, col);
        SD::JD::for_each_column([](S& mat_ij, const S& col_i){
            mat_ij = col_i;
        }, [&col](const S& /*qj*/){
            return std::tie(col);
        }, std::tie(mat), q.main);
        return;
    }

    const T eps = EPS_4TH * sqrt(scale_sqr/dq_sqr);

    // Column j: [f(+h, +eps) - f(-h, +eps) - f(+h, -eps) + f(-h, -eps)] / (4*h*eps),
    // with f(a, b) evaluated at q + a*e_j + b*delta_q
    SD::JD::for_each_column([](S& mat_ij, const S& col_i){
        mat_ij = col_i;
    }, [&](S& yj, const S& qj, const T& atol_j){

        const T h_j = EPS_4TH * max_ref(atol_j, T(abs(qj)));

        // Along +delta_q
        mixed_for_each<SD>([&eps](S& y_i, const S& q_i, const S& dq_i){
            y_i = q_i + eps*dq_i;
        }, std::forward_as_tuple(y, q.main), std::forward_as_tuple(q.variation));
        const S yj_plus = yj;
        yj = yj_plus + h_j;
        ode_.Rhs(ydot1, t, y);
        yj = yj_plus - h_j;
        ode_.Rhs(ydot2, t, y);
        for_each<typename SD::rhs_dtor>([](S& col_i, const S& ydot1_i, const S& ydot2_i){
            col_i = ydot1_i - ydot2_i;
        }, col, ydot1, ydot2);

        // Along -delta_q
        mixed_for_each<SD>([&eps](S& y_i, const S& q_i, const S& dq_i){
            y_i = q_i - eps*dq_i;
        }, std::forward_as_tuple(y, q.main), std::forward_as_tuple(q.variation));
        const S yj_minus = yj;
        yj = yj_minus + h_j;
        ode_.Rhs(ydot1, t, y);
        yj = yj_minus - h_j;
        ode_.Rhs(ydot2, t, y);

        const T four_h_eps = 4*h_j*eps;
        for_each<typename SD::rhs_dtor>([&four_h_eps](S& col_i, const S& ydot1_i, const S& ydot2_i){
            col_i = (col_i - ydot1_i + ydot2_i) / four_h_eps;
        }, col, ydot1, ydot2);

        return std::tie(col);
    }, std::tie(mat), y, q.main, atol_);
}
// ==========================================================================


// ============================ VariationalODE ==============================

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::VariationalSolver(OdeType ode, T t0, State q0, T period, RealState rtol, RealRhs atol, T min_step, T max_step, T stepsize, int dir, EventList<T, State> events) :
    Base(VariationalOdeSys<T, SD, OdeType>(std::move(ode), q0, atol), t0, normalized_ics(q0), std::move(rtol), atol, min_step, max_step, stepsize, dir, std::move(events)),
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

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
auto VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::normalized_ics(State q0) -> State {
    detail::normalized<T, SD>(q0.variation, q0.variation);
    return q0;
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::elapsed_time() const{
    return this->t() - this->t_ics();
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::stretching_number() const{
    if (flagged){
        // The deviation vector was just renormalized, so the new period starts at unit norm.
        // The solver holds the old one until the next PerformStep applies it.
        return T(0);
    }
    // TODO : cache the stretching number, since calling fill_current_vector interpolates every time.
    decltype(auto) q = ycurrent_scratch_.get();
    THIS->FillCurrentState(q);
    return log(detail::rhs_norm<T, SD>(q.variation));
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::kick() const{
    if (flagged){
        // At the renormalization time t() == t_last_: the kick of the period that just ended
        return (logksi_ - logksi_last_)/(period_*this->direction());
    }
    return stretching_number()/(this->t() - t_last_);
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::period() const{
    return period_;
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::log_ksi() const{
    return logksi_ + this->stretching_number();
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::lyapunov_exponent() const{
    return np == 0 ? T{0} : T(log_ksi()/elapsed_time());
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::Reset(){
    Base::Reset();
    t_last_ = this->t_ics();
    t_next_ = t_last_ + period_*this->direction();
    np = 0;
    flagged = false;
    logksi_ =  0;
    logksi_last_ = 0;
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
bool VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::SetICs(T t0, State y0, T stepsize, int direction){
    // The norm of y0 must be non-zero
    if (all_true<typename SD::rhs_dtor>([](const value_t<T, SD>& v){
        // value_t itself is not guaranteed to be comparable to T
        return SD::norm_sqr(v) == 0;
    }, y0.variation)){
        return false;
    } else {
        return Base::SetICs(std::move(t0), normalized_ics(std::move(y0)), std::move(stepsize), direction);
    }
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::RhsMain(MainRhsState& out, const T& t, const MainState& q) const{
    this->ode().ode().Rhs(out, t, q);
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::JacMain(MainJacMat& out, const T& t, const MainState& q) const{
    // The dispatch of VariationalOdeSys: an explicitly provided Jacobian is used
    // whenever it exists, and a Nullable one that is null at runtime falls back to
    // finite differences rather than being called.
    this->ode().JacMain(out, t, q);
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::ReAdjust(const State& /*new_vector*/){
    // assertion, not an error, as the ReAdjust member function is restricted to the internal machinery and not intended for public use.
    assert(false && "ReAdjust is not supported in VariationalSolver because it would interfere with the renormalization process.");
}

// ----------------------------------------------------------------------------
// VIRTUAL INTERFACE ALIASES
// Overrides of the ChaoticSolver pure virtuals, forwarding to the non-virtual
// accessors above so that internal callers never pay for a virtual dispatch.
// ----------------------------------------------------------------------------

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::get_rhs_main(MainRhsState& out, const T& t, const MainState& q) const{
    RhsMain(out, t, q);
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
void VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::get_jac_main(MainJacMat& out, const T& t, const MainState& q) const{
    JacMain(out, t, q);
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::get_elapsed_time() const{
    return elapsed_time();
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::get_kick() const{
    return kick();
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::get_period() const{
    return period();
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::get_log_ksi() const{
    return log_ksi();
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::get_lyapunov_exponent() const{
    return lyapunov_exponent();
}

template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
T VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::get_stretching_number() const{
    return stretching_number();
}


template<UtilPolicy UP, typename SD, typename Stepper, typename T, typename OdeType, typename... Args>
pbox::Box<ChaoticSolver<T, SD, UP>> make_variational_solver(Stepper /*stepper*/, OdeType ode, T t0, state_t<T, VarSD<SD>> q0, T period, Args&&... args){

    constexpr SolverPolicy SP = UP == UtilPolicy::Virtual ? SolverPolicy::Virtual : SolverPolicy::RichVirtual;

    return pbox::make_box<VariationalSolver<Stepper, T, SD, OdeType, SP>>(std::move(ode), std::move(t0), std::move(q0), std::move(period), std::forward<Args>(args)...);
}


template<SolverPolicy SP, typename SD, typename Stepper, typename T, typename OdeType>
auto getVariationalSolver(Stepper /*stepper*/, OdeType ode, T t0, state_t<T, VarSD<SD>> q0, T period, real_state_t<T, VarSD<SD>> rtol, real_rhs_t<T, VarSD<SD>> atol, T min_step, T max_step, T stepsize, int direction, EventList<T, state_t<T, VarSD<SD>>> events){
    return VariationalSolver<Stepper, T, SD, OdeType, SP, void>(std::move(ode), std::move(t0), std::move(q0), std::move(period), std::move(rtol), std::move(atol), min_step, max_step, stepsize, direction, std::move(events));
}


template<typename Stepper, typename T, typename SD, typename OdeType, SolverPolicy SP, typename Derived>
template<typename... Args>
bool VariationalSolver<Stepper, T, SD, OdeType, SP, Derived>::PerformStep(Args&&... args) {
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
        logksi_ += log(detail::rhs_norm<T, SD>(flag_state_.variation));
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