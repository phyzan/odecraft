#pragma once

#include <cassert>

#include <odecraft/Core/BaseSolver/BaseSolver.hpp>

namespace ode{

constexpr size_t BDF_MAX_ORDER = 5;

// ============================================================================
// DECLARATIONS
// ============================================================================

namespace detail{

template<typename T>
struct BDFCONSTS{
    std::array<T, BDF_MAX_ORDER+1> KAPPA;
    std::array<T, BDF_MAX_ORDER+1> GAMMA;
    std::array<T, BDF_MAX_ORDER+1> ALPHA;
    std::array<T, BDF_MAX_ORDER+1> ERR_CONST;

    BDFCONSTS();
};

struct NewtConv{
    bool converged;
    size_t n_iter;
    StepResult flag;
};

// The matrices of change_D, at their largest size: an order uses their leading (order+1) x (order+1) block
template<typename T>
using BDFMatrix = ndspan::FArray2D<T, BDF_MAX_ORDER+1, BDF_MAX_ORDER+1>;

template<typename T>
void compute_R(BDFMatrix<T>& R, size_t order, const T& factor);

/// @brief The backward differences of the solution: y, the solution itself (D[0] in the
/// literature), a state, and D[k] for k >= 1, its k-th backward difference, an rhs-state.
template<typename State, typename Rhs>
struct BDFDifferences{
    State y;
    std::array<Rhs, BDF_MAX_ORDER+2> diffs; // D[1], ..., D[BDF_MAX_ORDER+2]

    Rhs& operator[](size_t k){
        assert(k > 0 && "D[0] is the solution, y");
        return diffs[k-1];
    }

    const Rhs& operator[](size_t k) const{
        assert(k > 0 && "D[0] is the solution, y");
        return diffs[k-1];
    }
};

/// @brief The solution at t, out of the backward differences D at t2 of order `order`, for steps h.
template<typename T, typename SD>
void bdf_interp(state_t<T, SD>& result, const T& t, const T& t2, const T& h, const BDFDifferences<state_t<T, SD>, rhs_t<T, SD>>& D, size_t order);

} // namespace ode::detail


template<typename T, typename SD, typename OdeSys, typename Derived = void>
class BDF : public BaseSolver<GetDerived<BDF<T, SD, OdeSys, Derived>, Derived>, T, SD, OdeSys>{

    ODECRAFT_DERIVED_STEPPER;
    
    using Base = BaseSolver<GetDerived<BDF<T, SD, OdeSys, Derived>, Derived>, T, SD, OdeSys>;
    

public:
    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;

    static constexpr int ERR_EST_ORDER = 1;
    static constexpr bool IS_IMPLICIT = true;
    static constexpr size_t NEWTON_MAXITER = 4;

    BDF(OdeSys ode, T t0, State q0, RealState rtol, RealState atol, T min_step=0, T max_step=0, T stepsize=0, int dir=1);

    DEFAULT_RULE_OF_FOUR(BDF)

    void            Reset();
    bool            ValidateICs(const T& t0, const State& q0) const;

protected:

    StepResult      adapt_impl(T& t_out, T& habs_out, State& q_out, const T& t, const T& stepsize, const State& q_in);
    auto            local_interp_impl() const;
    void            ReAdjust(const State& new_vector);

private:

    // The solution, and its backward differences: D[k] is the k-th
    using Differences = detail::BDFDifferences<State, RhsState>;

    void    reset_impl_alone();

    detail::NewtConv solve_bdf_system(State& y, const State& y_pred, RhsState& d, RhsState& work, const T& t_new, const T& c, const RhsState& psi, const RealState& scale);

    // Rescales the differences to a step of `factor` times the current size. The iteration matrix
    // depends on the step size, so it also drops its LU factors.
    void    change_D(const T& factor);

    // After a failed attempt of size habs: moves habs, and the differences with it, to `factor` times
    // that, or to the floor (see shrink_step). False if the attempt was already at the floor.
    bool    shrink_attempt(T& habs, const T& factor, const T& habs_floor);

    void    set_prediction(State& y) const;

    void    set_psi(RhsState& psi) const;

    JacMat                      J_;
    JacMat                      A_;   // I - c*J, then its LU factors
    typename SD::JD::linalg::pivots_type piv_; // the row pivots of the factors in A_
    std::array<Differences, 2>  D_;  // change_D writes into the one that is not current
    detail::BDFMatrix<T>        R_, U_, RU_;
    detail::BDFCONSTS<T>        coefs_;
    T                           newton_tol_;
    size_t                      order_ = 1;
    size_t                      n_eq_steps_ = 0;
    size_t                      idx_D_ = 0;
    size_t                      U_order_ = 0; // the order U_ was computed for, 0 for none
    bool                        valid_LU_ = false;

    // the predicted solution of a step and a Newton correction, states, then psi, the accumulated
    // correction and a working rhs-state, and the error scale, a state with real elements
    worker_t<State>             ypred_scratch_;
    worker_t<State>             dy_scratch_;
    worker_t<RhsState>          psi_scratch_;
    worker_t<RhsState>          d_scratch_;
    worker_t<RhsState>          ydot_scratch_;
    worker_t<RealState>         scale_scratch_;

    // the Jacobian at the initial conditions that ValidateICs checks
    worker_t<JacMat>            jac_scratch_;

};

} // namespace ode

ODECRAFT_DECLARE_STEPPER(BDF, ode::BDF)
