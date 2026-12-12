#pragma once

#include <limits>
#include <tuple>

#include "Tools.hpp"


namespace ode{

/**
 * @brief Approximates the Jacobian, J(i, j) = df_i/dq_j, by central differences: column j is
 *  (f(q + dq_j e_j) - f(q - dq_j e_j)) / (2 dq_j). Makes 2n calls of func, for a state of n elements.
 *
 * @tparam T The real type of the solver.
 * @tparam SD The System Descriptor.
 * @param func func(out, y): the rhs at the state y into out, an rhs-state. Fixes the time itself.
 * @param out The Jacobian, written one column at a time with SD::JD::for_each_column.
 * @param y Scratch state, for the shifted point. It holds q again on return.
 * @param ydot1, ydot2 Scratch rhs-states, for the evaluations around it.
 * @param q The state to difference around.
 * @param dq The step along each element of q, a displacement (e.g. from fill_findiff_steps).
 */
template<typename T, typename SD, typename Callable>
constexpr void jac_approx(Callable&& func, jacmat_t<T, SD>& out, state_t<T, SD>& y, rhs_t<T, SD>& ydot1, rhs_t<T, SD>& ydot2, const state_t<T, SD>& q, const rhs_t<T, SD>& dq){

    using S = value_t<T, SD>;

    copy_state<typename SD::state_dtor>(y, q);

    // Column j of the Jacobian, by central differences around q_j, into ydot2
    SD::JD::for_each_column([](S& J_ij, const S& df_i){
        J_ij = df_i;
    }, [&](S& yj, const S& qj, const S& dqj){

        yj = qj - dqj;
        func(ydot1, y);

        yj = qj + dqj;
        func(ydot2, y);

        yj = qj; // restore it for the next column

        auto two_h = 2 * dqj;
        for_each<typename SD::rhs_dtor>([&two_h](S& ydot2_i, const S& ydot1_i){
            ydot2_i = (ydot2_i - ydot1_i) / two_h;
        }, ydot2, ydot1);
        return std::tie(ydot2);
    }, std::tie(out), y, q, dq);
}


/**
 * @brief The steps of jac_approx around q that follow a tolerance: dq_i = sqrt(EPS) * max(ftol_i, |q_i|).
 *  Each element moves by sqrt(EPS) of its size, the step that balances truncation and roundoff,
 *  and an element below ftol_i, which counts as zero, by sqrt(EPS) of ftol_i.
 *
 * @param dq The steps, an rhs-state of the shape of the rhs at q.
 * @param q The state to difference around.
 * @param ftol The size below which an element counts as zero, e.g. the absolute tolerance.
 */
template<typename T, typename SD>
void fill_findiff_steps(rhs_t<T, SD>& dq, const state_t<T, SD>& q, const real_rhs_t<T, SD>& ftol){
    // Not static: the epsilon of a multiprecision T follows its current precision
    const T EPS_SQRT = sqrt(std::numeric_limits<T>::epsilon());

    mixed_for_each<SD>([&](const value_t<T, SD>& q_i, value_t<T, SD>& dq_i, const T& ftol_i){
        dq_i = EPS_SQRT * max_ref(ftol_i, T(abs(q_i)));
    }, std::forward_as_tuple(q), std::forward_as_tuple(dq, ftol));
}

} // namespace ode
