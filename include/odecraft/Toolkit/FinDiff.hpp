#pragma once

#include "Tools.hpp"
#include <tuple>


namespace ode{

namespace detail{

/**
 * @brief Approximates the Jacobian matrix using central finite differences.
 *  Performs (2 x n) function evaluations in the process, where n is the size of the state vector.
 * 
 * @tparam T The type of the elements.
 * @tparam SD The System Descriptor.
 * @tparam Callable The type of the callable object representing the function.
 * @param f The callable object representing the function.
 * @param out The Jacobian, written one column at a time with SD::JD::for_each_column
 * @param y Scratch state, for the shifted point
 * @param ydot1, ydot2 Scratch rhs-states, for the evaluations around it
 * @param t The current time.
 * @param q The current state vector (size n).
 * @param args What step_elem makes the step along each element of the state from: a real
 *  rhs-state (a tolerance) or an rhs-state (the steps themselves)
 */
template<typename T, typename SD, typename Args, typename Callable, typename StepCaller>
constexpr void jac_approx_impl(Callable&& func, StepCaller&& step_elem, jacmat_t<T, SD>& out, state_t<T, SD>& y, rhs_t<T, SD>& ydot1, rhs_t<T, SD>& ydot2, const T& t, const state_t<T, SD>& q, const Args& args){

    using S = value_t<T, SD>;

    copy_state<typename SD::state_dtor>(y, q);

    // Column j of the Jacobian, by central differences around q_j, into ydot2
    SD::JD::for_each_column([](S& J_ij, const S& df_i){
        J_ij = df_i;
    }, [&](S& yj, const S& qj, const auto& arg){

        const S vj = step_elem(arg, abs(qj));

        yj = qj - vj; //vj could be T or Scalar. The operation should work regardless
        func(ydot1, t, y);

        yj = qj + vj;
        func(ydot2, t, y);

        yj = qj; // restore it for the next column

        auto two_h = 2 * vj;
        SD::rhs_dtor::for_each([&two_h](S& ydot2_i, const S& ydot1_i){
            ydot2_i = (ydot2_i - ydot1_i) / two_h;
        }, ydot2, ydot1);
        return std::tie(ydot2);
    }, std::tie(out), y, q, args);
}

} // namespace ode::detail



template<typename T, typename SD, typename Callable>
constexpr void jac_approx_autostep(Callable&& func, jacmat_t<T, SD>& out, state_t<T, SD>& y, rhs_t<T, SD>& ydot1, rhs_t<T, SD>& ydot2, const T& t, const state_t<T, SD>& q, const real_rhs_t<T, SD>& ftol){

    const T EPS_SQRT = sqrt(std::numeric_limits<T>::epsilon());

    detail::jac_approx_impl<T, SD>(
        std::forward<Callable>(func),
        [&](const T& ftol_i, const T& abs_qi){
            return EPS_SQRT * max_ref(ftol_i, abs_qi);
        },
        out, y, ydot1, ydot2, t, q, ftol
    );
}

// delta_q holds the step along each element of the state, a displacement
template<typename T, typename SD, typename Callable>
constexpr void jac_approx_explicit(Callable&& func, jacmat_t<T, SD>& out, state_t<T, SD>& y, rhs_t<T, SD>& ydot1, rhs_t<T, SD>& ydot2, const T& t, const state_t<T, SD>& q, const rhs_t<T, SD>& delta_q){

    detail::jac_approx_impl<T, SD>(
        std::forward<Callable>(func),
        [&](const value_t<T, SD>& dq_i, const T& /*abs_qi*/){
            return dq_i;
        },
        out, y, ydot1, ydot2, t, q, delta_q
    );
}

}; // namespace ode