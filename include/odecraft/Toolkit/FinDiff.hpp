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
 * @param dq The step along each element of q, a state in the units of q (e.g. from fill_findiff_steps).
 */
template<typename T, typename SD, typename Callable>
constexpr void jac_approx(Callable&& func, jacmat_t<T, SD>& out, state_t<T, SD>& y, rhs_t<T, SD>& ydot1, rhs_t<T, SD>& ydot2, const state_t<T, SD>& q, const state_t<T, SD>& dq){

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


// cbrt(EPS) of T, the relative step of a central difference. Not static: the epsilon of a
// multiprecision T follows its current precision. pow, since not every scalar type has a cbrt.
template<typename T>
T eps_cbrt(){
    return T(pow(std::numeric_limits<T>::epsilon(), T(1)/T(3)));
}


/**
 * @brief The steps of jac_approx around q: dq_i = cbrt(EPS) * max(scale_i, |q_i|).
 *  A central difference errs by ~h^2 in truncation and by ~EPS/h in roundoff, which balance at
 *  h ~ cbrt(EPS) of the size the function varies on, for an error of ~EPS^(2/3). That size is |q_i|,
 *  or scale_i, the typical size of the element, where q_i is near zero and its own size tells nothing.
 *
 * @param dq The steps, a state in the units of q, of the shape of q.
 * @param q The state to difference around.
 * @param scale The typical size of each element of q, in the units of q. Positive.
 */
template<typename T, typename SD>
void fill_findiff_steps(state_t<T, SD>& dq, const state_t<T, SD>& q, const real_state_t<T, SD>& scale){
    const T EPS_CBRT = eps_cbrt<T>();

    for_each<typename SD::state_dtor>([&EPS_CBRT](value_t<T, SD>& dq_i, const value_t<T, SD>& q_i, const T& scale_i){
        dq_i = EPS_CBRT * max_ref(scale_i, T(abs(q_i)));
    }, dq, q, scale);
}


/**
 * @brief The step h along the direction v that moves q by c of its size: with each element
 *  measured in units of w_i = max(scale_i, |q_i|), the size jac_approx steps it by, h*v has length c,
 *  so h = c / |v / w|. Along an axis e_j that is c * w_j, the step of jac_approx itself, whatever the
 *  sizes of the other elements. Zero when v is.
 *
 * @param c The relative step, e.g. cbrt(EPS) for a central difference.
 * @param q The state to difference around.
 * @param v The direction, a state in the units of q.
 * @param scale The typical size of each element of q, in the units of q. Positive.
 */
template<typename T, typename SD>
T directional_step(const T& c, const state_t<T, SD>& q, const state_t<T, SD>& v, const real_state_t<T, SD>& scale){
    using S = value_t<T, SD>;
    // |v / w|^2
    T v_sqr = 0;
    for_each<typename SD::state_dtor>([&v_sqr](const S& q_i, const S& v_i, const T& scale_i){
        const T w_i = max_ref(scale_i, T(abs(q_i)));
        v_sqr += SD::norm_sqr(v_i) / (w_i*w_i);
    }, q, v, scale);
    return v_sqr == 0 ? T(0) : T(c / sqrt(v_sqr));
}


// y = q + b*v, a point of a difference along v
template<typename T, typename SD>
void shift_along(state_t<T, SD>& y, const state_t<T, SD>& q, const T& b, const state_t<T, SD>& v){
    using S = value_t<T, SD>;
    for_each<typename SD::state_dtor>([&b](S& y_i, const S& q_i, const S& v_i){
        y_i = q_i + b*v_i;
    }, y, q, v);
}


/**
 * @brief Approximates J*v, the derivative of f along v, by a central difference:
 *  (f(q + h v) - f(q - h v)) / (2 h), with h = directional_step(cbrt(EPS), ...), as fill_findiff_steps
 *  chooses the steps of jac_approx. Makes 2 calls of func, or none when v is zero.
 *
 * @param func func(out, y): the rhs at the state y into out, an rhs-state. Fixes the time itself.
 * @param out J*v, an rhs-state of the shape of the rhs at q.
 * @param y Scratch state, for the shifted point.
 * @param ydot Scratch rhs-state.
 * @param q The state to difference around.
 * @param v The direction, a state in the units of q.
 * @param scale The typical size of each element of q, in the units of q. Positive.
 */
template<typename T, typename SD, typename Callable>
constexpr void jvp_approx(Callable&& func, rhs_t<T, SD>& out, state_t<T, SD>& y, rhs_t<T, SD>& ydot, const state_t<T, SD>& q, const state_t<T, SD>& v, const real_state_t<T, SD>& scale){

    using S = value_t<T, SD>;
    const T h = directional_step<T, SD>(eps_cbrt<T>(), q, v, scale);

    if (h == 0){
        for_each<typename SD::rhs_dtor>([](S& out_i){
            out_i = 0;
        }, out);
        return;
    }

    shift_along<T, SD>(y, q, h, v);
    func(out, y);

    shift_along<T, SD>(y, q, T(-h), v);
    func(ydot, y);

    const T two_h = 2*h;
    for_each<typename SD::rhs_dtor>([&two_h](S& out_i, const S& ydot_i){
        out_i = (out_i - ydot_i) / two_h;
    }, out, ydot);
}


/**
 * @brief Approximates dJ/dq * v, the Jacobian of J*v, by mixed central differences: column j is the
 *  second derivative of f along e_j and along v,
 *      [f(+h_j, +e) - f(-h_j, +e) - f(+h_j, -e) + f(-h_j, -e)] / (4 h_j e),
 *  with f(a, b) at q + a e_j + b v. Second differences amplify roundoff by 1/h^2, so the steps are
 *  EPS^(1/4) of the scale, h_j of max(scale_j, |q_j|) and e from directional_step, for an error of
 *  ~sqrt(EPS). Makes 4n calls of func, for a state of n elements, or none when v is zero.
 *
 * @param func func(out, y): the rhs at the state y into out, an rhs-state. Fixes the time itself.
 * @param out dJ/dq * v, written one column at a time with SD::JD::for_each_column.
 * @param y Scratch state, for the shifted point.
 * @param ydot1, ydot2 Scratch rhs-states: ydot1 gathers each column, ydot2 holds each evaluation.
 * @param q The state to difference around.
 * @param v The direction, a state in the units of q.
 * @param scale The typical size of each element of q, in the units of q. Positive.
 */
template<typename T, typename SD, typename Callable>
constexpr void grad_jvp_approx(Callable&& func, jacmat_t<T, SD>& out, state_t<T, SD>& y, rhs_t<T, SD>& ydot1, rhs_t<T, SD>& ydot2, const state_t<T, SD>& q, const state_t<T, SD>& v, const real_state_t<T, SD>& scale){

    using S = value_t<T, SD>;
    const T EPS_4TH = sqrt(sqrt(std::numeric_limits<T>::epsilon()));
    const T e = directional_step<T, SD>(EPS_4TH, q, v, scale);

    if (e == 0){
        // J*v is zero for every q, and so is its derivative
        for_each<typename SD::JD>([](S& out_ij){
            out_ij = 0;
        }, out);
        return;
    }

    SD::JD::for_each_column([](S& out_ij, const S& col_i){
        out_ij = col_i;
    }, [&](S& yj, const S& qj, const T& scale_j){

        const T h_j = EPS_4TH * max_ref(scale_j, T(abs(qj)));

        // Along +v: ydot1 = f(+h_j, +e) - f(-h_j, +e)
        shift_along<T, SD>(y, q, e, v);
        const S yj_plus = yj;
        yj = yj_plus + h_j;
        func(ydot1, y);
        yj = yj_plus - h_j;
        func(ydot2, y);
        for_each<typename SD::rhs_dtor>([](S& col_i, const S& f_i){
            col_i -= f_i;
        }, ydot1, ydot2);

        // Along -v: ydot1 -= f(+h_j, -e) - f(-h_j, -e)
        shift_along<T, SD>(y, q, T(-e), v);
        const S yj_minus = yj;
        yj = yj_minus + h_j;
        func(ydot2, y);
        for_each<typename SD::rhs_dtor>([](S& col_i, const S& f_i){
            col_i -= f_i;
        }, ydot1, ydot2);
        yj = yj_minus - h_j;
        func(ydot2, y);

        const T four_h_e = 4*h_j*e;
        for_each<typename SD::rhs_dtor>([&four_h_e](S& col_i, const S& f_i){
            col_i = (col_i + f_i) / four_h_e;
        }, ydot1, ydot2);

        return std::tie(ydot1);
    }, std::tie(out), y, q, scale);
}


/**
 * @brief Approximates dJ/dq * v from the Jacobian itself, by a central difference along v:
 *  (J(q + h v) - J(q - h v)) / (2 h), with h as in jvp_approx. A first difference, so it errs by
 *  ~EPS^(2/3), where grad_jvp_approx, which has only the rhs, errs by ~sqrt(EPS). Makes 2 calls of
 *  jac, or none when v is zero.
 *
 * @param jac jac(J, y): the Jacobian at the state y into J. Fixes the time itself.
 * @param out dJ/dq * v.
 * @param y Scratch state, for the shifted point.
 * @param J Scratch Jacobian, for the evaluation behind q.
 * @param q The state to difference around.
 * @param v The direction, a state in the units of q.
 * @param scale The typical size of each element of q, in the units of q. Positive.
 */
template<typename T, typename SD, typename Callable>
constexpr void grad_jvp_approx_by_jac(Callable&& jac, jacmat_t<T, SD>& out, state_t<T, SD>& y, jacmat_t<T, SD>& J, const state_t<T, SD>& q, const state_t<T, SD>& v, const real_state_t<T, SD>& scale){

    using S = value_t<T, SD>;
    const T h = directional_step<T, SD>(eps_cbrt<T>(), q, v, scale);

    if (h == 0){
        for_each<typename SD::JD>([](S& out_ij){
            out_ij = 0;
        }, out);
        return;
    }

    shift_along<T, SD>(y, q, h, v);
    jac(out, y);

    shift_along<T, SD>(y, q, T(-h), v);
    jac(J, y);

    const T two_h = 2*h;
    for_each<typename SD::JD>([&two_h](S& out_ij, const S& J_ij){
        out_ij = (out_ij - J_ij) / two_h;
    }, out, J);
}

} // namespace ode
