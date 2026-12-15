#pragma once

/**
 * @file problems.hpp
 * @brief Reference ODE systems with known solutions or Jacobians, and how the tests turn them into
 * the ode::OdeSystem a solver takes.
 *
 * A problem is a struct with an Rhs(out, t, q), and maybe a Jac(J, t, q). One written with `auto`
 * parameters can be called on dual numbers, so as_system makes it a GenericOdeSystem, whose
 * Jacobian is by automatic differentiation. The *WithJac variants become StiffOdeSystems, with
 * the Jacobian given, and the Plain* variants, which pin the state type, plain OdeSystems, with
 * the Jacobian by finite differences.
 */

#include "states.hpp"

#include <cmath>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>

namespace odetest {


/**
 * @brief The harmonic oscillator x'' = -x, as q = (x, v), q' = (v, -x).
 *
 * The reference trajectory used throughout is the one through q(0) = (1, 0): q(t) = (cos t, -sin t).
 * Its first component crosses zero at t = pi/2 + k*pi, decreasing for even k and increasing for odd k.
 */
struct Oscillator {

    static void Rhs(auto& out, const auto& /*t*/, const auto& q){
        out[0] = q[1];
        out[1] = -q[0];
    }

    /// @brief The reference trajectory at time t
    template<typename SD, typename T>
    static state_t<T, SD> at(const T& t){
        const T c = cos(t);
        const T s = sin(t);
        return make_state<SD, T>({c, T(-s)});
    }

    /// @brief The constant Jacobian [[0, 1], [-1, 0]]
    template<typename SD, typename T>
    static void jacobian(jacmat_t<T, SD>& J){
        J(0, 0) = 0; J(0, 1) = 1;
        J(1, 0) = -1; J(1, 1) = 0;
    }
};

/// @brief The oscillator for states of SD only: no autodiff, so the solvers use finite differences.
template<typename T, typename SD>
struct PlainOscillator {
    void Rhs(rhs_t<T, SD>& out, const T& t, const state_t<T, SD>& q) const { Oscillator::Rhs(out, t, q); }
};

/// @brief The oscillator with its exact Jacobian.
template<typename T, typename SD>
struct OscillatorWithJac : PlainOscillator<T, SD> {
    void Jac(jacmat_t<T, SD>& J, const T& /*t*/, const state_t<T, SD>& /*q*/) const { Oscillator::jacobian<SD, T>(J); }
};


/**
 * @brief The oscillator, until its right-hand side turns into NaN past t_fail.
 *
 * Integrating past t_fail (in the direction `dir`) makes every stepper fail its step with a
 * non-finite state, which is how the tests stop a solver at a known point.
 */
struct PoisonedOscillator {
    double t_fail;
    int dir = 1;

    void Rhs(auto& out, const auto& t, const auto& q) const {
        const bool poisoned = dir * (to_double(t) - t_fail) > 0;
        const double poison = poisoned ? std::numeric_limits<double>::quiet_NaN() : 0.0;
        out[0] = q[1] + poison;
        out[1] = -q[0];
    }
};


/**
 * @brief Uniform motion, q' = (1, -1): q(t) = q(t0) + (t - t0) * (1, -1).
 *
 * Linear in t, so every stepper integrates it exactly, whatever its step, and so does every
 * dense output, but for rounding (see uniform_motion_tolerance). That makes event times and
 * dense output exactly predictable even across huge steps, which is what the tests of several
 * events within one step rely on.
 */
struct UniformMotion {
    static void Rhs(auto& out, const auto& /*t*/, const auto& q){
        out[0] = q[0]*0 + 1;
        out[1] = q[1]*0 - 1;
    }
};

/**
 * @brief How closely a stepper's states and dense output follow uniform motion, in unit steps.
 *
 * 20 epsilon, but 100 for DOP853. Its dense output adds up coefficients of several hundred,
 * which cancel exactly on a constant right-hand side but are rounded, and summed, in T: that
 * leaves up to tens of epsilon in the interpolated state, and so in an event time located on it.
 */
template<typename Stepper, typename T>
double uniform_motion_tolerance(){
    return (std::is_same_v<Stepper, ode::tags::DOP853> ? 100 : 20) * epsilon<T>();
}


/**
 * @brief The stiff Prothero-Robinson problem, q' = lambda*(q - cos t) - sin t.
 *
 * Its solution through q(0) = 1 is cos t for any lambda, and lambda = -1000 makes it stiff:
 * an explicit stepper is held to |h| < 2/|lambda| by stability alone, an implicit one is not.
 */
struct StiffDecay {
    static constexpr double lambda = -1000;

    static void Rhs(auto& out, const auto& t, const auto& q){
        out[0] = lambda * (q[0] - cos(t)) - sin(t);
    }
};


/**
 * @brief A nonlinear system with a dense, state- and time-dependent Jacobian:
 *     f = (sin(q0) + q0*q1,  exp(-q1)*q0^2 + t*q1)
 */
struct Nonlinear {

    static void Rhs(auto& out, const auto& t, const auto& q){
        out[0] = sin(q[0]) + q[0]*q[1];
        out[1] = exp(-q[1])*q[0]*q[0] + t*q[1];
    }

    /// @brief J(i, j) = df_i/dq_j
    template<typename SD, typename T>
    static void jacobian(jacmat_t<T, SD>& J, const T& t, const state_t<T, SD>& q){
        const T e = exp(-q[1]);
        J(0, 0) = T(cos(q[0])) + q[1];  J(0, 1) = q[0];
        J(1, 0) = 2*q[0]*e;             J(1, 1) = T(-q[0]*q[0]*e) + t;
    }

    /// @brief B(i, j) = sum_k d^2 f_i / (dq_j dq_k) * dq_k, the derivative of J along dq
    template<typename SD, typename T>
    static void jacobian_derivative(jacmat_t<T, SD>& B, const state_t<T, SD>& q, const state_t<T, SD>& dq){
        const T e = exp(-q[1]);
        B(0, 0) = T(-sin(q[0])*dq[0]) + dq[1];
        B(0, 1) = dq[0];
        B(1, 0) = 2*e*dq[0] - 2*q[0]*e*dq[1];
        B(1, 1) = -2*q[0]*e*dq[0] + q[0]*q[0]*e*dq[1];
    }
};

/**
 * @brief How closely the Jacobian a system provides matches Nonlinear::jacobian computed in a test.
 *
 * To rounding only, not exactly: the compiler may evaluate the test's copy, at a constant point, at
 * compile time, while the solver's calls the math library. Differences would be off by about
 * epsilon^(2/3), so this still tells which Jacobian the solver used.
 */
template<typename T>
double own_jacobian_rounding(){
    return 4 * epsilon<T>();
}

/// @brief The nonlinear system for states of SD only: its Jacobian by finite differences.
template<typename T, typename SD>
struct PlainNonlinear {
    void Rhs(rhs_t<T, SD>& out, const T& t, const state_t<T, SD>& q) const { Nonlinear::Rhs(out, t, q); }
};

/// @brief The nonlinear system with its exact Jacobian.
template<typename T, typename SD>
struct NonlinearWithJac : PlainNonlinear<T, SD> {
    void Jac(jacmat_t<T, SD>& J, const T& t, const state_t<T, SD>& q) const { Nonlinear::jacobian<SD, T>(J, t, q); }
};

/// @brief The scale, the typical size of each coordinate, of the systems the tests build: their
/// coordinates are of order one.
inline constexpr double default_scale = 1;

/// @brief The Rhs of a problem, problem.Rhs(out, t, q), as the callable an ode::OdeSystem holds.
/// It takes whatever the problem's Rhs takes, so a generic one is still called on duals.
template<typename Problem>
struct RhsOf {
    Problem problem;

    template<typename Out, typename Time, typename Q>
        requires requires(const Problem& p, Out& out, const Time& t, const Q& q){ p.Rhs(out, t, q); }
    void operator()(Out& out, const Time& t, const Q& q) const { problem.Rhs(out, t, q); }
};

/// @brief The Jacobian of a problem, problem.Jac(J, t, q), as the callable a StiffOdeSystem holds.
template<typename Problem>
struct JacOf {
    Problem problem;

    template<typename Out, typename Time, typename Q>
        requires requires(const Problem& p, Out& J, const Time& t, const Q& q){ p.Jac(J, t, q); }
    void operator()(Out& J, const Time& t, const Q& q) const { problem.Jac(J, t, q); }
};

template<typename Problem, typename T, typename SD>
concept HasJac = requires(const Problem& p, jacmat_t<T, SD>& J, const T& t, const state_t<T, SD>& q){ p.Jac(J, t, q); };

/**
 * @brief The ode::OdeSystem of a problem, for the states shaped like `like`, with scale in every
 *  coordinate: a StiffOdeSystem if it has a Jac, a GenericOdeSystem if its Rhs takes duals, an
 *  OdeSystem otherwise. An ode::OdeSystem is returned unchanged.
 */
template<typename SD, typename T, typename Problem>
auto as_system(Problem problem, const state_t<T, SD>& like, const T& scale = T(default_scale)){
    if constexpr (ode::traits::isOdeSystem<Problem, T, SD>){
        return problem;
    } else {
        using Rhs = RhsOf<Problem>;
        auto scale_state = uniform_like<SD, T>(like, scale);
        if constexpr (HasJac<Problem, T, SD>){
            return ode::define_stiff_ode_system<T, SD>(Rhs{problem}, JacOf<Problem>{problem}, std::move(scale_state));
        } else if constexpr (ode::supportsDualRhs<Rhs, 1, T, SD> && ode::supportsDirDualRhs<Rhs, T, SD>){
            return ode::define_generic_ode_system<T, SD>(Rhs{std::move(problem)}, std::move(scale_state));
        } else {
            return ode::define_ode_system<T, SD>(Rhs{std::move(problem)}, std::move(scale_state));
        }
    }
}

/// @brief The ode::OdeSystem that as_system makes of a problem.
template<typename SD, typename T, typename Problem>
using system_t = decltype(as_system<SD, T>(std::declval<Problem>(), std::declval<const state_t<T, SD>&>()));

/// @brief The ode::OdeSystem of a solver.
template<typename Solver>
using system_of = typename std::remove_cvref_t<Solver>::ode_system_type;

/// @brief Whether a system's Jacobian is by automatic differentiation: it is a GenericOdeSystem,
/// whose Rhs takes duals.
template<typename Sys>
inline constexpr bool has_autodiff_jac = false;

template<typename T, typename SD, typename Rhs, typename Derived>
inline constexpr bool has_autodiff_jac<ode::GenericOdeSystem<T, SD, Rhs, Derived>> = true;

/// @brief Whether a system holds a Jacobian of the user's, which may be nullable.
template<typename Sys>
inline constexpr bool has_user_jac = requires(const Sys& sys){ sys.jac_func(); };

/// @brief Whether a system's Jacobian is by finite differences only.
template<typename Sys>
inline constexpr bool has_findiff_jac = !has_autodiff_jac<Sys> && !has_user_jac<Sys>;

/// @brief The nonlinear system as type-erased callables, with a Jacobian that may be null.
template<typename T, typename SD>
using NullableNonlinear = ode::StiffOdeSystem<T, SD,
    std::function<void(rhs_t<T, SD>&, T, const state_t<T, SD>&)>,
    std::function<void(jacmat_t<T, SD>&, T, const state_t<T, SD>&)>>;

template<typename T, typename SD>
NullableNonlinear<T, SD> nullable_nonlinear(bool with_jacobian, const T& scale = T(default_scale)){
    std::function<void(jacmat_t<T, SD>&, T, const state_t<T, SD>&)> jac = nullptr;
    if (with_jacobian){
        jac = [](jacmat_t<T, SD>& J, T t, const state_t<T, SD>& q){ Nonlinear::jacobian<SD, T>(J, t, q); };
    }
    return NullableNonlinear<T, SD>(
        [](rhs_t<T, SD>& out, T t, const state_t<T, SD>& q){ Nonlinear::Rhs(out, t, q); },
        std::move(jac),
        uniform_like<SD, T>(make_state<SD, T>({T(0), T(0)}), scale));
}


/**
 * @brief The linear saddle q' = (q0, -q1), whose finite-time Lyapunov exponent is known exactly.
 *
 * A deviation vector d obeys d' = diag(1, -1) d, so |d(t)| = |(e^t d0, e^-t d1)|, and the
 * largest Lyapunov exponent estimated over [t0, t0 + T] is log(|d(T)|/|d(0)|)/T, for either sign of T.
 */
struct Saddle {

    static void Rhs(auto& out, const auto& /*t*/, const auto& q){
        out[0] = q[0];
        out[1] = -q[1];
    }

    template<typename SD, typename T>
    static void jacobian(jacmat_t<T, SD>& J){
        J(0, 0) = 1; J(0, 1) = 0;
        J(1, 0) = 0; J(1, 1) = -1;
    }

    /// @brief log(|d(T)|/|d(0)|)/T for the deviation d(0) = (d0, d1), after the time T (of either sign)
    template<typename T>
    static T lyapunov_exponent(const T& T_elapsed, const T& d0, const T& d1){
        const T grown = exp(2*T_elapsed)*d0*d0 + exp(-2*T_elapsed)*d1*d1;
        const T initial = d0*d0 + d1*d1;
        return T(log(grown/initial)) / (2*T_elapsed);
    }
};

template<typename T, typename SD>
struct PlainSaddle {
    void Rhs(rhs_t<T, SD>& out, const T& t, const state_t<T, SD>& q) const { Saddle::Rhs(out, t, q); }
};

template<typename T, typename SD>
struct SaddleWithJac : PlainSaddle<T, SD> {
    void Jac(jacmat_t<T, SD>& J, const T& /*t*/, const state_t<T, SD>& /*q*/) const { Saddle::jacobian<SD, T>(J); }
};

} // namespace odetest
