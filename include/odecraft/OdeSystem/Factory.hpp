#pragma once

#include "OdeSystem.hpp"
#include "SystemTraits.hpp"


/**
 * @file Factory.hpp
 * @brief Ready-made ode systems, for a right-hand side f given as a callable, so that most problems
 *        need no class of their own.
 *
 * The Rhs is called as rhs(dq_dt, t, q): it writes f(t, q) into dq_dt, an rhs-state, from the time t
 * and the state q. The three systems differ only in how they compute the derivatives of f, which
 * only the implicit steppers (BDF) and the variational solvers use. Each is made by its own factory:
 *
 *  | Factory                                         | System                          | Derivatives                   |
 *  |-------------------------------------------------|---------------------------------|-------------------------------|
 *  | define_ode_system<T, SD>(rhs, scale)            | FinDiffOdeSystem<T, SD, Rhs>    | by central finite differences |
 *  | define_generic_ode_system<T, SD>(rhs, proto)    | GenericOdeSystem<T, SD, Rhs>    | by automatic differentiation  |
 *  | define_stiff_ode_system<T, SD>(rhs, jac, scale) | StiffOdeSystem<T, SD, Rhs, Jac> | from the Jacobian given       |
 *
 * The factories deduce the types of the callables, so T and SD are the only template arguments to give:
 *
 * @code
 * auto oscillator = ode::define_ode_system<T, SD>([](auto& dq_dt, const auto& t, const auto& q){
 *     dq_dt[0] = q[1];
 *     dq_dt[1] = -q[0];
 * }, scale);
 * @endcode
 *
 * The Rhs and the Jacobian may throw: the exception propagates out of the stepping call, and leaves
 * the solver stopped on its last accepted state, with the status Interrupted, until new initial
 * conditions are set.
 *
 * A system that none of these fits is a class of its own, deriving from OdeSystem (OdeSystem.hpp),
 * which can take its derivatives from the traits in SystemTraits.hpp: these three are built that way.
 */

namespace ode{

/**
 * @brief An ode system whose derivatives are all by central finite differences of its Rhs. Made by
 *        define_ode_system.
 *
 * The Rhs is any callable rhs(dq_dt, t, q) on the states of SD, with T as their real type: unlike
 * that of a GenericOdeSystem, it need not be generic.
 *
 * The steps of the finite differences follow the scale given: dq_i = cbrt(eps) * max(scale_i, |q_i|)
 * (see fill_findiff_steps), the step that balances truncation against roundoff in a central
 * difference. The size of a coordinate is its own where it is large, and scale_i where it is near
 * zero and its own tells nothing.
 *
 * @tparam T   The real scalar type.
 * @tparam SD  The system descriptor.
 * @tparam Rhs The type of the right-hand side.
 */
template<typename T, typename SD, typename Rhs>
class FinDiffOdeSystem : public OdeSystem<FinDiffOdeSystem<T, SD, Rhs>, T, SD>{
    static_assert(isRhsFunc<Rhs, T, state_t<T, SD>, rhs_t<T, SD>>, "Rhs cannot be called to fill the rhs of an ODE with this System Descriptor");

    using Interface = OdeSystem<FinDiffOdeSystem<T, SD, Rhs>, T, SD>;
public:
    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;
    using odesys_t = FinDiffOdeSystem;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;

    /**
     * @param rhs   The right-hand side, rhs(dq_dt, t, q).
     * @param scale The typical size of each coordinate, in the units of the coordinates: a state of
     *              real elements, all positive, or the constructor throws std::logic_error. It sets
     *              the steps of the finite differences only, not the tolerances of a solver.
     */
    FinDiffOdeSystem(Rhs rhs, RealState scale) : rhs_(std::move(rhs)), findiffs_(std::move(scale)) {}

    // ================ OVERRIDDEN ===============
    void rhs(RhsState& out, const T& t, const State& q) const {
        this->rhs_(out, t, q);
    }

    // -------------- Additional jac_approx overloads ----------------
    // With the steps dq, a state in the units of q
    void jac_approx(JacMat& out, const T& t, const State& q, const State& dq) const {
        findiffs_.jac_approx([&](RhsState& out_, const State& q_){
            this->rhs(out_, t, q_);
        }, out, q, dq);
    }

    // With the steps that the scale sets
    void jac_approx(JacMat& out, const T& t, const State& q) const {
        findiffs_.jac_approx([&](RhsState& out_, const State& q_){
            this->rhs(out_, t, q_);
        }, out, q);
    }
    // ---------------------------------------------------------------


    // ---------------- jac override ----------------
    void jac(JacMat& out, const T& t, const State& q) const {
        this->jac_approx(out, t, q);
    }
    // ----------------------------------------------

    // ------------- OdeSystem overrides ------------

    // J*v, the derivative of the rhs along v, a state in the units of q: by a central difference
    // along v by default (see jvp_approx)
    void    JdotV(RhsState& out, const T& t, const State& q, const State& v) const {
        findiffs_.JdotV([&](RhsState& out_, const State& q_){
            this->rhs(out_, t, q_);
        }, nullptr, out, q, v);
    }

    // dJ/dq * v, the Jacobian of J*v, for a fixed v: by mixed central differences along each axis
    // and along v by default (see grad_jvp_approx)
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const {
        findiffs_.gradJdotV([&](RhsState& out_, const State& q_){
            this->rhs(out_, t, q_);
        }, nullptr, out, q, v);
    }
    // ----------------------------------------------
    // ===========================================

    using Interface::jac_approx;

    const Rhs& rhs_func() const noexcept {
        return rhs_;
    }

private:
    Rhs rhs_;
    sys::FinDiffTrait<T, SD> findiffs_;
};


/**
 * @brief An ode system whose derivatives are all by automatic differentiation of its Rhs, exact to
 *        rounding. Made by define_generic_ode_system.
 *
 * The Rhs is called on states of dual numbers as well as of T, so it must be generic, written with
 * `auto` parameters:
 *
 * @code
 * auto lorenz = ode::define_generic_ode_system<T, SD>([](auto& dq_dt, const auto& t, const auto& q){
 *     dq_dt[0] = 10 * (q[1] - q[0]);
 *     ...
 * }, q0);
 * @endcode
 *
 * An Rhs written for T alone stops the compilation at a static assertion. There are no steps to
 * choose, so there is no scale.
 *
 * @tparam T   The real scalar type.
 * @tparam SD  The system descriptor.
 * @tparam Rhs The type of the right-hand side, generic over the element type of its states.
 */
template<typename T, typename SD, typename Rhs>
class GenericOdeSystem : public OdeSystem<GenericOdeSystem<T, SD, Rhs>, T, SD>{
    static_assert(isRhsFunc<Rhs, T, state_t<T, SD>, rhs_t<T, SD>>, "Rhs cannot be called to fill the rhs of an ODE with this System Descriptor");
    static_assert(supportsDualRhs<Rhs, 1, T, SD>, "The Rhs of the ode system does not support duals: write it with `auto` parameters");
    static_assert(supportsDirDualRhs<Rhs, T, SD>, "The Rhs of the ode system does not support directional duals: write it with `auto` parameters");
    static_assert(isRhsFunc<Rhs, T, dual_state<dir_dual_t<T, SD>, SD, 1>, dual_rhs<dir_dual_t<T, SD>, SD, 1>>, "The Rhs of the ode system does not support duals of directional duals: write it with `auto` parameters");
public:
    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;
    using odesys_t = GenericOdeSystem;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;

    /**
     * @param rhs   The right-hand side, rhs(dq_dt, t, q), with `auto` parameters.
     * @param proto Any state of the shape of those of the system, e.g. the initial one: it sizes the
     *              dual states the derivatives are computed in, when the states of SD are
     *              dynamically sized. Its values are not used.
     */
    GenericOdeSystem(Rhs rhs, const State& proto) : rhs_(std::move(rhs)), autodiffs_(proto) {}

    // ================ OVERRIDDEN ===============
    // On states of any element type, duals among them
    template<typename U>
    void rhs(rhs_type<U, SD>& out, const T& t, const state_type<U, SD>& q) const {
        this->rhs_(out, t, q);
    }


    // ---------------- jac override ----------------
    void jac(JacMat& out, const T& t, const State& q) const {
        autodiffs_.jac([&](auto& out_, const auto& q_){
            this->rhs(out_, t, q_);
        }, out, q);
    }
    // ----------------------------------------------

    // ------------- OdeSystem overrides ------------

    // J*v, the derivative of the rhs along v, a state in the units of q
    void    JdotV(RhsState& out, const T& t, const State& q, const State& v) const {
        autodiffs_.JdotV([&](auto& out_, const auto& q_){
            this->rhs(out_, t, q_);
        }, nullptr, out, q, v);
    }

    // dJ/dq * v, the Jacobian of J*v, for a fixed v
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const {
        autodiffs_.gradJdotV([&](auto& out_, const auto& q_){
            this->rhs(out_, t, q_);
        }, nullptr, out, q, v);
    }
    // ----------------------------------------------

    // f and J*v together, from one evaluation of the rhs
    void    rhs_and_JdotV(RhsState& f, RhsState& Jv, const T& t, const State& q, const State& v) const {
        autodiffs_.rhs_and_JdotV([&](auto& out_, const auto& q_){
            this->rhs(out_, t, q_);
        }, nullptr, f, Jv, q, v);
    }

    // J and dJ/dq*v together, for the Jacobian of the variational equations, from one evaluation of
    // the rhs
    void    jac_and_gradJdotV(JacMat& J, JacMat& B, const T& t, const State& q, const State& v) const {
        autodiffs_.jac_and_gradJdotV([&](auto& out_, const auto& q_){
            this->rhs(out_, t, q_);
        }, nullptr, J, B, q, v);
    }

    // ===========================================

    const Rhs& rhs_func() const noexcept {
        return rhs_;
    }

private:
    Rhs rhs_;
    sys::AutoDiffTrait<T, SD> autodiffs_;
};


/**
 * @brief An ode system with its Jacobian given. Made by define_stiff_ode_system.
 *
 * The Jacobian is called as jac(J, t, q), and writes J(i, j) = df_i/dq_j. Of what the variational
 * solvers also use, J*v (JdotV) is the product with it, and dJ/dq*v (gradJdotV) a central difference
 * of jac along v, with a step that follows the scale as in a FinDiffOdeSystem.
 *
 * A nullable Jac (e.g. a std::function, or a function pointer) may be null, which has_jac() tells:
 * every derivative is then by finite differences of the Rhs, as in a FinDiffOdeSystem.
 *
 * @tparam T   The real scalar type.
 * @tparam SD  The system descriptor.
 * @tparam Rhs The type of the right-hand side.
 * @tparam Jac The type of the Jacobian.
 */
template<typename T, typename SD, typename Rhs, typename Jac>
class StiffOdeSystem : public OdeSystem<StiffOdeSystem<T, SD, Rhs, Jac>, T, SD>{
    static_assert(isRhsFunc<Rhs, T, state_t<T, SD>, rhs_t<T, SD>>, "Rhs cannot be called to fill the rhs of an ODE with this System Descriptor");
    static_assert(isRhsFunc<Jac, T, state_t<T, SD>, jacmat_t<T, SD>>, "Jac cannot be called to fill a Jacobian matrix for this System Descriptor");

    using Interface = OdeSystem<StiffOdeSystem<T, SD, Rhs, Jac>, T, SD>;
public:
    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;
    using odesys_t = StiffOdeSystem;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;

    static constexpr bool hasNullableJac = isNullable<Jac>;

    /**
     * @param rhs   The right-hand side, rhs(dq_dt, t, q).
     * @param jac   Its Jacobian, jac(J, t, q), or null where Jac is nullable.
     * @param scale The typical size of each coordinate, in the units of the coordinates: a state of
     *              real elements, all positive, or the constructor throws std::logic_error. It sets
     *              the steps of the finite differences only (see FinDiffOdeSystem).
     */
    StiffOdeSystem(Rhs rhs, Jac jac, RealState scale) : rhs_(std::move(rhs)), jac_(std::move(jac)), stiff_trait_(std::move(scale)) {}

    // ================ OVERRIDDEN ===============
    void rhs(RhsState& out, const T& t, const State& q) const {
        this->rhs_(out, t, q);
    }

    // The derivatives from the Jacobian given, or by finite differences where it is null
    void jac(JacMat& out, const T& t, const State& q) const {
        if (has_jac()){
            this->jac_(out, t, q);
        } else {
            stiff_trait_.jac_approx([&](RhsState& out_, const State& q_){
            this->rhs(out_, t, q_);
        }, out, q);
        }
    }

    void JdotV(RhsState& out, const T& t, const State& q, const State& v) const {
        if (has_jac()){
            stiff_trait_.JdotV(nullptr, [&](JacMat& out_, const State& q_){
                this->jac(out_, t, q_);
            }, out, q, v);
        } else {
            const sys::FinDiffTrait<T, SD>& fd = stiff_trait_;
            fd.JdotV([&](RhsState& out_, const State& q_){
                this->rhs(out_, t, q_);
            }, nullptr, out, q, v);
        }
    }

    void gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const {
        if (has_jac()){
            stiff_trait_.gradJdotV(nullptr,
            [&](JacMat& out_, const State& q_){
                    this->jac(out_, t, q_);
                }, out, q, v);
        } else {
            const sys::FinDiffTrait<T, SD>& fd = stiff_trait_;
            fd.gradJdotV([&](RhsState& out_, const State& q_){
                this->rhs(out_, t, q_);
            }, nullptr, out, q, v);
        }
    }
    // ===========================================

    using Interface::jac_approx;
    // With the steps dq, a state in the units of q
    void jac_approx(JacMat& out, const T& t, const State& q, const State& dq) const {
        const sys::FinDiffTrait<T, SD>& fd = stiff_trait_;
        fd.jac_approx([&](RhsState& out_, const State& q_){
            this->rhs(out_, t, q_);
        }, out, q, dq);
    }

    // With the steps that the scale sets
    void jac_approx(JacMat& out, const T& t, const State& q) const {
        const sys::FinDiffTrait<T, SD>& fd = stiff_trait_;
        fd.jac_approx([&](RhsState& out_, const State& q_){
            this->rhs(out_, t, q_);
        }, out, q);
    }

    // Whether jac() is the Jacobian given, and not finite differences
    bool has_jac() const noexcept {
        if constexpr (hasNullableJac){
            return !(jac_ == nullptr);
        } else {
            return true;
        }
    }

    const Rhs& rhs_func() const noexcept {
        return rhs_;
    }

    const Jac& jac_func() const noexcept {
        return jac_;
    }

private:
    Rhs rhs_;
    Jac jac_;
    sys::StiffTrait<T, SD> stiff_trait_;
};


/**
 * @brief An ode system whose derivatives are by central finite differences of rhs.
 *
 * @tparam T  The real scalar type.
 * @tparam SD The system descriptor.
 * @param rhs   The right-hand side, rhs(dq_dt, t, q).
 * @param scale The typical size of each coordinate, in the units of the coordinates: positive. It
 *              sets the steps of the finite differences (see FinDiffOdeSystem).
 * @return A FinDiffOdeSystem<T, SD, Rhs>.
 * @throws std::logic_error if an element of scale is not positive.
 */
template<typename T, typename SD, typename Rhs>
auto define_ode_system(Rhs rhs, real_state_t<T, SD> scale){
    return FinDiffOdeSystem<T, SD, Rhs>{std::move(rhs), std::move(scale)};
}

/**
 * @brief An ode system whose derivatives are by automatic differentiation of rhs.
 *
 * @tparam T  The real scalar type.
 * @tparam SD The system descriptor.
 * @param rhs   The right-hand side, rhs(dq_dt, t, q), written with `auto` parameters: it is called on
 *              dual numbers too, and compiling stops at a static assertion otherwise.
 * @param proto Any state of the shape of those of the system, e.g. the initial one: it sizes the dual
 *              states of dynamically sized systems. Its values are not used.
 * @return A GenericOdeSystem<T, SD, Rhs>.
 */
template<typename T, typename SD, typename Rhs>
auto define_generic_ode_system(Rhs rhs, const state_t<T, SD>& proto){
    return GenericOdeSystem<T, SD, Rhs>{std::move(rhs), proto};
}

/**
 * @brief An ode system with its Jacobian given.
 *
 * @tparam T  The real scalar type.
 * @tparam SD The system descriptor.
 * @param rhs   The right-hand side, rhs(dq_dt, t, q).
 * @param jac   The Jacobian, jac(J, t, q), which writes J(i, j) = df_i/dq_j. Where Jac is nullable
 *              (e.g. a std::function) and jac is null, the derivatives are by finite differences of rhs.
 * @param scale The typical size of each coordinate, in the units of the coordinates: positive. It
 *              sets the steps of the finite differences (see StiffOdeSystem).
 * @return A StiffOdeSystem<T, SD, Rhs, Jac>.
 * @throws std::logic_error if an element of scale is not positive.
 */
template<typename T, typename SD, typename Rhs, typename Jac>
auto define_stiff_ode_system(Rhs rhs, Jac jac, real_state_t<T, SD> scale){
    return StiffOdeSystem<T, SD, Rhs, Jac>{std::move(rhs), std::move(jac), std::move(scale)};
}

} // namespace ode
