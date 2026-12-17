#pragma once

#include "OdeSystem.hpp"
#include "SystemTraits.hpp"


/*
Ready-made ode systems, for an f given as a callable, rhs(out, t, q), so that most problems need no
class of their own. They differ in how they compute the derivatives of f, each made by its own factory:

    FinDiffOdeSystem  (define_ode_system):         by finite differences
    GenericOdeSystem  (define_generic_ode_system): by automatic differentiation
    StiffOdeSystem    (define_stiff_ode_system):   from the Jacobian given, jac(out, t, q). A nullable
                                                   one that is null falls back to finite differences

The factories deduce the types of the callables. T and SD are given explicitly:

    auto ode = define_ode_system<T, SD>([](auto& out, const auto& t, const auto& q){ ... }, scale);

scale is the typical size of each coordinate, in the units of the coordinates. Positive. With the
coordinates themselves it sets the steps of the finite differences (see fill_findiff_steps and
directional_step).
*/

namespace ode{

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

    // proto is any state of the shape of those of the system, e.g. the initial one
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

    // J*v, the derivative of the rhs along v, a state in the units of q: by a central difference
    // along v by default (see jvp_approx)
    void    JdotV(RhsState& out, const T& t, const State& q, const State& v) const {
        autodiffs_.JdotV([&](auto& out_, const auto& q_){
            this->rhs(out_, t, q_);
        }, nullptr, out, q, v);
    }

    // dJ/dq * v, the Jacobian of J*v, for a fixed v: by mixed central differences along each axis
    // and along v by default (see grad_jvp_approx)
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const {
        autodiffs_.gradJdotV([&](auto& out_, const auto& q_){
            this->rhs(out_, t, q_);
        }, nullptr, out, q, v);
    }
    // ----------------------------------------------

    void    rhs_and_JdotV(RhsState& f, RhsState& Jv, const T& t, const State& q, const State& v) const {
        autodiffs_.rhs_and_JdotV([&](auto& out_, const auto& q_){
            this->rhs(out_, t, q_);
        }, nullptr, f, Jv, q, v);
    }

    // J and dJ/dq*v together, for the Jacobian of the variational equations. By jac and then
    // gradJdotV by default: a system that gets both from one evaluation overrides it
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


// An ode system whose derivatives are by finite differences, with steps that follow the scale
template<typename T, typename SD, typename Rhs>
auto define_ode_system(Rhs rhs, real_state_t<T, SD> scale){
    return FinDiffOdeSystem<T, SD, Rhs>{std::move(rhs), std::move(scale)};
}

// An ode system whose derivatives are by automatic differentiation: rhs is called on duals, so it is
// written with `auto` parameters. proto is any state of the shape of those of the system, e.g. the
// initial one: there are no steps to choose, so no scale
template<typename T, typename SD, typename Rhs>
auto define_generic_ode_system(Rhs rhs, const state_t<T, SD>& proto){
    return GenericOdeSystem<T, SD, Rhs>{std::move(rhs), proto};
}

// An ode system with its Jacobian given, jac(out, t, q), which writes out(i, j) = df_i/dq_j. Where jac
// is nullable (e.g. a std::function) and null, the derivatives are by finite differences
template<typename T, typename SD, typename Rhs, typename Jac>
auto define_stiff_ode_system(Rhs rhs, Jac jac, real_state_t<T, SD> scale){
    return StiffOdeSystem<T, SD, Rhs, Jac>{std::move(rhs), std::move(jac), std::move(scale)};
}

struct JacPolicy{
    struct WithAutoDiff{};
    struct WithFinDiff{};
};

template<typename T>
concept ValidJacPolicy =
    std::same_as<T, JacPolicy::WithAutoDiff> ||
    std::same_as<T, JacPolicy::WithFinDiff>;

} // namespace ode
