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
class FinDiffOdeSystem : public OdeSystem<FinDiffOdeSystem<T, SD, Rhs>, T, SD>, public sys::FinDiffTrait<FinDiffOdeSystem<T, SD, Rhs>, T, SD>{
    static_assert(isRhsFunc<Rhs, T, state_t<T, SD>, rhs_t<T, SD>>, "Rhs cannot be called to fill the rhs of an ODE with this System Descriptor");

    using Interface = OdeSystem<FinDiffOdeSystem<T, SD, Rhs>, T, SD>;
    using FinDiff = sys::FinDiffTrait<FinDiffOdeSystem<T, SD, Rhs>, T, SD>;
public:
    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;
    using odesys_t = FinDiffOdeSystem;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;

    FinDiffOdeSystem(Rhs rhs, RealState scale) : FinDiff(std::move(scale)), rhs_(std::move(rhs)) {}

    // ================ OVERRIDDEN ===============
    void rhs(RhsState& out, const T& t, const State& q) const {
        this->rhs_(out, t, q);
    }

    using FinDiff::jac;
    using FinDiff::JdotV;
    using FinDiff::gradJdotV;
    // ===========================================

    using Interface::jac_approx;
    using FinDiff::jac_approx;

    const Rhs& rhs_func() const noexcept {
        return rhs_;
    }

private:
    Rhs rhs_;
};


template<typename T, typename SD, typename Rhs>
class GenericOdeSystem : public OdeSystem<GenericOdeSystem<T, SD, Rhs>, T, SD>, public sys::AutoDiffTrait<GenericOdeSystem<T, SD, Rhs>, T, SD>{
    static_assert(isRhsFunc<Rhs, T, state_t<T, SD>, rhs_t<T, SD>>, "Rhs cannot be called to fill the rhs of an ODE with this System Descriptor");
    static_assert(supportsDualRhs<Rhs, 1, T, SD>, "The Rhs of the ode system does not support duals: write it with `auto` parameters");
    static_assert(supportsDirDualRhs<Rhs, T, SD>, "The Rhs of the ode system does not support directional duals: write it with `auto` parameters");
    static_assert(isRhsFunc<Rhs, T, dual_state<dir_dual_t<T, SD>, SD, 1>, dual_rhs<dir_dual_t<T, SD>, SD, 1>>, "The Rhs of the ode system does not support duals of directional duals: write it with `auto` parameters");

    using AutoDiff = sys::AutoDiffTrait<GenericOdeSystem<T, SD, Rhs>, T, SD>;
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
    GenericOdeSystem(Rhs rhs, const State& proto) : AutoDiff(proto), rhs_(std::move(rhs)) {}

    // ================ OVERRIDDEN ===============
    // On states of any element type, duals among them
    template<typename U>
    void rhs(rhs_type<U, SD>& out, const T& t, const state_type<U, SD>& q) const {
        this->rhs_(out, t, q);
    }

    using AutoDiff::jac;
    using AutoDiff::JdotV;
    using AutoDiff::gradJdotV;
    using AutoDiff::rhs_and_JdotV;
    using AutoDiff::jac_and_gradJdotV;
    // ===========================================

    const Rhs& rhs_func() const noexcept {
        return rhs_;
    }

private:
    Rhs rhs_;
};


template<typename T, typename SD, typename Rhs, typename Jac>
class StiffOdeSystem : public OdeSystem<StiffOdeSystem<T, SD, Rhs, Jac>, T, SD>, public sys::StiffTrait<StiffOdeSystem<T, SD, Rhs, Jac>, T, SD>{
    static_assert(isRhsFunc<Rhs, T, state_t<T, SD>, rhs_t<T, SD>>, "Rhs cannot be called to fill the rhs of an ODE with this System Descriptor");
    static_assert(isRhsFunc<Jac, T, state_t<T, SD>, jacmat_t<T, SD>>, "Jac cannot be called to fill a Jacobian matrix for this System Descriptor");

    using Interface = OdeSystem<StiffOdeSystem<T, SD, Rhs, Jac>, T, SD>;
    using Stiff = sys::StiffTrait<StiffOdeSystem<T, SD, Rhs, Jac>, T, SD>;
    using FinDiff = sys::FinDiffTrait<StiffOdeSystem<T, SD, Rhs, Jac>, T, SD>;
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

    StiffOdeSystem(Rhs rhs, Jac jac, RealState scale) : Stiff(std::move(scale)), rhs_(std::move(rhs)), jac_(std::move(jac)) {}

    // ================ OVERRIDDEN ===============
    void rhs(RhsState& out, const T& t, const State& q) const {
        this->rhs_(out, t, q);
    }

    // The derivatives from the Jacobian given, or by finite differences where it is null
    void jac(JacMat& out, const T& t, const State& q) const {
        if (has_jac()){
            this->jac_(out, t, q);
        } else {
            FinDiff::jac(out, t, q);
        }
    }

    void JdotV(RhsState& out, const T& t, const State& q, const State& v) const {
        if (has_jac()){
            Stiff::JdotV(out, t, q, v);
        } else {
            FinDiff::JdotV(out, t, q, v);
        }
    }

    void gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const {
        if (has_jac()){
            Stiff::gradJdotV(out, t, q, v);
        } else {
            FinDiff::gradJdotV(out, t, q, v);
        }
    }
    // ===========================================

    using Interface::jac_approx;
    using Stiff::jac_approx;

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

} // namespace ode
