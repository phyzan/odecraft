#pragma once

#include "SystemTraits.hpp" // IWYU pragma: keep


namespace ode{

// Stops the compilation where Derived only inherits METHOD from CLS, whose own calls Derived's: it
// would call itself forever
#define ODECRAFT_REQUIRE_DEFINED(CLS, METHOD)                                                               \
    static_assert(!requires { requires std::is_same_v<decltype(&Derived::METHOD), decltype(&CLS::METHOD)>; }, \
                  "The ode system does not define " #METHOD ", which is needed here: define it, or bring it "  \
                  "in from one of the traits in ode::sys (see SystemTraits.hpp)")

/*
The interface of an ode system, dq/dt = f(t, q), through which the solvers reach it. Derived is the
system itself. It holds nothing and computes nothing: Derived writes each method, or takes it from a
trait of ode::sys (see SystemTraits.hpp). Factory.hpp has the ready-made systems, for an f given as a
callable.
*/
template<typename Derived, typename T, typename SD>
class OdeSystem{
public:
    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;
    using odesys_t = Derived;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;

    // ============== MUST OVERRIDE ==============
    void rhs(RhsState& out, const T& t, const State& q) const {
        ODECRAFT_REQUIRE_DEFINED(OdeSystem, rhs);
        THIS->rhs(out, t, q);
    }

    void jac(JacMat& out, const T& t, const State& q) const {
        ODECRAFT_REQUIRE_DEFINED(OdeSystem, jac);
        THIS->jac(out, t, q);
    }
    // ===========================================

    // The Jacobian by central differences, with the steps dq, a state in the units of q
    void jac_approx(JacMat& out, const T& t, const State& q, const State& dq, buffer_t<State, RhsState, RhsState> buffer) const {
        ::ode::jac_approx<T, SD>([this, &t](RhsState& out_, const State& q_){
            THIS->rhs(out_, t, q_);
        }, out, std::get<0>(buffer), std::get<1>(buffer), std::get<2>(buffer), q, dq);
    }

    // ==================== OVERRIDE ====================

    // Override only if these methods are needed.
    // They are assumed to be implemented in some dynamical systems,
    // have concrete implementations in the some derived classes

    // J*v, the derivative of the rhs along v, a state in the units of q
    void    JdotV(RhsState& out, const T& t, const State& q, const State& v) const {
        ODECRAFT_REQUIRE_DEFINED(OdeSystem, JdotV);
        THIS->JdotV(out, t, q, v);
    }

    // dJ/dq * v, the Jacobian of J*v, for a fixed v
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const {
        ODECRAFT_REQUIRE_DEFINED(OdeSystem, gradJdotV);
        THIS->gradJdotV(out, t, q, v);
    }

    // f and J*v together, for the variational equations. By rhs and then JdotV by default: a system
    // that gets both from one evaluation overrides it
    void    rhs_and_JdotV(RhsState& f, RhsState& Jv, const T& t, const State& q, const State& v) const {
        THIS->rhs(f, t, q);
        THIS->JdotV(Jv, t, q, v);
    }

    // J and dJ/dq*v together, for the Jacobian of the variational equations. By jac and then
    // gradJdotV by default: a system that gets both from one evaluation overrides it
    void    jac_and_gradJdotV(JacMat& J, JacMat& B, const T& t, const State& q, const State& v) const {
        THIS->jac(J, t, q);
        THIS->gradJdotV(B, t, q, v);
    }
    // ==================================================

};

template<typename Derived, typename T, typename SD>
class NonAutonomousOdeSystem : public OdeSystem<Derived, T, SD>{};

template<typename Derived, typename T, typename SD>
class AutonomousOdeSystem : public OdeSystem<Derived, T, SD>{
public:
    using Base = OdeSystem<Derived, T, SD>;
    using typename Base::State;
    using typename Base::RhsState;
    using typename Base::JacMat;

    // ============== MUST OVERRIDE ==============
    void rhs_auto(RhsState& out, const State& q) const {
        ODECRAFT_REQUIRE_DEFINED(AutonomousOdeSystem, rhs_auto);
        THIS->rhs_auto(out, q);
    }

    void jac_auto(JacMat& out, const State& q) const {
        ODECRAFT_REQUIRE_DEFINED(AutonomousOdeSystem, jac_auto);
        THIS->jac_auto(out, q);
    }
    // ===========================================


    // ------------- Overrides from Base --------------
    void rhs(RhsState& out, const T& /*t*/, const State& q) const {
        THIS->rhs_auto(out, q);
    }

    void jac(JacMat& out, const T& /*t*/, const State& q) const {
        THIS->jac_auto(out, q);
    }
    // ------------------------------------------------
};

#undef ODECRAFT_REQUIRE_DEFINED


namespace traits{

template<typename F, typename T, typename SD>
concept isOdeSystem = std::is_base_of_v<OdeSystem<F, T, SD>, F>;

template<typename F, typename T, typename SD>
concept isAutonomousSystem = std::is_base_of_v<AutonomousOdeSystem<F, T, SD>, F>;

template<typename F, typename T, typename SD>
concept isNonAutonomousSystem = std::is_base_of_v<NonAutonomousOdeSystem<F, T, SD>, F>;

} // namespace ode::traits

} // namespace ode
