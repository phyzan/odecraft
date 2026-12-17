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

#undef ODECRAFT_REQUIRE_DEFINED


namespace traits{

template<typename F, typename T, typename SD>
concept isOdeSystem = std::is_base_of_v<OdeSystem<F, T, SD>, F>;

template<typename F, typename T, typename SD>
concept isAutonomousSytem = requires (F f, const state_t<T, SD>& q, rhs_t<T, SD>& out, jacmat_t<T, SD>& J) {
    { f.rhs(out, q) } -> std::same_as<void>;
    { f.jac(J, q) } -> std::same_as<void>;
};


} // namespace ode::traits

/*
Map a class/struct that has an rhs and jac function, both independent of time,
into an ODE system of the form rhs(out, t, q) and jac(out, t, q), so that
it has the required time-dependent signature of a general ODE system.

It can be paired with e.g. the AutoDiffTrait, by inheriting from this class and that trait
*/
template<typename T, typename SD, typename DynamicalSystem>
class AutonomousSystemMap : public OdeSystem<AutonomousSystemMap<T, SD, DynamicalSystem>, T, SD>{
    static_assert(traits::isAutonomousSytem<DynamicalSystem, T, SD>, "The dynamical system typename is not an autonomous dynamical system");
public:
    AutonomousSystemMap(DynamicalSystem system) : system_(std::move(system)) {}

    // Written generically, in case autodiff is used.
    // otherwise, only the default overload of the methods
    // will be compiled

    template<typename U>
    void rhs(rhs_type<U, SD>& out, const T& /*t*/, const state_type<U, SD>& q) const {
        return system_.rhs(out, q);
    }

    template<typename U>
    void jac(jacmat_type<U, SD>& out, const T& /*t*/, const state_type<U, SD>& q) const {
        return system_.jac(out, q);
    }

private:
    DynamicalSystem system_;
};

} // namespace ode
