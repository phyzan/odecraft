#pragma once

#include <stdexcept>
#include <type_traits>
#include <utility>
#include <array>

#include <odecraft/Toolkit/FinDiff.hpp>
#include <odecraft/Toolkit/Scratch.hpp>
#include <odecraft/Toolkit/Tools.hpp>


namespace ode{

template<typename Derived, typename T, typename SD>
class BaseOdeSystem {
public:

    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;
    using odesys_t = Derived;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;

    BaseOdeSystem(RealState scale) :
        scale_(std::move(scale)),
        state_buffer_({state_like<T, SD>(scale_), state_like<T, SD>(scale_)}),
        rhs_buffer_({rhs_like<T, SD>(scale_), rhs_like<T, SD>(scale_)}) {

        const bool scale_is_positive = all_true<typename SD::state_dtor>(
            [](const T& scale_i){
                return scale_i > 0;
            }, scale_);

        if (!scale_is_positive){
            throw std::logic_error("The scale of the state must be positive across all elements");
        }
    }

    // ============== MUST OVERRIDE ==============
    void rhs(RhsState& out, const T& t, const State& q) const noexcept(!detail::rhs_may_throw) {
        static_assert(!std::is_same_v<decltype(&Derived::rhs), decltype(&BaseOdeSystem::rhs)>,
                    "Derived must define rhs(out, t, q)");
        THIS->rhs(out, t, q);
    }
    // ===========================================

    // The Jacobian, by central differences with the steps that the scale sets
    void    jac(JacMat& out, const T& t, const State& q) const noexcept(!detail::rhs_may_throw) {
        return THIS->jac_approx(out, t, q);
    }

    // J*v, the derivative of the rhs along v, a state in the units of q: by a central difference
    // along v by default (see jvp_approx)
    void    JdotV(RhsState& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
        decltype(auto) y = state_buffer_[0].get();
        decltype(auto) ydot = rhs_buffer_[0].get();
        ::ode::jvp_approx<T, SD>([this, &t](RhsState& out_, const State& q_){
            THIS->rhs(out_, t, q_);
        }, out, y, ydot, q, v, scale_);
    }

    // dJ/dq * v, the Jacobian of J*v, for a fixed v: by mixed central differences along each axis
    // and along v by default (see grad_jvp_approx)
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
        decltype(auto) y = state_buffer_[0].get();
        decltype(auto) ydot1 = rhs_buffer_[0].get();
        decltype(auto) ydot2 = rhs_buffer_[1].get();
        ::ode::grad_jvp_approx<T, SD>([this, &t](RhsState& out_, const State& q_){
            THIS->rhs(out_, t, q_);
        }, out, y, ydot1, ydot2, q, v, scale_);
    }

    // f and J*v together, for the variational equations. By rhs and then JdotV by default: a system
    // that gets both from one evaluation overrides it
    void    rhs_and_JdotV(RhsState& f, RhsState& Jv, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
        THIS->rhs(f, t, q);
        THIS->JdotV(Jv, t, q, v);
    }

    // J and dJ/dq*v together, for the Jacobian of the variational equations. By jac and then
    // gradJdotV by default: a system that gets both from one evaluation overrides it
    void    jac_and_gradJdotV(JacMat& J, JacMat& B, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
        THIS->jac(J, t, q);
        THIS->gradJdotV(B, t, q, v);
    }

    // The Jacobian by central differences, with the steps that the scale sets
    void    jac_approx(JacMat& out, const T& t, const State& q) const noexcept(!detail::rhs_may_throw){
        decltype(auto) dq = state_buffer_[0].get();
        fill_findiff_steps<T, SD>(dq, q, scale_);
        THIS->jac_approx(out, t, q, dq);
    }

    // The Jacobian by central differences, with the steps dq, a state in the units of q
    void    jac_approx(JacMat& out, const T& t, const State& q, const State& dq) const noexcept(!detail::rhs_may_throw){
        decltype(auto) y = state_buffer_[1].get();
        decltype(auto) ydot1 = rhs_buffer_[0].get();
        decltype(auto) ydot2 = rhs_buffer_[1].get();

        ::ode::jac_approx<T, SD>([this, &t](RhsState& out_, const State& q_){
            THIS->rhs(out_, t, q_);
        }, out, y, ydot1, ydot2, q, dq);
    }

    const RealState& scale() const noexcept {
        return scale_;
    }

    // ---- Do NOT call the derivatives (jac, jac_approx, JdotV, ...) while using these ----
    const auto& state_buffers() const {
        return state_buffer_;
    }

    const auto& rhs_buffers() const {
        return rhs_buffer_;
    }
    // -----------------------------------------------------------------
    
protected:

    RealState               scale_;
    std::array<worker_t<State>, 2> state_buffer_;
    std::array<worker_t<RhsState>, 2> rhs_buffer_;
};

/*
An ODE system: the Rhs, f(out, t, q), and scale, the typical size of each coordinate, in the units of
the coordinates. With the coordinates themselves it sets the steps of the finite differences that
approximate the derivatives of the rhs (see fill_findiff_steps and directional_step).

Three kinds, each made by its own factory:
    OdeSystem         (define_ode_system):         the derivatives by finite differences
    GenericOdeSystem  (define_generic_ode_system): the derivatives by automatic differentiation
    StiffOdeSystem    (define_stiff_ode_system):   the Jacobian given by the user, or a nullable one
                                                   that falls back to finite differences when null

Derived is the class that derives from one of them, if any, as in BaseOdeSystem.
*/
template<typename T, typename SD, typename RhsCaller, typename Derived = void>
class OdeSystem : public BaseOdeSystem<GetDerived<OdeSystem<T, SD, RhsCaller, Derived>, Derived>, T, SD> {
    static_assert(isRhsFunc<RhsCaller, T, state_t<T, SD>, rhs_t<T, SD>>, "RhsCaller cannot be called to fill the rhs of an ODE with this System Descriptor");
public:
    using Base = BaseOdeSystem<GetDerived<OdeSystem<T, SD, RhsCaller, Derived>, Derived>, T, SD>;
    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;

    OdeSystem() = delete;

    OdeSystem(RhsCaller rhs, RealState scale) : Base(std::move(scale)), rhs_(std::move(rhs)) {}

    void    rhs(RhsState& out, const T& t, const State& q) const noexcept(!detail::rhs_may_throw) {
        this->rhs_(out, t, q);
    }

    const RhsCaller& rhs_func() const noexcept {
        return rhs_;
    }

protected:

    RhsCaller               rhs_;
};


/*
An ODE system whose Rhs is generic enough to be called on duals, which give its derivatives exactly:
the Jacobian with duals of order 1, J*v with directional duals along v, and dJ/dq*v with duals of
order 1 whose scalars are directional duals along v, if the Rhs takes those too.
*/
template<typename T, typename SD, typename RhsCaller, typename Derived = void>
class GenericOdeSystem : public OdeSystem<T, SD, RhsCaller, GetDerived<GenericOdeSystem<T, SD, RhsCaller, Derived>, Derived>>{
    static_assert(supportsDualRhs<RhsCaller, 1, T, SD>, "The Rhs of the ode system does not support duals");
    static_assert(supportsDirDualRhs<RhsCaller, T, SD>, "The Rhs of the ode system does not support directional duals");

    // A dual over the state whose scalars are directional duals along v: the gradient of f_i holds
    // row i of J in its values, and row i of dJ/dq*v in their derivatives
    using JacDual = dual_type<dir_dual_t<T, SD>, SD, 1>;
    using JacDualState = state_type<JacDual, SD>;
    using JacDualRhs = rhs_type<JacDual, SD>;

    static constexpr bool JAC_DUALS = isRhsFunc<RhsCaller, T, JacDualState, JacDualRhs>;

public:
    using Base = OdeSystem<T, SD, RhsCaller, GetDerived<GenericOdeSystem<T, SD, RhsCaller, Derived>, Derived>>;
    using value_type = typename Base::value_type;

    // What the Rhs writes when called on duals
    template<int Order>
    using DualRhs = dual_rhs_t<T, SD, Order>;

    template<int Order>
    using DualState = dual_state_t<T, SD, Order>;

    using State = typename Base::State;
    using RhsState = typename Base::RhsState;
    using RealState = typename Base::RealState;
    using JacMat = typename Base::JacMat;

    GenericOdeSystem(RhsCaller rhs, RealState scale);

    // The Rhs, as OdeSystem calls it, beside the overload on duals below
    using Base::rhs;

    // ================ OVERRIDDEN ===============
    // The Jacobian, by automatic differentiation
    void    jac(JacMat& out, const T& t, const State& q) const noexcept(!detail::rhs_may_throw);

    // J*v, by one Rhs call on directional duals along v
    void    JdotV(RhsState& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw);

    // dJ/dq*v, by one Rhs call on duals of directional duals along v if the Rhs takes them, else by
    // finite differences
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw);

    // f and J*v from the same Rhs call on directional duals
    void    rhs_and_JdotV(RhsState& f, RhsState& Jv, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw);

    // J and dJ/dq*v from the same Rhs call on duals of directional duals, if the Rhs takes them
    void    jac_and_gradJdotV(JacMat& J, JacMat& B, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw);
    // ===========================================

    // ========== ADDITIONAL OVERLOADS ===========
    template<int Order>
    void    rhs(DualRhs<Order>& out, const T& t, const DualState<Order>& q) const noexcept(!detail::rhs_may_throw) {
        static_assert(supportsDualRhs<RhsCaller, Order, T, SD>, "The Rhs of the ode system does not support duals of order `Order`");
        this->rhs_(out, t, q);
    }
    // ===========================================

private:
    // The Rhs at q + eps*v, on directional duals, into out: f in the values, J*v in the derivatives
    void    rhs_dir(dir_rhs_t<T, SD>& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw);

    // The Rhs at q + eps*v, on duals over the state of directional duals, into out: the gradient
    // of f_i holds row i of J in its values, and row i of dJ/dq*v in their derivatives
    void    rhs_jac_duals(JacDualRhs& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) requires JAC_DUALS;

    // The duals of the variables of the state, which the autodiff Jacobian moves to each point
    mutable DualState<1>    y_duals;
    worker_t<DualRhs<1>>    ydot_dual_scratch;

    // For JdotV
    worker_t<dir_state_t<T, SD>> y_dir_scratch;
    worker_t<dir_rhs_t<T, SD>>   ydot_dir_scratch;

    // For gradJdotV: the variables, made once, and the rhs the Rhs writes from them
    [[no_unique_address]] mutable detail::concrete_if<JAC_DUALS, JacDualState> y_jac_duals;
    [[no_unique_address]] detail::scratch_if<JAC_DUALS, JacDualRhs>            ydot_jac_scratch;
};


template<typename T, typename SD, typename RhsCaller, typename Derived>
GenericOdeSystem<T, SD, RhsCaller, Derived>::GenericOdeSystem(RhsCaller rhs, RealState scale) : Base(std::move(rhs), std::move(scale)){
    const RealState& scale_ = this->scale_;

    decltype(auto) ydot_duals = ydot_dual_scratch.get();
    SD::resize_like(ydot_duals, scale_);

    // The duals of the variables are made once, of the shape of scale. Only their values change,
    // and every call sets them first
    xdiff::set_variables<value_type, typename SD::state_dtor, 1>(y_duals, state_like<T, SD>(scale_));

    decltype(auto) y_dir = y_dir_scratch.get();
    decltype(auto) ydot_dir = ydot_dir_scratch.get();
    SD::state_dtor::resize_like(y_dir, scale_);
    SD::resize_like(ydot_dir, scale_);

    if constexpr (JAC_DUALS){
        // Likewise, with their direction too in the values that each call sets
        decltype(auto) ydot_jac = ydot_jac_scratch.get();
        SD::resize_like(ydot_jac, scale_);
        dir_state_t<T, SD> dir_proto{};
        SD::state_dtor::resize_like(dir_proto, scale_);
        xdiff::set_variables<dir_dual_t<T, SD>, typename SD::state_dtor, 1>(y_jac_duals, dir_proto);
    }
}

template<typename T, typename SD, typename RhsCaller, typename Derived>
void GenericOdeSystem<T, SD, RhsCaller, Derived>::jac(JacMat& out, const T& t, const State& q) const noexcept(!detail::rhs_may_throw) {
    decltype(auto) out_duals = ydot_dual_scratch.get();
    set_variable_values<SD>(y_duals, q);
    this->template rhs<1>(out_duals, t, y_duals);

    // Row i of the Jacobian is the gradient of f_i, of the shape of the state
    SD::JD::for_each_row(
        [](value_type& out_ij, const value_type& dfi_dxj){
            out_ij = dfi_dxj;
        },
        [](const dual_t<T, SD, 1>& fi){
            return std::tie(fi.grad());
        },
        std::tie(out), out_duals);
}

template<typename T, typename SD, typename RhsCaller, typename Derived>
void GenericOdeSystem<T, SD, RhsCaller, Derived>::rhs_dir(dir_rhs_t<T, SD>& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
    using D = dir_dual_t<T, SD>;
    decltype(auto) y_dir = y_dir_scratch.get();
    for_each<typename SD::state_dtor>([](D& y_i, const value_type& q_i, const value_type& v_i){
        y_i = D(q_i, typename D::state_type{v_i});
    }, y_dir, q, v);
    this->rhs_(out, t, std::as_const(y_dir));
}

template<typename T, typename SD, typename RhsCaller, typename Derived>
void GenericOdeSystem<T, SD, RhsCaller, Derived>::rhs_jac_duals(JacDualRhs& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) requires JAC_DUALS {
    // Only the values of the variables change: their derivatives along the state were set once
    using D = dir_dual_t<T, SD>;
    for_each<typename SD::state_dtor>([](JacDual& var_i, const value_type& q_i, const value_type& v_i){
        var_i.value() = D(q_i, typename D::state_type{v_i});
    }, y_jac_duals, q, v);
    this->rhs_(out, t, std::as_const(y_jac_duals));
}

template<typename T, typename SD, typename RhsCaller, typename Derived>
void GenericOdeSystem<T, SD, RhsCaller, Derived>::JdotV(RhsState& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
    using D = dir_dual_t<T, SD>;
    decltype(auto) ydot_dir = ydot_dir_scratch.get();
    rhs_dir(ydot_dir, t, q, v);
    for_each<typename SD::rhs_dtor>([](value_type& out_i, const D& ydot_i){
        out_i = ydot_i.grad()[0];
    }, out, ydot_dir);
}

template<typename T, typename SD, typename RhsCaller, typename Derived>
void GenericOdeSystem<T, SD, RhsCaller, Derived>::rhs_and_JdotV(RhsState& f, RhsState& Jv, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
    using D = dir_dual_t<T, SD>;
    decltype(auto) ydot_dir = ydot_dir_scratch.get();
    rhs_dir(ydot_dir, t, q, v);
    for_each<typename SD::rhs_dtor>([](value_type& f_i, value_type& Jv_i, const D& ydot_i){
        f_i = ydot_i.value();
        Jv_i = ydot_i.grad()[0];
    }, f, Jv, ydot_dir);
}

template<typename T, typename SD, typename RhsCaller, typename Derived>
void GenericOdeSystem<T, SD, RhsCaller, Derived>::gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
    if constexpr (JAC_DUALS){
        using D = dir_dual_t<T, SD>;
        decltype(auto) ydot_jac = ydot_jac_scratch.get();
        rhs_jac_duals(ydot_jac, t, q, v);
        SD::JD::for_each_row([](value_type& B_ij, const D& dfi_dqj){
            B_ij = dfi_dqj.grad()[0];
        }, [](const JacDual& f_i){
            return std::tie(f_i.grad());
        }, std::tie(out), ydot_jac);
    } else {
        Base::gradJdotV(out, t, q, v);
    }
}

template<typename T, typename SD, typename RhsCaller, typename Derived>
void GenericOdeSystem<T, SD, RhsCaller, Derived>::jac_and_gradJdotV(JacMat& J, JacMat& B, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
    if constexpr (JAC_DUALS){
        using D = dir_dual_t<T, SD>;
        decltype(auto) ydot_jac = ydot_jac_scratch.get();
        rhs_jac_duals(ydot_jac, t, q, v);
        const auto row_i = [](const JacDual& f_i){
            return std::tie(f_i.grad());
        };
        SD::JD::for_each_row([](value_type& J_ij, const D& dfi_dqj){
            J_ij = dfi_dqj.value();
        }, row_i, std::tie(J), ydot_jac);
        SD::JD::for_each_row([](value_type& B_ij, const D& dfi_dqj){
            B_ij = dfi_dqj.grad()[0];
        }, row_i, std::tie(B), ydot_jac);
    } else {
        Base::jac_and_gradJdotV(J, B, t, q, v);
    }
}


/*
An ODE system with a Jacobian given by the user, jac(out, t, q). A nullable one (e.g. a std::function)
that is null falls back to finite differences.
*/
template<typename T, typename SD, typename RhsCaller, typename JacobianCaller, typename Derived = void>
class StiffOdeSystem : public OdeSystem<T, SD, RhsCaller, GetDerived<StiffOdeSystem<T, SD, RhsCaller, JacobianCaller, Derived>, Derived>>{
    static_assert(isRhsFunc<JacobianCaller, T, state_t<T, SD>, jacmat_t<T, SD>>, "JacobianCaller cannot be called to fill a Jacobian matrix for this System Descriptor");
public:
    using Base = OdeSystem<T, SD, RhsCaller, GetDerived<StiffOdeSystem<T, SD, RhsCaller, JacobianCaller, Derived>, Derived>>;
    using State = typename Base::State;
    using RhsState = typename Base::RhsState;
    using RealState = typename Base::RealState;
    using JacMat = typename Base::JacMat;
    using jac_caller = JacobianCaller;

    static constexpr bool hasNullableJac = isNullable<JacobianCaller>;

    StiffOdeSystem(RhsCaller rhs, JacobianCaller jac, RealState scale) :
        Base(std::move(rhs), std::move(scale)),
        jac_(std::move(jac)),
        jm_scratch_(jacmat_like<T, SD>(this->scale_)){}

    // ================ OVERRIDDEN ===============
    void    jac(JacMat& out, const T& t, const State& q) const noexcept(!detail::rhs_may_throw) {
        if constexpr (hasNullableJac){
            if (this->jac_ == nullptr){
                return this->jac_approx(out, t, q);
            }
        }
        this->jac_(out, t, q);
    }

    // J*v, with the user's Jacobian, or by finite differences where it is null
    void    JdotV(RhsState& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
        if constexpr (hasNullableJac){
            if (this->jac_ == nullptr){
                return Base::JdotV(out, t, q, v);
            }
        }
        decltype(auto) J = jm_scratch_.get();
        this->jac_(J, t, q);
        SD::JD::linalg::dot(out, J, v);
    }

    // dJ/dq*v, by a central difference of the user's Jacobian along v, or of the Rhs where it is null
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const noexcept(!detail::rhs_may_throw) {
        if constexpr (hasNullableJac){
            if (this->jac_ == nullptr){
                return Base::gradJdotV(out, t, q, v);
            }
        }
        decltype(auto) y = this->state_buffer_[0].get();
        decltype(auto) J = jm_scratch_.get();
        ::ode::grad_jvp_approx_by_jac<T, SD>([this, &t](JacMat& J_, const State& q_){
            this->jac_(J_, t, q_);
        }, out, y, J, q, v, this->scale_);
    }
    // ===========================================

    // Whether jac() is the user's Jacobian, and not finite differences
    bool    has_jac() const noexcept {
        if constexpr (hasNullableJac){
            return this->jac_ != nullptr;
        } else {
            return true;
        }
    }

    const JacobianCaller& jac_func() const noexcept {
        return jac_;
    }

private:

    JacobianCaller      jac_;
    worker_t<JacMat>    jm_scratch_; // J, for JdotV and gradJdotV
};

namespace traits{

template<typename F, typename T, typename SD>
concept isOdeSystem = requires {typename F::odesys_t;}
    && std::is_base_of_v<BaseOdeSystem<typename F::odesys_t, T, SD>, F>;

} // namespace ode::traits


// An OdeSystem: its derivatives by finite differences, with steps that follow the scale
template<typename T, typename SD, typename RhsCaller>
auto define_ode_system(RhsCaller rhs, real_state_t<T, SD> scale){
    return OdeSystem<T, SD, RhsCaller>{std::move(rhs), std::move(scale)};
}

// A GenericOdeSystem: its derivatives by automatic differentiation, the Rhs called on duals
template<typename T, typename SD, typename RhsCaller>
auto define_generic_ode_system(RhsCaller rhs, real_state_t<T, SD> scale){
    return GenericOdeSystem<T, SD, RhsCaller>{std::move(rhs), std::move(scale)};
}

// A StiffOdeSystem: its Jacobian given by jac, or by finite differences where jac is nullable and null
template<typename T, typename SD, typename RhsCaller, typename JacobianCaller>
auto define_stiff_ode_system(RhsCaller rhs, JacobianCaller jac, real_state_t<T, SD> scale){
    return StiffOdeSystem<T, SD, RhsCaller, JacobianCaller>{std::move(rhs), std::move(jac), std::move(scale)};
}

} // namespace ode
