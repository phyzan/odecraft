#pragma once

#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <array>

#include <odecraft/Toolkit/FinDiff.hpp>
#include <odecraft/Toolkit/Scratch.hpp>
#include <odecraft/Toolkit/Tools.hpp>

namespace ode::sys{

/*
The ways an ode system computes its derivatives, each a class to derive from next to
OdeSystem<Derived, T, SD>. Both bases then have a jac, a JdotV etc., so Derived says which one it means
with a using-declaration, e.g. `using sys::FinDiffTrait<Derived, T, SD>::jac;`. The systems of
Factory.hpp are built this way.
*/


/*
Every derivative by finite differences.
Assumes: rhs(out, t, q)
Requires scale (constructor), the typical size of each coordinate, in its units: with the coordinates
themselves, it sets the steps
*/
template<typename Derived, typename T, typename SD>
class FinDiffTrait{
public:
    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;
    using odesys_t = Derived;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;

    explicit FinDiffTrait(RealState scale) : scale_(std::move(scale)),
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

    const RealState& scale() const noexcept {
        return scale_;
    }

    // -------------- Additional jac_approx overloads ----------------
    // With the steps dq, a state in the units of q
    void jac_approx(JacMat& out, const T& t, const State& q, const State& dq) const {
        decltype(auto) y = state_buffer_[1].get();
        decltype(auto) ydot1 = rhs_buffer_[0].get();
        decltype(auto) ydot2 = rhs_buffer_[1].get();
        ::ode::jac_approx<T, SD>([this, &t](RhsState& out_, const State& q_){
            THIS->rhs(out_, t, q_);
        }, out, y, ydot1, ydot2, q, dq);
    }

    // With the steps that the scale sets
    void jac_approx(JacMat& out, const T& t, const State& q) const {
        decltype(auto) dq = state_buffer_[0].get();
        fill_findiff_steps<T, SD>(dq, q, scale_);
        this->jac_approx(out, t, q, dq);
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
        decltype(auto) y = state_buffer_[0].get();
        decltype(auto) ydot = rhs_buffer_[0].get();
        ::ode::jvp_approx<T, SD>([this, &t](RhsState& out_, const State& q_){
            THIS->rhs(out_, t, q_);
        }, out, y, ydot, q, v, scale_);
    }

    // dJ/dq * v, the Jacobian of J*v, for a fixed v: by mixed central differences along each axis
    // and along v by default (see grad_jvp_approx)
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const {
        decltype(auto) y = state_buffer_[0].get();
        decltype(auto) ydot1 = rhs_buffer_[0].get();
        decltype(auto) ydot2 = rhs_buffer_[1].get();
        ::ode::grad_jvp_approx<T, SD>([this, &t](RhsState& out_, const State& q_){
            THIS->rhs(out_, t, q_);
        }, out, y, ydot1, ydot2, q, v, scale_);
    }
    // ----------------------------------------------

protected:
    RealState               scale_;
    std::array<worker_t<State>, 2> state_buffer_;
    std::array<worker_t<RhsState>, 2> rhs_buffer_;
};


/*
Every derivative by automatic differentiation, exact up to rounding.
Assumes: generic rhs(out, t, q), which takes duals, directional duals, and duals of directional duals
Requires: state prototype to resize private buffers
*/
template<typename Derived, typename T, typename SD>
class AutoDiffTrait {
    using JacDual = dual_type<dir_dual_t<T, SD>, SD, 1>;
    using JacDualState = state_type<JacDual, SD>;
    using JacDualRhs = rhs_type<JacDual, SD>;
public:
    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;
    using odesys_t = Derived;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;
    
    template<int Order>
    using DualRhs = dual_rhs_t<T, SD, Order>;
    template<int Order>
    using DualState = dual_state_t<T, SD, Order>;

    explicit AutoDiffTrait(const State& proto) {
        decltype(auto) ydot_duals = ydot_dual_scratch.get();
        SD::resize_like(ydot_duals, proto);

        // The duals of the variables are made once, of the shape of proto. Only their values change,
        // and every call sets them first
        xdiff::set_variables<value_type, typename SD::state_dtor, 1>(y_duals, state_like<T, SD>(proto));

        decltype(auto) y_dir = y_dir_scratch.get();
        decltype(auto) ydot_dir = ydot_dir_scratch.get();
        SD::state_dtor::resize_like(y_dir, proto);
        SD::resize_like(ydot_dir, proto);

        // Likewise, with their direction too in the values that each call sets
        decltype(auto) ydot_jac = ydot_jac_scratch.get();
        SD::resize_like(ydot_jac, proto);
        dir_state_t<T, SD> dir_proto{};
        SD::state_dtor::resize_like(dir_proto, proto);
        xdiff::set_variables<dir_dual_t<T, SD>, typename SD::state_dtor, 1>(y_jac_duals, dir_proto);
    }

    template<typename U>
    void rhs(rhs_type<U, SD>& out, const T& t, const state_type<U, SD>& q) const {
        THIS->rhs(out, t, q);
    }

    // The Jacobian, by one Rhs call on duals over the state
    void jac(JacMat& out, const T& t, const State& q) const {
        decltype(auto) out_duals = ydot_dual_scratch.get();
        set_variable_values<SD>(y_duals, q);
        this->rhs(out_duals, t, std::as_const(y_duals));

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

    // ------------ OdeSystem overrides ------------

    // J*v, by one Rhs call on directional duals along v
    void    JdotV(RhsState& out, const T& t, const State& q, const State& v) const {
        using D = dir_dual_t<T, SD>;
        decltype(auto) ydot_dir = ydot_dir_scratch.get();
        rhs_dir(ydot_dir, t, q, v);
        for_each<typename SD::rhs_dtor>([](value_type& out_i, const D& ydot_i){
            out_i = ydot_i.grad()[0];
        }, out, ydot_dir);
    }

    // dJ/dq*v, by one Rhs call on duals over the state of directional duals along v
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const {
        using D = dir_dual_t<T, SD>;
        decltype(auto) ydot_jac = ydot_jac_scratch.get();
        rhs_jac_duals(ydot_jac, t, q, v);
        SD::JD::for_each_row([](value_type& B_ij, const D& dfi_dqj){
            B_ij = dfi_dqj.grad()[0];
        }, [](const JacDual& f_i){
            return std::tie(f_i.grad());
        }, std::tie(out), ydot_jac);
    }

    // f and J*v from the same Rhs call
    void    rhs_and_JdotV(RhsState& f, RhsState& Jv, const T& t, const State& q, const State& v) const {
        using D = dir_dual_t<T, SD>;
        decltype(auto) ydot_dir = ydot_dir_scratch.get();
        rhs_dir(ydot_dir, t, q, v);
        for_each<typename SD::rhs_dtor>([](value_type& f_i, value_type& Jv_i, const D& ydot_i){
            f_i = ydot_i.value();
            Jv_i = ydot_i.grad()[0];
        }, f, Jv, ydot_dir);
    }

    // J and dJ/dq*v from the same Rhs call
    void    jac_and_gradJdotV(JacMat& J, JacMat& B, const T& t, const State& q, const State& v) const {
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
    }
    // ----------------------------------------------

private:
    // The Rhs at q + eps*v, on directional duals, into out: f in the values, J*v in the derivatives
    void    rhs_dir(dir_rhs_t<T, SD>& out, const T& t, const State& q, const State& v) const {
        using D = dir_dual_t<T, SD>;
        decltype(auto) y_dir = y_dir_scratch.get();
        for_each<typename SD::state_dtor>([](D& y_i, const value_type& q_i, const value_type& v_i){
            y_i = D(q_i, typename D::state_type{v_i});
        }, y_dir, q, v);
        this->rhs(out, t, std::as_const(y_dir));
    }

    // The Rhs at q + eps*v, on duals over the state of directional duals, into out: the gradient
    // of f_i holds row i of J in its values, and row i of dJ/dq*v in their derivatives
    void    rhs_jac_duals(JacDualRhs& out, const T& t, const State& q, const State& v) const{
        // Only the values of the variables change: their derivatives along the state were set once
        using D = dir_dual_t<T, SD>;
        for_each<typename SD::state_dtor>([](JacDual& var_i, const value_type& q_i, const value_type& v_i){
            var_i.value() = D(q_i, typename D::state_type{v_i});
        }, y_jac_duals, q, v);
        this->rhs(out, t, std::as_const(y_jac_duals));
    }

    // The duals of the variables, for jac and for gradJdotV, moved to each point: not workers, which
    // may hand out blank ones
    mutable DualState<1>            y_duals;
    mutable JacDualState            y_jac_duals;
    worker_t<DualRhs<1>>            ydot_dual_scratch;
    worker_t<dir_state_t<T, SD>>    y_dir_scratch; // For JdotV
    worker_t<dir_rhs_t<T, SD>>      ydot_dir_scratch;
    worker_t<JacDualRhs>            ydot_jac_scratch; // For gradJdotV
};

/*
J*v and dJ/dq*v from a Jacobian that Derived has.
Assumes: rhs(out, t, q) and jac(out, t, q)
Requires scale (constructor), for the steps along v

Where Derived's Jacobian is nullable and null, its jac is the one by finite differences of
FinDiffTrait, which this class derives from, and its JdotV and gradJdotV must be those of FinDiffTrait
too: gradJdotV here would difference the differences, in the same buffers.
*/
template<typename Derived, typename T, typename SD>
class StiffTrait : public FinDiffTrait<Derived, T, SD> {
    using Base = FinDiffTrait<Derived, T, SD>;
public:
    using real_type = T;
    using value_type = value_t<T, SD>;
    using system_descriptor = SD;
    using odesys_t = Derived;

    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;
    using JacMat = jacmat_t<T, SD>;


    explicit StiffTrait(RealState scale) : Base(std::move(scale)),
        jm_scratch_(jacmat_like<T, SD>(this->scale_)){}

    // ================ OVERRIDDEN ===============

    // J*v, the product with Derived's Jacobian
    void    JdotV(RhsState& out, const T& t, const State& q, const State& v) const {
        decltype(auto) J = jm_scratch_.get();
        THIS->jac(J, t, q);
        SD::JD::linalg::dot(out, J, v);
    }

    // dJ/dq*v, by a central difference of Derived's Jacobian along v
    void    gradJdotV(JacMat& out, const T& t, const State& q, const State& v) const {
        decltype(auto) y = this->state_buffer_[0].get();
        decltype(auto) J = jm_scratch_.get();
        ::ode::grad_jvp_approx_by_jac<T, SD>([this, &t](JacMat& J_, const State& q_){
            THIS->jac(J_, t, q_);
        }, out, y, J, q, v, this->scale_);
    }
    // ===========================================

protected:
    worker_t<JacMat>    jm_scratch_; // J, for JdotV and gradJdotV
};


} // namespace ode::sys
