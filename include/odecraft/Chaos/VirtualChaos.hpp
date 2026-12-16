#pragma once

/**
 * @file VirtualChaos.hpp
 * @brief The abstract interfaces of a variational solver, and the classes implementing them.
 *
 * Built on those of Core/VirtualBase.hpp: ChaoticSolver extends OdeSolver, and ChaoticEventSolver
 * extends OdeEventSolver. DerivedChaoticSolver and DerivedChaoticEventSolver implement them.
 */

#include <memory>

#include <odecraft/Core/VirtualBase.hpp>

#include "VariationalContract.hpp"


namespace ode::chaos {

using contracts::VarSD;


/**
 * @brief The interface of a variational solver: a solver that also reports Lyapunov data. See
 * VariationalSolver for what each method does.
 *
 * The solver integrates states of VarSD<SD>, the main state and its variation. MainState,
 * MainRhsState and MainJacMat are those of the main system alone.
 *
 * @tparam Interface The interface it extends: see ChaoticEventSolver for the one with events.
 */
template<typename T, typename SD, typename Interface = OdeSolver<T, VarSD<SD>>>
class ChaoticSolver : public Interface{

public:

    using MainState = state_t<T, SD>;
    using MainRhsState = rhs_t<T, SD>;
    using MainJacMat = jacmat_t<T, SD>;

    // ACCESSORS
    virtual void    get_rhs_main(MainRhsState& out, const T& t, const MainState& q) const = 0;

    virtual void    get_jac_main(MainJacMat& out, const T& t, const MainState& q) const = 0;

    virtual T       get_elapsed_time() const = 0;

    virtual T       get_kick() const = 0;

    virtual T       get_period() const = 0;

    virtual T       get_log_ksi() const = 0;

    virtual T       get_lyapunov_exponent() const = 0;

    virtual T       get_stretching_number() const = 0;

protected:

    ChaoticSolver() = default;
    ChaoticSolver(const ChaoticSolver&) = default;
    ChaoticSolver(ChaoticSolver&&) noexcept = default;
    ChaoticSolver& operator=(const ChaoticSolver&) = default;
    ChaoticSolver& operator=(ChaoticSolver&&) noexcept = default;
};

/// @brief The interface of a variational solver with events.
template<typename T, typename SD>
using ChaoticEventSolver = ChaoticSolver<T, SD, OdeEventSolver<T, VarSD<SD>>>;


/// @brief Owning handle to a variational solver, through the ChaoticSolver interface.
template<typename T, typename SD>
using BoxedChaoticSolver = pbox::Box<ChaoticSolver<T, SD>>;

/// @brief Owning handle to a variational solver with events, through the ChaoticEventSolver interface.
template<typename T, typename SD>
using BoxedChaoticEventSolver = pbox::Box<ChaoticEventSolver<T, SD>>;


namespace detail{

/**
 * @brief Implements the methods that ChaoticSolver adds to the interface it extends, whose own are
 * implemented by Base: an OdeSolverImpl or an EventSolverImpl, which holds the solver.
 */
template<typename T, typename SD, typename Base>
class ChaoticSolverImpl : public Base{

public:

    using MainState = state_t<T, SD>;
    using MainRhsState = rhs_t<T, SD>;
    using MainJacMat = jacmat_t<T, SD>;

    using Base::Base;

    // ACCESSORS
    void    get_rhs_main(MainRhsState& out, const T& t, const MainState& q) const override { stepper_.RhsMain(out, t, q); }
    void    get_jac_main(MainJacMat& out, const T& t, const MainState& q) const override { stepper_.JacMain(out, t, q); }
    T       get_elapsed_time() const override { return stepper_.elapsed_time(); }
    T       get_kick() const override { return stepper_.kick(); }
    T       get_period() const override { return stepper_.period(); }
    T       get_log_ksi() const override { return stepper_.log_ksi(); }
    T       get_lyapunov_exponent() const override { return stepper_.lyapunov_exponent(); }
    T       get_stretching_number() const override { return stepper_.stretching_number(); }

protected:

    using Base::stepper_;
};

// The bases of DerivedChaoticSolver and DerivedChaoticEventSolver, which have every method but clone()
template<typename Solver, typename T, typename SD>
using ChaoticBase = ChaoticSolverImpl<T, SD, ::ode::detail::OdeSolverImpl<Solver, T, VarSD<SD>, ChaoticSolver<T, SD>>>;

template<typename Solver, typename T, typename SD>
using ChaoticEventBase = ChaoticSolverImpl<T, SD, ::ode::detail::EventSolverImpl<Solver, T, VarSD<SD>, ChaoticEventSolver<T, SD>>>;

} // namespace ode::chaos::detail


/// @brief Implements the ChaoticSolver interface with a solver that it holds: any class built on VariationalSolver.
template<typename Solver, typename T, typename SD>
class DerivedChaoticSolver : public detail::ChaoticBase<Solver, T, SD>{

    using Base = detail::ChaoticBase<Solver, T, SD>;

public:

    using Base::Base;

    std::unique_ptr<OdeSolver<T, VarSD<SD>>> clone() const override { return std::make_unique<DerivedChaoticSolver>(*this); }
};


/// @brief Implements the ChaoticEventSolver interface with a solver that it holds: any class built on VariationalSolver, with events.
template<typename Solver, typename T, typename SD>
class DerivedChaoticEventSolver : public detail::ChaoticEventBase<Solver, T, SD>{

    using Base = detail::ChaoticEventBase<Solver, T, SD>;

public:

    using Base::Base;

    std::unique_ptr<OdeSolver<T, VarSD<SD>>> clone() const override { return std::make_unique<DerivedChaoticEventSolver>(*this); }
};

} // namespace ode::chaos
