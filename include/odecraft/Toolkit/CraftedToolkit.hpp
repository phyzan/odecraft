#pragma once

/**
 * @file Toolkit/CraftedToolkit.hpp
 * @brief Shared vocabulary of the pre-compiled `ode::crafted` interface.
 *
 * Everything in `ode::crafted` is the header-only `ode` interface with every template
 * parameter but the scalar type `T` pinned down: the state has a dynamic shape and dims
 * (contracts::TensorDescriptor<ndspan::Layout::C>) and every callable is type-erased into a std::function (rhsfunc_t,
 * maskfunc_t, objfun_t, observer_t, ...).
 * That leaves `T` as the only parameter left to instantiate, and the library ships those
 * instantiations for specific scalar types, so a translation unit that only uses
 * `ode::crafted` never has to compile a solver itself.
 *
 * The price is the usual one for type erasure: no compile-time state shape, no autodiff
 * Jacobians (a std::function cannot be called on dual numbers), and an indirect call per
 * Rhs evaluation. Code that wants any of those keeps using the header-only `ode`
 * interface via <odecraft/odecraft.hpp>, which is unaffected by this header.
 */

#include <functional>
#include <utility>

// Without mpreal.h, a plain #error rather than the failing #include: a missing include is a fatal
// error, after which every later #include is skipped, and tools like clangd then parse the rest of
// the translation unit half-empty (clangd crashed on it).
#if __has_include(<mpreal.h>)
#include <lazex/apps/lazex_mpreal.hpp>
#else
#error "ode::crafted needs mpreal.h, the C++ wrapper of MPFR, on the include path: see the README"
#endif
#include <odecraft/Contracts/DenseDescriptor.hpp>
#include <odecraft/Chaos/VariationalContract.hpp>
#include <odecraft/OdeSystem/OdeSystem.hpp>

#include "Roots.hpp"
#include "Vector.hpp"


#define ODECRAFT_FOR_EACH_SCALAR(MACRO, ...)                    \
    MACRO(float __VA_OPT__(,) __VA_ARGS__)                      \
    MACRO(double __VA_OPT__(,) __VA_ARGS__)                     \
    MACRO(long double __VA_OPT__(,) __VA_ARGS__)                \
    MACRO(::ode::crafted::mpreal_t __VA_OPT__(,) __VA_ARGS__)


namespace ode::crafted{

#ifdef ODECRAFT_USE_LAZY_MPREAL
using mpreal_t = lazex::LazyType<mpfr::mpreal>;
#else
using mpreal_t = mpfr::mpreal;
#endif


/**
 * @brief Set the working precision, in bits, for every subsequent mpreal_t computation.
 * @param prec Precision in bits (e.g. 256 for roughly quad-and-a-half precision)
 */
void set_mpreal_prec(mpfr_prec_t prec);


/**
 * @brief The precision, in bits, that new mpreal_t values are created with.
 */
mpfr_prec_t get_default_prec();

// ---------------------------------------------------------------------------
// The states every compiled template is fixed to.
// ---------------------------------------------------------------------------

/// @brief The System Descriptor of the compiled interface: dynamic shape and dims. Its states are
/// their own rhs-states, so the rhs of a State<T> is a State<T> too.
using SD = ::ode::contracts::TensorDescriptor<ndspan::Layout::C>;

/// @brief The System Descriptor of the variational solvers built on SD.
using VarSD = ::ode::contracts::VarSD<SD>;

/// @brief A state: contiguous, and both its shape and its number of dims are runtime values.
template<typename T>
using State = ::ode::state_t<T, SD>;

/// @brief The state of a variational solver: `.main` and `.variation`, both a State<T>. It is its
/// own rhs-state too.
template<typename T>
using VarState = ::ode::state_t<T, VarSD>;

/// @brief The Jacobian: J(i, j) = df_i/dq_j, with i and j running over the flattened state.
template<typename T>
using JacMat = ::ode::jacmat_t<T, SD>;


// ---------------------------------------------------------------------------
// Type-erased callables. These are the signatures every compiled template is fixed to.
// S is the state they act on: State<T>, or VarState<T> around a variational solver. Either is its
// own rhs-state.
// ---------------------------------------------------------------------------

template<typename T, typename S = State<T>>
using rhsfunc_t = ::ode::rhsfunc_t<T, S, S>;        // void(S& out, T t, const S& q)

template<typename T, typename S = State<T>>
using maskfunc_t = ::ode::maskfunc_t<T, S>;         // void(S& out, T t, const S& q), an event's mask

template<typename T>
using jac_t = std::function<void(JacMat<T>& out, T t, const State<T>& q)>;

template<typename T, typename S = State<T>>
using objfun_t = ::ode::objfun_t<T, S>;     // T   (const T& t, const S& q)

template<typename T, typename S = State<T>>
using interp_t = ::ode::interp_t<T, S>;     // void(S& out, const T& t)

template<typename T, typename S = State<T>>
using observer_t = ::ode::observer_t<T, S>; // bool(const T& t, const S& q, const T* t_ptr)


/**
 * @brief The one ODE system type the compiled interface is built around: an ode::StiffOdeSystem
 * with a type-erased Rhs and a nullable, type-erased Jacobian.
 *
 * A null Jacobian is fine: the Jacobian is nullable, so the implicit steppers fall back to a
 * finite-difference Jacobian at runtime, with steps that follow the scale. Provide one when you have
 * it: BDF in particular is considerably happier with an exact Jacobian.
 *
 * @note The Jacobian is written as `out(i, j) = df_i/dq_j`.
 */
template<typename T>
using ode_t = ::ode::StiffOdeSystem<T, SD, rhsfunc_t<T>, jac_t<T>>;

/**
 * @brief An ode_t<T> with no Jacobian: the implicit steppers approximate it by finite differences.
 * @param rhs   The Rhs, rhs(out, t, q).
 * @param scale The typical size of each coordinate, in the units of the coordinates: with the
 *              coordinates themselves it sets the steps of the finite differences. Positive.
 */
template<typename T>
ode_t<T> define_ode(rhsfunc_t<T> rhs, State<T> scale){
    return ode_t<T>{std::move(rhs), nullptr, std::move(scale)};
}

/**
 * @brief An ode_t<T> with a Jacobian, jac(out, t, q). A null jac is the same as none.
 * @param scale As in define_ode(rhs, scale).
 */
template<typename T>
ode_t<T> define_ode(rhsfunc_t<T> rhs, jac_t<T> jac, State<T> scale){
    return ode_t<T>{std::move(rhs), std::move(jac), std::move(scale)};
}


// ---------------------------------------------------------------------------
// Plain vocabulary types, re-exported unchanged.
// ---------------------------------------------------------------------------

using ::ode::StepResult,
      ::ode::RootPolicy;

using ::ndspan::Array,
      ::ndspan::Array1D,
      ::ndspan::Array2D,
      ::ndspan::View,
      ::ndspan::View1D,
      ::ndspan::View2D,
      ::ndspan::Allocation,
      ::ndspan::Layout;

using ::ode::Vector,
      ::ode::make_vector;

} // namespace ode::crafted
