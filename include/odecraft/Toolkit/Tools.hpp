#pragma once


#include <chrono>
#include <functional>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <utility>
#include <xdiff/xdiff.hpp>
#include <polybox/polybox.hpp>
#include <ndspan/ndspan.hpp>
#include <lazex/lazex.hpp>


#define ODECRAFT_LAMBDA(out, t, q) [=](auto& out, const auto& t, const auto& q) -> void 

#define ODECRAFT_USING_MATH \
XDIFF_USING_MATH; \
using std::isfinite;

namespace ode {

// Standard math overloads, so that an unqualified abs()/sin()/pow()/... on a bare scalar
// resolves to std's while ADL still carries xdiff Duals and lazex expressions to their own.
// Without it, a scalar call reaches whatever <cstdlib> left in the global namespace, where
// ::abs(int) silently truncates. Callers need the same line in their own namespace -
// see odecraft/math.hpp.
ODECRAFT_USING_MATH;

template<typename cls, typename derived>
using GetDerived = std::conditional_t<(std::is_same_v<derived, void>), cls, derived>;

// USEFUL ALIASES


template<typename F>
using cache_t = std::conditional_t<
    std::is_trivially_copyable_v<F>,
    const F,
    const F&>;

// SD is a System Descriptor throughout, ST and RD the State Descriptors of its states and its rhs.

template<typename T, typename SD>
using value_t = typename SD::template value_type<T>;

// A Dual differentiates with respect to the elements of the state, so its gradient is a state
template<typename T, typename SD, int Order>
using dual_t = xdiff::Dual<value_t<T, SD>, typename SD::state_dtor, Order>;

// A state of duals, what the Rhs is called on for autodiff: the duals of the variables of the
// state, which xdiff::set_variables makes once, and set_variable_values moves to each point
template<typename T, typename SD, int Order>
using dual_state_t = typename SD::state_dtor::template state_type<dual_t<T, SD, Order>>;

// What the Rhs writes, called on duals
template<typename T, typename SD, int Order>
using dual_rhs_t = typename SD::rhs_dtor::template state_type<dual_t<T, SD, Order>>;

// The shape of a state, with real elements: that of the relative tolerance, which weighs the
// size of each coordinate
template<typename T, typename SD>
using real_state_t = SD::state_dtor::template state_type<T>;

template<typename T, typename SD>
using state_t = typename SD::state_dtor::template state_type<value_t<T, SD>>;

template<typename T, typename SD>
using rhs_t = typename SD::rhs_dtor::template state_type<value_t<T, SD>>;

// The shape of an rhs-state, with real elements: that of the absolute tolerance, which bounds the
// errors of a step, displacements, and of the scales and scaled errors made from it
template<typename T, typename SD>
using real_rhs_t = SD::rhs_dtor::template state_type<T>;

template<typename T, typename SD>
using jacmat_t = typename SD::JD::template jacobian_matrix<value_t<T, SD>>;

template<typename T, typename SD, int Order>
using dual_jacmat_t = typename SD::JD::template jacobian_matrix<dual_t<T, SD, Order>>;


namespace detail{

// Whether user callbacks (Rhs, Jac, event functions, masks) may throw: define ODECRAFT_RHS_THROWS
// to allow it. Otherwise the solvers' Rhs wrappers and their steps are noexcept, so a callback
// that throws terminates the program, and the compiler can drop the unwinding paths around every
// call into it.
#ifdef ODECRAFT_RHS_THROWS
inline constexpr bool rhs_may_throw = true;
#else
inline constexpr bool rhs_may_throw = false;
#endif


template<typename F, typename T, typename State, typename RhsState>
concept supportsRhs =
    requires(F f, RhsState& out, T t, const State& q) {
        { f.Rhs(out, t, q) } -> std::same_as<void>;
    };

template<typename F, int Order, typename T, typename SD>
concept supportsDualRhsAt =
    requires(F f, dual_rhs_t<T, SD, Order>& out, T t, const dual_state_t<T, SD, Order>& q) {
        { f.Rhs(out, t, q) } -> std::same_as<void>;
    };

template<typename F, int Order, typename T, typename SD>
concept supportsDualJacAt =
    requires(F f, dual_jacmat_t<T, SD, Order>& out, T t, const dual_state_t<T, SD, Order>& q) {
        { f.Jac(out, t, q) } -> std::same_as<void>;
    };

template<typename F, typename T, typename SD, typename Seq>
inline constexpr bool supportsDualRhsAll = false;

template<typename F, typename T, typename SD, typename Seq>
inline constexpr bool supportsDualJacAll = false;

template<typename F, typename T, typename SD, int... Is>
inline constexpr bool supportsDualRhsAll<F, T, SD, std::integer_sequence<int, Is...>> =
    (supportsDualRhsAt<F, Is+1, T, SD> && ...);

template<typename F, typename T, typename SD, int... Is>
inline constexpr bool supportsDualJacAll<F, T, SD, std::integer_sequence<int, Is...>> =
    (supportsDualJacAt<F, Is+1, T, SD> && ...);
} // namespace ode::detail


// f(out, t, q): the rhs `out` at the state q
template<typename F, typename T, typename State, typename RhsState>
concept isRhsFunc = 
requires(F f, RhsState& out, T t, const State& q){
    { f(out, t, q) } -> std::same_as<void>;
};

// f(out, t, q): the state `out` that an event's mask turns the state q into
template<typename F, typename T, typename State>
concept isMaskFunc =
requires(F f, State& out, T t, const State& q){
    { f(out, t, q) } -> std::same_as<void>;
};

// Check if F has a callable Rhs (static or non-static, non-template)
template<typename F, typename T, typename State, typename RhsState>
concept hasRhsFunc =
    requires(F f, RhsState& out, T t, const State& q) {
        { f.Rhs(out, t, q) } -> std::same_as<void>;
    };

// Check if F has a callable Jac (static or non-static, non-template)
template<typename F, typename T, typename State, typename JM>
concept hasJacFunc =
    requires(F f, JM& out , T t, const State& q) {
        { f.Jac(out, t, q) } -> std::same_as<void>;
    };

template<typename F>
concept isNullable = 
    requires(F f) {
        f = nullptr;
        { f == nullptr } -> std::convertible_to<bool>;
    };

template<typename F>
concept hasNullableJac =
    requires(F f) {
        f.Jac = nullptr;
        { f.Jac == nullptr } -> std::convertible_to<bool>;
    };

template<typename F, typename T, typename State>
concept isObjFun =
requires(F f, T t, const State& q){
    { f(t, q) } -> std::convertible_to<T>;
};

template<typename F, typename T, typename State>
concept isObserver =
requires(F f, T t, const State& q, const T* t_ptr){
    { f(t, q, t_ptr) } -> std::convertible_to<bool>;
};

template<typename F, typename T>
concept isArray =
requires(const F& f, size_t i){
    { f.size() } -> std::same_as<size_t>;
    { f[i] } -> std::same_as<const T&>;
};

// Satisfied when f.Rhs(out, t, q) allows for `out` and `q`
// to be Duals of order 1 <= order <= MaxOrder
template<typename F, int MaxOrder, typename T, typename SD>
concept supportsDualRhs =
    MaxOrder > 0 &&
    detail::supportsDualRhsAll<F, T, SD, std::make_integer_sequence<int, MaxOrder>>;

// Satisfied when f.Jac(out, t, q) allows for `out` and `q`
// to be Duals of order 1 <= order <= MaxOrder
template<typename F, int MaxOrder, typename T, typename SD>
concept supportsDualJac =
    MaxOrder > 0 &&
    detail::supportsDualJacAll<F, T, SD, std::make_integer_sequence<int, MaxOrder>>;


template<typename F, typename T, typename State>
concept isStateInterp = requires(F f, State& out, T t){
    { f(out, t) } -> std::same_as<void>;
};

// f(time, State) -> T
template<typename T, typename State>
using objfun_t = std::function<T(const T&, const State&)>;

// f(RhsState& out, const T& t, const State& q) -> void
template<typename T, typename State, typename RhsState>
using rhsfunc_t = std::function<void(RhsState& out, T t, const State& q)>;

// f(State& out, const T& t, const State& q) -> void: an event's mask, from a state to a state
template<typename T, typename State>
using maskfunc_t = std::function<void(State& out, T t, const State& q)>;

// f(State& out, const T& t)
template<typename T, typename State>
using interp_t = std::function<void(State&, const T&)>;

// f(time, state, optional_address)
template<typename T, typename State>
using observer_t = std::function<bool(const T&, const State&, const T*)>;


template<typename RHS, typename JAC = std::nullptr_t>
struct OdeData {

    using RhsType = RHS;
    using JacType = JAC;

    RHS Rhs;
    JAC Jac = nullptr;

    /*
    IMPORTANT
    ================

    The jacobian function takes as first input the output matrix (just like the rhs function takes as input the output array).
    However, the output matrix stores its data in a column-major order, but is passed as the flattened array.
    Since the output matrix must behave as J(i, j) = df_i / dx_j, the output array must be accessed
    as m[j + i*n] = df_i/dx_j, and not m[i + j*n].

    In other words, if the jacobian matrix is

    J_ij = [[a  b],
            [c  d]]
    
    Then the output array must be set as

    m[0] = a, m[1] = c, m[2] = b, m[3] = d
    and NOT
    m[0] = a, m[1] = b, m[2] = c, m[3] = d;
    */
};

// Clang fails to synthesize the implicit aggregate deduction guide for
// OdeData{.Rhs=...} when the initialization occurs inside a template (even if
// unrelated to the enclosing template parameters); GCC handles it fine. These
// explicit guides make designated-initializer CTAD work there on Clang 17+,
// for both the Rhs-only and the Rhs+Jac aggregate-init forms. Clang 16 and
// older have no CTAD for aggregates, so OdeData{.Rhs=...} can't deduce there
// at all; the positional OdeData{rhs} and OdeData{rhs, jac} go through these
// guides on every compiler, which is why the library itself uses them.
template<typename RHS>
OdeData(RHS) -> OdeData<RHS>;

template<typename RHS, typename JAC>
OdeData(RHS, JAC) -> OdeData<RHS, JAC>;


enum class JacPolicy : std::uint8_t{
    Autodiff,
    Exact,
    Nullable,
    Approx,
};


template<typename T, typename SD, typename F>
constexpr JacPolicy getJacPolicy(){
    static_assert(hasRhsFunc<F, T, state_t<T, SD>, rhs_t<T, SD>>, "F::Rhs has invalid signature");
    using JM = jacmat_t<T, SD>;
    if constexpr (hasJacFunc<F, T, state_t<T, SD>, JM>){
        // An explicitly provided Jacobian should
        // always be utilized, even when the Rhs supports Duals
        // If the explicitly provided Jacobian is nullable,
        // and at runtime it is indeed null, then Jac computation
        // falls backs to numerical approximation for now.
        // So, either provide a non-Nullable Jac, otherwise
        // an Rhs that supports Duals (or both)
        // But it's better *NOT* to provide a nullable Jac
        // that is indeed null alongside an Rhs that supports Duals,
        // because the autodiff capability will not be utilized
        // and that might raise confusion as to the loss of accuracy
        if constexpr (hasNullableJac<F>){
            return JacPolicy::Nullable;
        } else {
            return JacPolicy::Exact;
        }
    } else if (supportsDualRhs<F, 1, T, SD>) {
        return JacPolicy::Autodiff;
    } else {
        return JacPolicy::Approx;
    }
}


enum class StepResult : std::uint8_t {
    Success, // Successful step
    NonFiniteError, // Non-finite value encountered (NaN or Inf)
    TinyStepError, // Step size became too small (below machine epsilon)
    MinStepError, // Step size reached minimum set by user
    MaxStepError, // Step size reached maximum set by user
    SingularMatrixError, // The linear system of an implicit step is singular
};


template<typename Callable, typename... F>
class LightFunctor{

    // The data is referenced, so it must outlive the functor. A temporary cannot, so it is copied.
    template<typename U>
    using held_t = std::conditional_t<std::is_lvalue_reference_v<U>, const std::remove_reference_t<U>&, std::remove_cvref_t<U>>;

public:
    LightFunctor(Callable func, F&&... data) : f_(std::move(func)), data_{std::forward<F>(data)...} {}

    template<typename... Args>
    decltype(auto) operator()(Args&&... args) const {
        return this->apply_impl(std::make_index_sequence<sizeof...(F)>(), std::forward<Args>(args)...);
    }

    auto detach() const {
        return this->detach_impl(std::make_index_sequence<sizeof...(F)>());
    }

private:

    template<size_t... I, typename... Args>
    decltype(auto) apply_impl(std::index_sequence<I...> /**/, Args&&... args) const {
        return f_(std::forward<Args>(args)..., std::get<I>(data_)...);
    }

    template<size_t... I>
    auto detach_impl(std::index_sequence<I...> /**/) const {
        return [func=this->f_, ...data = std::remove_cvref_t<F>(std::get<I>(data_))]<typename... Args>(Args&&... args){
            return func(std::forward<Args>(args)..., data...);
        };
    }

    Callable f_;
    std::tuple<held_t<F>...> data_;
};

template<typename Callable, typename... F>
LightFunctor<Callable, F...> make_light_functor(Callable func, F&&... data){
    return LightFunctor<Callable, F...>(std::move(func), std::forward<F>(data)...);
}


template <typename T>
inline T inf() {
    // When using -ffast-math, infinity() may cause issues or segfaults
    // Use a very large finite number instead that's safe with -ffast-math
    #ifdef __FAST_MATH__
    return std::numeric_limits<T>::max();
    #else
    return std::numeric_limits<T>::infinity();
    #endif
}

template<typename T>
bool resize_step(T& factor, T& habs, const T& min_step, const T& max_step){
    bool res = false;
    if (habs*factor < min_step){
        factor = min_step/habs;
        habs = min_step;
    } else if (habs*factor > max_step){
        factor = max_step/habs;
        habs = max_step;
    } else{
        habs *= factor;
        res = true;
    }
    return res;
}

template<typename T>
inline bool isFastFinite(const T& value) {
#ifndef ODECRAFT_NO_NAN_CHECK
    if constexpr (!std::is_integral_v<T>) {
        #ifdef __FAST_MATH__
        // When -ffast-math is enabled, std::isfinite may not work correctly
        // Use range check instead: value is finite if it's within representable range
        return (value >= std::numeric_limits<T>::lowest() &&
                value <= std::numeric_limits<T>::max());
        #else
        return isfinite(value);
        #endif
    } else {
        return true; // Integral types are always finite
    }
#else
    return true; // If ODECRAFT_NO_NAN_CHECK is defined, assume all values are finite
#endif
}

template<typename T, typename SD>
bool all_are_finite(const state_t<T, SD>& state){
#ifndef ODECRAFT_NO_NAN_CHECK
    return SD::state_dtor::all_true([](const value_t<T, SD>& x){
        return isFastFinite(x);
    }, state);
#else
    return true;
#endif
}

template<typename T, typename SD>
bool rhs_all_are_finite(const rhs_t<T, SD>& rhs){
#ifndef ODECRAFT_NO_NAN_CHECK
    return SD::rhs_dtor::all_true([](const value_t<T, SD>& x){
        return isFastFinite(x);
    }, rhs);
#else
    return true;
#endif
}

template<typename T, typename SD>
bool jac_all_are_finite(const jacmat_t<T, SD>& J){
#ifndef ODECRAFT_NO_NAN_CHECK
    return SD::JD::all_true([](const value_t<T, SD>& x){
        return isFastFinite(x);
    }, J);
#else
    return true;
#endif
}

template<typename T, typename SD>
T max_elem(const real_rhs_t<T, SD>& err){
    T res{0};
    SD::rhs_dtor::for_each([&res](const T& xi){
        if (xi > res){
            res = xi;
        }
    }, err);
    return res;
}


template<typename... Args>
std::string GetStr(Args&&... args) {
    std::ostringstream out;
    (out << ... << std::forward<Args>(args));
    return out.str();
}


// dst = src, element by element, for two states of the State Descriptor ST of the same shape
template<typename ST, typename U>
void copy_state(typename ST::template state_type<U>& dst, const typename ST::template state_type<U>& src){
    ST::for_each([](U& xi, const U& si){
        xi = si;
    }, dst, src);
}

/**
 * @brief f(x_i..., z_i...) for each element i of the states x... and then the rhs-states z..., at
 *  least one of each, through SD::mixed_for_each with the first of each as its prototypes. E.g.
 *  y_new = y + h*k is mixed_for_each<SD>(g, std::forward_as_tuple(y_new, y), std::forward_as_tuple(k)).
 */
template<typename SD, typename F, typename... X, typename... Z>
void mixed_for_each(F&& f, std::tuple<X...> states, std::tuple<Z...> rhs_states){
    static_assert(sizeof...(X) > 0 && sizeof...(Z) > 0, "mixed_for_each takes at least one state and one rhs-state");
    std::apply([&f, &rhs_states](auto&& x0, auto&&... x){
        std::apply([&](auto&& z0, auto&&... z){
            SD::mixed_for_each(f, std::forward<decltype(x0)>(x0), std::forward<decltype(z0)>(z0),
                std::forward_as_tuple(std::forward<decltype(x)>(x)...), std::forward_as_tuple(std::forward<decltype(z)>(z)...));
        }, std::move(rhs_states));
    }, std::move(states));
}

/**
 * @brief Moves the duals of the variables of a state of SD, as xdiff::set_variables makes them, to
 *  the point q: writes their values alone, so that their derivatives stay.
 */
template<typename SD, typename Duals, typename U>
void set_variable_values(Duals& vars, const U& q){
    SD::state_dtor::for_each([](auto& var, const auto& x){
        var.value() = x;
    }, vars, q);
}

// An rhs-state of the system SD with the shape of the rhs at the state q, e.g. for the solvers'
// buffers of rhs-states. Only its shape is set: its elements are what SD::resize_like leaves.
template<typename SD, typename U>
typename SD::template rhs_type<U> rhs_like(const typename SD::template state_type<U>& q){
    typename SD::template rhs_type<U> out{};
    SD::resize_like(out, q);
    return out;
}

template<typename F>
double timeit_ms(F&& action) {
    const auto t_start = std::chrono::steady_clock::now();

    std::forward<F>(action)();

    const auto t_end = std::chrono::steady_clock::now();

    return std::chrono::duration<double, std::milli>(
        t_end - t_start
    ).count();
}

template<typename T>
inline int sgn(const T& x){
    return ( x > 0) ? 1 : ( (x < 0) ? -1 : 0);
}

template<typename T>
inline int sgn(const T& t1, const T& t2){
    //same as sgn(t2-t1), but avoids roundoff error
    return (t1 < t2 ? 1 : (t1 > t2 ? -1 : 0));
}

template<typename T, typename A, typename B>
NDSPAN_INLINE void set_min(T& out, const A& a, const B& b){
    (a < b) ? (out = a) : (out = b);
}

template<typename T, typename A, typename B>
NDSPAN_INLINE void set_max(T& out, const A& a, const B& b){
    (a > b) ? (out = a) : (out = b);
}

template<typename T>
NDSPAN_INLINE const T& max_ref(const T& a, const T& b){
    return (a > b) ? a : b;
}

template<typename T>
NDSPAN_INLINE const T& min_ref(const T& a, const T& b){
    return (a < b) ? a : b;
}

} // namespace ode
