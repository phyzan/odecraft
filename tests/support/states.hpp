#pragma once

/**
 * @file states.hpp
 * @brief The system descriptors the tests run on, and a few ways to build their states and rhs-states.
 */

#include <algorithm>
#include <array>
#include <initializer_list>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

#include <odecraft/odecraft.hpp>
#include <odecraft/Contracts/ContractTemplate.hpp>
#include <odecraft/Chaos/VariationalContract.hpp> // the states of the variational solvers
#include "scalars.hpp" // IWYU pragma: keep

namespace odetest {

using ode::state_t, ode::rhs_t, ode::real_state_t, ode::jacmat_t, ode::value_t;

/// @brief States of N components, held in a std::array.
template<size_t N>
using StaticSize = ode::contracts::VectorDescriptor<N>;

/// @brief States whose size is a runtime value, held in a std::vector.
using RuntimeSize = ode::contracts::VectorDescriptor<0>;

/// @brief Both kinds of state of N components, for the tests that run on each.
template<size_t N>
using StateKinds = std::tuple<StaticSize<N>, RuntimeSize>;


namespace detail{

struct PointTag{};
struct VelocityTag{};

// N components of S, in a std::array, or in a std::vector for N = 0. The Tag tells the states of
// a system from its rhs-states, so that the two are distinct types.
template<typename Tag, typename S, size_t N>
struct Tagged{

    using tag = Tag;

    std::conditional_t<(N > 0), std::array<S, N>, std::vector<S>> x{};

    Tagged() = default;

    Tagged(std::initializer_list<S> values){
        if constexpr (N == 0){
            x.assign(values);
        } else {
            std::copy(values.begin(), values.end(), x.begin());
        }
    }

    S& operator[](size_t i){ return x[i]; }
    const S& operator[](size_t i) const { return x[i]; }
    size_t size() const { return x.size(); }
    auto begin(){ return x.begin(); }
    auto end(){ return x.end(); }
    auto begin() const { return x.begin(); }
    auto end() const { return x.end(); }
};

template<typename X, typename Tag>
concept TaggedAs = std::is_same_v<typename std::remove_cvref_t<X>::tag, Tag>;

// f(x_i, y_i, ...) for each component i of the first
template<typename F, typename First, typename... Rest>
void for_each_component(F& f, First&& first, Rest&&... rest){
    for (size_t i = 0; i < first.size(); ++i){
        f(first[i], rest[i]...);
    }
}

// The State Descriptor of Tagged<Tag, ., N>: its loop takes nothing else
template<typename Tag, size_t N>
struct TaggedDescriptor{

    template<typename S>
    using state_type = Tagged<Tag, S, N>;

    template<typename To, typename From>
    static void resize_like(state_type<To>& dst, const state_type<From>& ref){
        if constexpr (N == 0){
            dst.x.resize(ref.size());
        }
    }

    template<typename F, typename... X> requires (sizeof...(X) > 0 && (TaggedAs<X, Tag> && ...))
    static void for_each(F&& f, X&&... x){
        for_each_component(f, std::forward<X>(x)...);
    }

    template<typename F, typename X0, typename... X>
    static bool all_true(F&& f, X0&& x0, X&&... x){
        for (size_t i = 0; i < x0.size(); ++i){
            if (!f(x0[i], x[i]...)){
                return false;
            }
        }
        return true;
    }

    template<typename S>
    static std::ostream& console(std::ostream& out, const state_type<S>& state){
        for (size_t i = 0; i < state.size(); ++i){
            out << (i > 0 ? " " : "") << state[i];
        }
        return out;
    }
};

} // namespace odetest::detail


/**
 * @brief A system of N components (a runtime number for N = 0) whose states and rhs-states are
 * distinct types, points and velocities, neither of which converts into the other.
 *
 * The loop of each of its State Descriptors takes only its own type, and the system's mixed loop
 * only points as states and velocities as rhs-states. A solver that takes one for the other
 * anywhere does not compile with it.
 */
template<size_t N>
struct SplitSystem{

    using state_dtor = detail::TaggedDescriptor<detail::PointTag, N>;
    using rhs_dtor = detail::TaggedDescriptor<detail::VelocityTag, N>;

    template<typename S>
    using state_type = typename state_dtor::template state_type<S>;

    template<typename S>
    using rhs_type = typename rhs_dtor::template state_type<S>;

    template<typename T>
    using value_type = T;

    template<typename T>
    static T norm_sqr(const T& s){
        return s*s;
    }

    template<typename F, typename SP, typename RP, typename... Q, typename... R>
        requires (detail::TaggedAs<SP, detail::PointTag> && (detail::TaggedAs<Q, detail::PointTag> && ...)
            && detail::TaggedAs<RP, detail::VelocityTag> && (detail::TaggedAs<R, detail::VelocityTag> && ...))
    static void mixed_for_each(F&& f, SP&& state_proto, RP&& rhs_proto, std::tuple<Q...> states, std::tuple<R...> rhs_states){
        std::apply([&](auto&... q){
            std::apply([&](auto&... r){
                for (size_t i = 0; i < state_proto.size(); ++i){
                    f(state_proto[i], q[i]..., rhs_proto[i], r[i]...);
                }
            }, rhs_states);
        }, states);
    }

    template<typename To, typename From>
    static void resize_like(rhs_type<To>& dst, const state_type<From>& ref){
        if constexpr (N == 0){
            dst.x.resize(ref.size());
        }
    }

    using JD = ode::contracts::JacobianDescriptor<N, SplitSystem, ndspan::Layout::F>;
};

/// @brief The split systems of N components, of a static and of a runtime size, seen through the
/// contract template, as the solvers of a user's system see it.
template<size_t N>
using SplitKinds = std::tuple<ode::SystemDescriptor<SplitSystem<N>>, ode::SystemDescriptor<SplitSystem<0>>>;

/// @brief Every kind of system of N components: StateKinds, then SplitKinds.
template<size_t N>
using AllKinds = std::tuple<StaticSize<N>, RuntimeSize, ode::SystemDescriptor<SplitSystem<N>>, ode::SystemDescriptor<SplitSystem<0>>>;


/// @brief Whether the size of the states of SD is only known at runtime.
template<typename SD>
inline constexpr bool is_runtime_sized = !std::is_trivially_copyable_v<state_t<double, SD>>;

/// @brief Whether the states of SD are of another type than its rhs-states.
template<typename SD>
inline constexpr bool is_split = !std::is_same_v<state_t<double, SD>, rhs_t<double, SD>>;

/// @brief A section name for the kind of state of SD.
template<typename SD>
inline constexpr std::string_view kind_name = is_split<SD>
    ? (is_runtime_sized<SD> ? "runtime-sized split system" : "static-sized split system")
    : (is_runtime_sized<SD> ? "runtime-sized state" : "static-sized state");


namespace detail{

// A V with the given components, from an initializer list if it takes one
template<typename V, typename T>
V make_from(std::initializer_list<T> values){
    if constexpr (std::is_constructible_v<V, std::initializer_list<T>>){
        return V(values);
    } else {
        V v{};
        if (values.size() != v.size()){
            throw std::invalid_argument("make_from: wrong number of components");
        }
        std::copy(values.begin(), values.end(), v.begin());
        return v;
    }
}

} // namespace odetest::detail

/// @brief The state of SD with the given components.
template<typename SD, typename T>
state_t<T, SD> make_state(std::initializer_list<T> values){
    return detail::make_from<state_t<T, SD>>(values);
}

/// @brief The rhs-state of SD with the given components.
template<typename SD, typename T>
rhs_t<T, SD> make_rhs(std::initializer_list<T> values){
    return detail::make_from<rhs_t<T, SD>>(values);
}

/// @brief A state of SD with every component equal to `value`, shaped like `like`, e.g. a tolerance
/// or a step for finite differences.
template<typename SD, typename T>
real_state_t<T, SD> uniform_like(const state_t<T, SD>& like, const T& value){
    real_state_t<T, SD> out{};
    SD::state_dtor::resize_like(out, like);
    ode::for_each<typename SD::state_dtor>([&value](T& out_i){ out_i = value; }, out);
    return out;
}

/// @brief An rhs-state of SD with every component equal to `value`, of the shape of the rhs at
/// the state `like`.
template<typename SD, typename T>
ode::rhs_type<T, SD> uniform_rhs_like(const state_t<T, SD>& like, const T& value){
    ode::rhs_type<T, SD> out{};
    SD::resize_like(out, like);
    ode::for_each<typename SD::rhs_dtor>([&value](T& out_i){ out_i = value; }, out);
    return out;
}

/// @brief The tolerances of a solver over SD: both bound the error of each coordinate, in its units,
/// so both have the shape of a state.
template<typename SD, typename T>
struct Tolerances{
    real_state_t<T, SD> rtol;
    real_state_t<T, SD> atol;
};

/// @brief Tolerances of `rtol` and `atol` in every component, for the states shaped like `like`.
template<typename SD, typename T>
Tolerances<SD, T> uniform_tolerances(const state_t<T, SD>& like, const T& rtol, const T& atol){
    return {.rtol = uniform_like<SD, T>(like, rtol), .atol = uniform_like<SD, T>(like, atol)};
}

/// @brief Tolerances of `value` in every component of both.
template<typename SD, typename T>
Tolerances<SD, T> uniform_tolerances(const state_t<T, SD>& like, const T& value){
    return uniform_tolerances<SD, T>(like, value, value);
}

/// @brief The state of a variational solver over SD: the main state, and its deviation vector, a
/// state of SD.
template<typename SD, typename T>
using var_state_t = state_t<T, ode::contracts::VarSD<SD>>;

template<typename SD, typename T>
var_state_t<SD, T> make_var_state(std::initializer_list<T> main, std::initializer_list<T> variation){
    return var_state_t<SD, T>{.main = make_state<SD, T>(main), .variation = make_state<SD, T>(variation)};
}

/// @brief The rhs-state of a variational solver over SD, (f, J*delta_q): both rhs-states of SD.
template<typename SD, typename T>
using var_rhs_t = rhs_t<T, ode::contracts::VarSD<SD>>;

template<typename SD, typename T>
var_rhs_t<SD, T> make_var_rhs(std::initializer_list<T> main, std::initializer_list<T> variation){
    return var_rhs_t<SD, T>{.main = make_rhs<SD, T>(main), .variation = make_rhs<SD, T>(variation)};
}

/// @brief A Jacobian matrix of SD, shaped for states like `like`.
template<typename SD, typename T>
jacmat_t<T, SD> make_jacmat(const state_t<T, SD>& like){
    return ode::jacmat_like<T, SD>(like);
}

/// @brief The current state of a solver, which may lie between its last two steps.
template<typename Solver>
typename Solver::State current_state(const Solver& solver){
    typename Solver::State q = solver.vector_new();
    solver.FillCurrentState(q);
    return q;
}

} // namespace odetest
