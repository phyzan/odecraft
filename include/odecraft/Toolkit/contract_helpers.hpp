#pragma once

/*
The one way the library walks the elements of states, rhs-states and Jacobians: through these
free functions, never through the descriptors' own, e.g.

    for_each<typename SD::rhs_dtor>(f, out, a, b);
    for_each<typename SD::JD>(f, B, J);
    all_true<typename SD::state_dtor>(f, q);
    all_true<typename SD::JD>(f, J);
    mixed_for_each<SD>(f, std::forward_as_tuple(y, q), std::forward_as_tuple(k));

Each checks at compile time that every argument is of the kind the descriptor describes, a state
of D (D::state_type<S> for some S) or a Jacobian of JD (JD::jacobian_matrix<S>), so that a state
passed where an rhs-state belongs is a hard error, even when the descriptor itself would take it.
The check deduces S from the argument's type, so the descriptor's alias must name a type S can be
deduced from, e.g. std::vector<S>, and not std::conditional_t<..., S, ...>.
*/

#include <tuple>
#include <type_traits>
#include <utility>

namespace ode{

namespace detail{

// probe(x) is well formed only for a state of D
template<typename D>
struct StateProbe{
    template<typename S>
    static void probe(const typename D::template state_type<S>&);
};

// probe(x) is well formed only for a Jacobian of JD
template<typename JD>
struct JacobianProbe{
    template<typename S>
    static void probe(const typename JD::template jacobian_matrix<S>&);
};

// Whether D describes Jacobians (an SD::JD) rather than states
template<typename D>
concept describes_jacobians = requires { typename D::template jacobian_matrix<double>; };

} // namespace ode::detail

// Whether X is a state of the State Descriptor D, of any value type: D::state_type<S> for some S
template<typename D, typename X>
inline constexpr bool is_state_of = requires (const std::remove_cvref_t<X>& x){ detail::StateProbe<D>::probe(x); };

// Whether X is a jacobian_matrix of the Jacobian Descriptor JD, of any value type
template<typename JD, typename X>
inline constexpr bool is_jacobian_of = requires (const std::remove_cvref_t<X>& x){ detail::JacobianProbe<JD>::probe(x); };


/**
 * @brief f(x0_i, x_i...) for each element i of the states x0, x... of the State Descriptor D, in
 * lockstep, e.g. for_each<typename SD::rhs_dtor>(f, out, a, b). Or D is a Jacobian Descriptor
 * (SD::JD) and x0, x... its jacobian_matrices, all of one shape, and i each entry they hold.
 */
template<typename D, typename F, typename X0, typename... X>
void for_each(F&& f, X0&& x0, X&&... x){
    if constexpr (detail::describes_jacobians<D>){
        static_assert(is_jacobian_of<D, X0> && (is_jacobian_of<D, X> && ...), "for_each<JD>: every argument must be a Jacobian of JD, JD::jacobian_matrix<S> for some S");
    } else {
        static_assert(is_state_of<D, X0> && (is_state_of<D, X> && ...), "for_each<D>: every argument must be a state of D, D::state_type<S> for some S");
    }
    D::for_each(std::forward<F>(f), std::forward<X0>(x0), std::forward<X>(x)...);
}

/**
 * @brief Whether f(x0_i, x_i...) is true for every element i, as for_each visits them. It stops at
 * the first false. D is a State Descriptor and x0, x... its states, or D is a Jacobian Descriptor
 * (SD::JD) and x0, x... its jacobian_matrices, all of one shape.
 */
template<typename D, typename F, typename X0, typename... X>
bool all_true(F&& f, X0&& x0, X&&... x){
    if constexpr (detail::describes_jacobians<D>){
        static_assert(is_jacobian_of<D, X0> && (is_jacobian_of<D, X> && ...), "all_true<JD>: every argument must be a Jacobian of JD, JD::jacobian_matrix<S> for some S");
    } else {
        static_assert(is_state_of<D, X0> && (is_state_of<D, X> && ...), "all_true<D>: every argument must be a state of D, D::state_type<S> for some S");
    }
    return D::all_true(std::forward<F>(f), std::forward<X0>(x0), std::forward<X>(x)...);
}

/**
 * @brief f(x_i..., z_i...) for each element i of the states x... of the System Descriptor SD and then
 * its rhs-states z..., at least one of each, through SD::mixed_for_each with the first of each as
 * its prototypes. E.g. y_new = y + h*k is mixed_for_each<SD>(g, std::forward_as_tuple(y_new, y), std::forward_as_tuple(k)).
 */
template<typename SD, typename F, typename... X, typename... Z>
void mixed_for_each(F&& f, std::tuple<X...> states, std::tuple<Z...> rhs_states){
    static_assert(sizeof...(X) > 0 && sizeof...(Z) > 0, "mixed_for_each takes at least one state and one rhs-state");
    static_assert((is_state_of<typename SD::state_dtor, X> && ...), "mixed_for_each<SD>: every one of the states must be a state of SD");
    static_assert((is_state_of<typename SD::rhs_dtor, Z> && ...), "mixed_for_each<SD>: every one of the rhs-states must be an rhs-state of SD");
    std::apply([&f, &rhs_states](auto&& x0, auto&&... x){
        std::apply([&](auto&& z0, auto&&... z){
            SD::mixed_for_each(f, std::forward<decltype(x0)>(x0), std::forward<decltype(z0)>(z0),
                std::forward_as_tuple(std::forward<decltype(x)>(x)...), std::forward_as_tuple(std::forward<decltype(z)>(z)...));
        }, std::move(rhs_states));
    }, std::move(states));
}

} // namespace ode
