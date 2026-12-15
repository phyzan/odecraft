#pragma once

#include <ostream>
#include <tuple>
#include <utility>


namespace ode{


template<typename Derived>
struct StateDescriptor{

    template<typename S>
    using state_type = typename Derived::template state_type<S>;

    template<typename To, typename From>
    static void resize_like(state_type<To>& dst, const state_type<From>& ref){
        Derived::resize_like(dst, ref);
    }

    template<typename F, typename First, typename... Rest>
    static void for_each(F&& f, First&& proto, Rest&&... rest){
        Derived::for_each(std::forward<F>(f), std::forward<First>(proto), std::forward<Rest>(rest)...);
    }

    // Whether f(proto_i, rest_i...) is true for every element i, as for_each visits them. It stops
    // at the first false.
    template<typename F, typename First, typename... Rest>
    static bool all_true(F&& f, First&& proto, Rest&&... rest){
        return Derived::all_true(std::forward<F>(f), std::forward<First>(proto), std::forward<Rest>(rest)...);
    }

    // Prints the state, in show_state
    template<typename V>
    static std::ostream& console(std::ostream& out, const state_type<V>& state){
        return Derived::console(out, state);
    }

};

template<typename Derived>
struct SystemDescriptor{

    /*
    dy/dt = f(t, y)
    */

    // Seen through StateDescriptor too, so that the solvers reach them only through the contract
    using state_dtor = StateDescriptor<typename Derived::state_dtor>; // StateDescriptor for the state `y` of an ode
    using rhs_dtor = StateDescriptor<typename Derived::rhs_dtor>; // StateDescriptor for the rhs `dy/dt` of an ode.

    /*
    One can argue that dy/dt and y can be described using the same state type,
    however from a more abstract point of view this is quite restrictive.
    Consider the ODE system that described the streamlines of a vectorfield:
    dx/dt = f(t, x), where in general relativity, x = x^i and f(t, x) = v^i,
    the contravariant components of the vectorfield.

    The coordinates x^i, the state of the ODE system, is entirely different,
    as a mathematical quantity, from the rhs type of the ODE system, which is
    a tensor of rank 1.

    Even though both can be represented using an array of e.g. 3 elements,
    the abstraction that this library aims to provide is useful only if it
    allows users to define dynamical systems that enforce a strict
    self-consistency of their mathematical properties at compile time.

    The states are the points, and the rhs-states the rhs of the ode system.

    A system whose state is its own rhs-state, as in R^n, has state_dtor = rhs_dtor.

    */

    template<typename S>
    using state_type = state_dtor::template state_type<S>;

    template<typename S>
    using rhs_type = rhs_dtor::template state_type<S>;

    template<typename T>
    using value_type = typename Derived::template value_type<T>; // e.g. T or std::complex<T>

    template<typename T>
    static T norm_sqr(const value_type<T>& s){
        return Derived::norm_sqr(s);
    }

    // The system's mixed loop: f(state_proto_i, states_i..., rhs_proto_i, rhs_states_i...) for each
    // element i of its states and then its rhs-states, all of the shapes of the two prototypes
    // (e.g. y_new = y + h*f). It visits the elements in the order state_dtor and rhs_dtor do, and is
    // the system's and not its descriptors', as only the system knows how their elements correspond.
    // The solvers call it through ode::mixed_for_each<SD>, which takes the prototypes apart.
    template<typename F, typename SP, typename RP, typename... Q, typename... R>
    static void mixed_for_each(F&& f, SP&& state_proto, RP&& rhs_proto, std::tuple<Q...> states, std::tuple<R...> rhs_states){
        Derived::mixed_for_each(std::forward<F>(f), std::forward<SP>(state_proto), std::forward<RP>(rhs_proto), std::move(states), std::move(rhs_states));
    }

    // Gives dst, an rhs-state, the shape that the rhs of the state ref has
    template<typename To, typename From>
    static void resize_like(rhs_type<To>& dst, const state_type<From>& ref){
        Derived::resize_like(dst, ref);
    }

    // or could be `using JD = ...` if JD exists elsewhere, but is implemented for this SD's states and rhs-states
    struct JD{

        // The ode solvers reach the Jacobian only through SD::JD::resize_like and the functions below,
        // and never index it. For usual matrix-like jacobian: J(i, j) = df_i/dq_j: its rows run over
        // the elements of the rhs, and its columns over those of the state. The jacobian_matrix need not
        // hold n*n elements, so the ode operations must be jacobian-agnostic.
        // e.g. a pattern may store only its nonzero ones.

        template<typename S>
        using jacobian_matrix = typename Derived::JD::template jacobian_matrix<S>;

        // The Jacobian at the state ref
        template<typename S, typename From>
        static void resize_like(jacobian_matrix<S>& J, const state_type<From>& ref){
            Derived::JD::resize_like(J, ref);
        }

        // f(J_ij, rest_ij...) for every entry the jacobian_matrices hold, all of one shape, e.g. to
        // combine two Jacobians entry by entry
        template<typename F, typename First, typename... Rest>
        static void for_each(F&& f, First&& jacmat, Rest&&... rest){
            Derived::JD::for_each(std::forward<F>(f), std::forward<First>(jacmat), std::forward<Rest>(rest)...);
        }

        // Whether f(J_ij, rest_ij...) is true for every entry the jacobian_matrices hold, all of one
        // shape. It stops at the first false.
        template<typename F, typename First, typename... Rest>
        static bool all_true(F&& f, First&& jacmat, Rest&&... rest){
            return Derived::JD::all_true(std::forward<F>(f), std::forward<First>(jacmat), std::forward<Rest>(rest)...);
        }

        // ---- Filling a Jacobian ----
        // The two are each other's transpose. A column is df/dq_j, an rhs-state, and a row the
        // gradient of f_i, which has the shape of the state.

        // By columns (finite differences), one per element j of the state: states... are states
        // and rhs-states in any mix, as for SD::mixed_for_each (e.g. the point, a tolerance, the steps
        // of a difference), and g(states[j]...) returns column j of every
        // J_k as a tuple of rhs-states, e.g. std::tie(col_0, col_1, ...), where
        // out = std::tie(J_0, J_1, ...), all of one shape. f(J_k(i, j), col_k[i]) writes each
        // entry J_k holds. Use g's result before the next call.
        template<typename Prim, typename Sec, typename... J, typename... Q>
        static void for_each_column(Prim&& f, Sec&& g, std::tuple<J&...> out, Q&&... states){
            Derived::JD::for_each_column(std::forward<Prim>(f), std::forward<Sec>(g), out, std::forward<Q>(states)...);
        }

        // By rows (autodiff), one per element i of the rhs: rhs_states... are rhs-states (e.g. of
        // duals, f_i), and g(rhs_states[i]...) returns row i of every J_k as a tuple of
        // state-shaped gradients. f(J_k(i, j), row_k[j]).
        template<typename Prim, typename Sec, typename... J, typename... F>
        static void for_each_row(Prim&& f, Sec&& g, std::tuple<J&...> out, F&&... rhs_states){
            Derived::JD::for_each_row(std::forward<Prim>(f), std::forward<Sec>(g), out, std::forward<F>(rhs_states)...);
        }

        // out = c*src. out may be src.
        template<typename T>
        static void scale(jacobian_matrix<value_type<T>>& out, const T& c, const jacobian_matrix<value_type<T>>& src){
            Derived::JD::scale(out, c, src);
        }

        struct linalg{

            // Toolkit for matrix-related calculations.
            // Anything inside this struct does NOT need to be templated, as calls will be
            // made using JD::linalg::some_func(my_buffers...), and not somefunc::template <T>...

            // For templated functions, template resolution works, for non-templated it works as long as the types match, which is why the library guarantees that the jacobian_matrix's template
            // will only be substituted with SD::value_type<T>, where T is the main real-type template
            // scalar value (e.g. double, mpreal or whatever) that is passed to the solver.


            // Which is why the provided functions must at least accept
            // types that correspond to the Real type `T` provided in the Solver's
            // template parameters. Templated on T, as below, they take the elements
            // as value_type<T>, and abs() of an element gives a T.

            // J, and the iteration matrix I - c*J made of it, act on states, displacements of q such
            // as the corrections of the Newton iterations of BDF, and give rhs-states: dot and dot_add
            // multiply a state, and lu_solve solves for one.

            // The row pivots of an LU factorization
            using pivots_type = typename Derived::JD::linalg::pivots_type; // e.g. std::vector<size_t>;


            // ---- Products ----

            // out = J * v, the derivative of the rhs along v, a state in the units of q (e.g. the
            // deviation of the variational equations, d(delta_q)/dt = J * delta_q). out must not be v.
            template<typename T>
            static void dot(rhs_type<value_type<T>>& out, const jacobian_matrix<value_type<T>>& J, const state_type<value_type<T>>& v){
                Derived::JD::linalg::dot(out, J, v);
            }

            // out += a*J*v, for v a state as in dot. out must not be v.
            template<typename T>
            static void dot_add(rhs_type<value_type<T>>& out, const T& a, const jacobian_matrix<value_type<T>>& J, const state_type<value_type<T>>& v){
                Derived::JD::linalg::dot_add(out, a, J, v);
            }

            // out = I - c*J, the iteration matrix of the implicit methods (BDF: c = h/alpha). out may be J.
            template<typename T>
            static void identity_minus(jacobian_matrix<value_type<T>>& out, const T& c, const jacobian_matrix<value_type<T>>& J){
                Derived::JD::linalg::identity_minus(out, c, J);
            }


            // ---- Linear systems ----

            // Factorizes A in place, P*A = L*U with partial pivoting: A is overwritten with L below the
            // diagonal (its unit diagonal implied) and U on and above it, and piv takes the size of A.
            // Returns false if A is (nearly) singular.
            // A jacobian_matrix of a pattern whose factors fill in (e.g. a band, with pivoting) must
            // leave room for the fill-in, as LAPACK's band storage does.
            template<typename T>
            static bool lu_factor(jacobian_matrix<value_type<T>>& A, pivots_type& piv){
                return Derived::JD::linalg::lu_factor(A, piv);
            }

            // x = A^-1 * b, into x, a state of the shape of b, for b an rhs-state, from the A and piv that
            // lu_factor wrote. b is scratch: it may be overwritten. x may be b, where the two are of the
            // same type.
            template<typename T>
            static void lu_solve(state_type<value_type<T>>& x, const jacobian_matrix<value_type<T>>& LU, const pivots_type& piv, rhs_type<value_type<T>>& b){
                Derived::JD::linalg::lu_solve(x, LU, piv, b);
            }
        };

    };
};

} // namespace ode

