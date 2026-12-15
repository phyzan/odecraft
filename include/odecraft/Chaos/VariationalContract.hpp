#pragma once

#include <array>
#include <tuple>
#include <type_traits>
#include <utility>

#include <odecraft/Toolkit/Tools.hpp>

namespace ode::contracts{

namespace detail{

// Whether a tuple holds only lvalue references, so that what they refer to outlives it
template<typename Tuple>
inline constexpr bool holds_references = false;

template<typename... E>
inline constexpr bool holds_references<std::tuple<E...>> = (std::is_lvalue_reference_v<E> && ...);

} // namespace ode::contracts::detail

// A state and its variation, both of the State Descriptor MD of VarST below
template<typename Main>
struct VarState{
    Main main;
    Main variation;
};

// The State Descriptor of a pair of states of MD, `.main` and `.variation`
template<typename MD>
struct VarST{

    template<typename S>
    using state_type = VarState<typename MD::template state_type<S>>;

    template<typename To, typename From>
    static void resize_like(state_type<To>& dst, const state_type<From>& ref){
        MD::resize_like(dst.main, ref.main);
        MD::resize_like(dst.variation, ref.variation);
    }

    template<typename F, typename First, typename... Rest>
    static void for_each(F&& f, First&& proto, Rest&&... rest){
        // Forwarding the state, then taking its member, keeps its constness and value category
        ode::for_each<MD>(f, std::forward<First>(proto).main, std::forward<Rest>(rest).main...);
        ode::for_each<MD>(f, std::forward<First>(proto).variation, std::forward<Rest>(rest).variation...);
    }

    template<typename F, typename First, typename... Rest>
    static bool all_true(F&& f, First&& proto, Rest&&... rest){
        // if false for the main parts, then it wont even check the variations
        return ode::all_true<MD>(f, std::forward<First>(proto).main, std::forward<Rest>(rest).main...)
            && ode::all_true<MD>(f, std::forward<First>(proto).variation, std::forward<Rest>(rest).variation...);
    }

    template<typename V>
    static std::ostream& console(std::ostream& out, const state_type<V>& state){
        MD::console(out, state.main) << "\n";
        return MD::console(out, state.variation);
    }

};


/*
The System Descriptor of the variational equations of the system SD:

    dq/dt = f(t, q)
    d(delta_q)/dt = J(t, q) * delta_q

The state is (q, delta_q), and its rhs (f, J*delta_q). The deviation vector delta_q is a
displacement of q, in its units, so it is a state of SD: the state is VarST<SD::state_dtor>, and the
rhs VarST<SD::rhs_dtor>.
*/
template<typename SD>
struct VarSD{

    using state_dtor = VarST<typename SD::state_dtor>;
    using rhs_dtor = VarST<typename SD::rhs_dtor>;

    template<typename S>
    using state_type = typename state_dtor::template state_type<S>;

    template<typename S>
    using rhs_type = typename rhs_dtor::template state_type<S>;

    template<typename T>
    using value_type = value_t<T, SD>; // same value_type

    template<typename T>
    static T norm_sqr(const value_type<T>& value){
        return SD::norm_sqr(value);
    }

    // The mains through SD's mixed loop, then the variations through it again
    template<typename F, typename SP, typename RP, typename... Q, typename... R>
    static void mixed_for_each(F&& f, SP&& state_proto, RP&& rhs_proto, std::tuple<Q...> states, std::tuple<R...> rhs_states){
        std::apply([&](auto&&... q){
            std::apply([&](auto&&... r){
                ode::mixed_for_each<SD>(f,
                    std::forward_as_tuple(std::forward<SP>(state_proto).main, std::forward<decltype(q)>(q).main...),
                    std::forward_as_tuple(std::forward<RP>(rhs_proto).main, std::forward<decltype(r)>(r).main...));
                ode::mixed_for_each<SD>(f,
                    std::forward_as_tuple(std::forward<SP>(state_proto).variation, std::forward<decltype(q)>(q).variation...),
                    std::forward_as_tuple(std::forward<RP>(rhs_proto).variation, std::forward<decltype(r)>(r).variation...));
            }, std::move(rhs_states));
        }, std::move(states));
    }

    template<typename To, typename From>
    static void resize_like(rhs_type<To>& dst, const state_type<From>& ref){
        SD::resize_like(dst.main, ref.main);
        SD::resize_like(dst.variation, ref.variation);
    }


    struct JD{

        /*
        [J,             0
         dJ/dq*delta_q  J]
        */

        // mat[0] = jacobian of the main system, df/dq, for upper left and lower right of the true jacobian
        // mat[1] = d(J)/dq * delta_q for lower left
        template<typename S>
        using jacobian_matrix = std::array<typename SD::JD::template jacobian_matrix<S>, 2>;

        // Both blocks are Jacobians of the main system at ref.main
        template<typename S, typename From>
        static void resize_like(jacobian_matrix<S>& J, const state_type<From>& ref){
            SD::JD::resize_like(J[0], ref.main);
            SD::JD::resize_like(J[1], ref.main);
        }

        // Block by block, both blocks of every matrix together
        template<typename F, typename First, typename... Rest>
        static void for_each(F&& f, First&& jacmat, Rest&&... rest){
            ode::for_each<typename SD::JD>(f, jacmat[0], rest[0]...);
            ode::for_each<typename SD::JD>(f, jacmat[1], rest[1]...);
        }

        // Block by block, both blocks of every matrix together
        template<typename F, typename First, typename... Rest>
        static bool all_true(F&& f, First&& jacmat, Rest&&... rest){
            return ode::all_true<typename SD::JD>(f, jacmat[0], rest[0]...) && ode::all_true<typename SD::JD>(f, jacmat[1], rest[1]...);
        }

        // Only the columns by the elements of main: each is that column of both blocks,
        // [J; dJ/dq*delta_q], an rhs-state. The columns by variation are [0; J], already in block 0.
        template<typename Prim, typename Sec, typename... J, typename... Q>
        static void for_each_column(Prim&& f, Sec&& g, std::tuple<J&...> out, Q&&... states){
            SD::JD::for_each_column(std::forward<Prim>(f), [&g](auto&&... elems){
                decltype(auto) cols = g(std::forward<decltype(elems)>(elems)...);
                static_assert(detail::holds_references<std::remove_cvref_t<decltype(cols)>>, "g must return references, e.g. std::tie");
                return std::apply([](auto&... col){
                    return std::tuple_cat(std::tie(col.main, col.variation)...);
                }, cols);
            }, blocks(out), states.main...);
        }

        // Only the rows of the outputs of variation: each gradient, of the shape of the state, is
        // that row of both blocks, [dJ/dq*delta_q, J]. The rows of main are [J, 0], nothing new.
        template<typename Prim, typename Sec, typename... J, typename... F>
        static void for_each_row(Prim&& f, Sec&& g, std::tuple<J&...> out, F&&... rhs_states){
            SD::JD::for_each_row(std::forward<Prim>(f), [&g](auto&&... elems){
                decltype(auto) rows = g(std::forward<decltype(elems)>(elems)...);
                static_assert(detail::holds_references<std::remove_cvref_t<decltype(rows)>>, "g must return references, e.g. std::tie");
                return std::apply([](auto&... row){
                    return std::tuple_cat(std::tie(row.variation, row.main)...);
                }, rows);
            }, blocks(out), rhs_states.variation...);
        }

        // out = c*src, block by block. out may be src.
        template<typename T>
        static void scale(jacobian_matrix<value_type<T>>& out, const T& c, const jacobian_matrix<value_type<T>>& src){
            SD::JD::scale(out[0], c, src[0]);
            SD::JD::scale(out[1], c, src[1]);
        }

        struct linalg{

            // out = J*v: out.main = J*v.main, out.variation = dJ/dq*delta_q*v.main + J*v.variation.
            // out must not be v.
            template<typename T>
            static void dot(rhs_type<value_type<T>>& out, const jacobian_matrix<value_type<T>>& J, const state_type<value_type<T>>& v){
                SD::JD::linalg::dot(out.main, J[0], v.main);
                SD::JD::linalg::dot(out.variation, J[1], v.main);
                SD::JD::linalg::dot_add(out.variation, T(1), J[0], v.variation);
            }

            // out += a*J*v, as dot. out must not be v.
            template<typename T>
            static void dot_add(rhs_type<value_type<T>>& out, const T& a, const jacobian_matrix<value_type<T>>& J, const state_type<value_type<T>>& v){
                SD::JD::linalg::dot_add(out.main, a, J[0], v.main);
                SD::JD::linalg::dot_add(out.variation, a, J[1], v.main);
                SD::JD::linalg::dot_add(out.variation, a, J[0], v.variation);
            }

            // out = I - c*J: the identity is on the diagonal blocks only, so block 0 is I - c*J
            // and block 1 is -c*dJ/dq*delta_q. out may be J.
            template<typename T>
            static void identity_minus(jacobian_matrix<value_type<T>>& out, const T& c, const jacobian_matrix<value_type<T>>& J){
                SD::JD::linalg::identity_minus(out[0], c, J[0]);
                SD::JD::scale(out[1], T(-c), J[1]);
            }

            // The pivots of block 0, the only block factored
            using pivots_type = typename SD::JD::linalg::pivots_type;

            // The iteration matrix is block lower triangular, [[A, 0], [C, A]]: only A, block 0, is
            // factored, and the matrix is singular exactly when A is
            template<typename T>
            static bool lu_factor(jacobian_matrix<value_type<T>>& A, pivots_type& piv){
                return SD::JD::linalg::lu_factor(A[0], piv);
            }

            // Block forward substitution: A x.main = b.main, then A x.variation = b.variation - C x.main,
            // whose right-hand side is formed in b.variation. x may be b, where SD's lu_solve allows it.
            template<typename T>
            static void lu_solve(state_type<value_type<T>>& x, const jacobian_matrix<value_type<T>>& LU, const pivots_type& piv, rhs_type<value_type<T>>& b){
                SD::JD::linalg::lu_solve(x.main, LU[0], piv, b.main);
                SD::JD::linalg::dot_add(b.variation, T(-1), LU[1], x.main);
                SD::JD::linalg::lu_solve(x.variation, LU[0], piv, b.variation);
            }

        };

    private:

        // Both blocks of every matrix: std::tie(J_0[0], J_0[1], J_1[0], J_1[1], ...)
        template<typename... J>
        static auto blocks(std::tuple<J&...> out){
            return std::apply([](auto&... Jk){
                return std::tuple_cat(std::tie(Jk[0], Jk[1])...);
            }, out);
        }

    };

};

} // namespace ode::contracts