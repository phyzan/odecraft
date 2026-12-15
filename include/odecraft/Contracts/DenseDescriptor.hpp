#pragma once

#include <tuple>

#include <odecraft/Toolkit/Tools.hpp>


namespace ode::contracts{

// ArrayGetter must have a using type<T>, and a resize_like
template<typename ArrayGetter>
struct ArrayStateDescriptor{

    template<typename S>
    using state_type = typename ArrayGetter::template type<S>;

    template<typename F, typename U, typename... Rest>
    static void for_each(F&& f, U&& proto, Rest&&... rest){
        for (size_t i = 0; i < proto.size(); i++){
            f(proto[i], rest[i]...);
        }
    }

    template<typename F, typename U, typename... Rest>
    static bool all_true(F&& f, U&& proto, Rest&&... rest){
        for (size_t i = 0; i < proto.size(); i++){
            if (!f(proto[i], rest[i]...)){
                return false;
            }
        }
        return true;
    }

    template<typename To, typename From>
    static void resize_like(state_type<To>& dst, const state_type<From>& ref){
        ArrayGetter::resize_like(dst, ref);
    }

    static std::ostream& console(std::ostream& out, const auto& state){
        for (size_t i = 0; i < state.size(); ++i){
            out << (i > 0 ? " " : "") << state[i];
        }
        return out;
    }

}; // struct ArrayTypeDescriptor


// The dense N x N Jacobian of the system SD, J(i, j) = df_i/dq_j, which takes its states, displacements
// of q, to rhs-states
template<size_t N, typename SD, ndspan::Layout LY>
struct JacobianDescriptor{

    template<typename S>
    using jacobian_matrix = ndspan::Array2D<S, N, N, LY>;

    template<typename S>
    using state_type = typename SD::template state_type<S>;

    template<typename S>
    using rhs_type = typename SD::template rhs_type<S>;

    template<typename T>
    using value_type = typename SD::template value_type<T>;

    template<typename S, typename From>
    static void resize_like(jacobian_matrix<S>& J, const From& ref){
        if constexpr (N == 0){
            J.resize(ref.size(), ref.size());
        }
    }

    template<typename F, typename First, typename... Rest>
    static void for_each(F&& f, First&& J, Rest&&... rest){
        const size_t n = J.size();
        for (size_t k = 0; k < n; ++k){
            f(J[k], rest[k]...);
        }
    }

    template<typename F, typename First, typename... Rest>
    static bool all_true(F&& f, First&& J, Rest&&... rest){
        const size_t n = J.size();
        for (size_t k = 0; k < n; ++k){
            if (!f(J[k], rest[k]...)){
                return false;
            }
        }
        return true;
    }

    // out = std::tie(J_0, J_1, ...): g returns column j of every J_k as a tuple
    template<typename Prim, typename Sec, typename... J, typename... Q>
    static void for_each_column(Prim&& f, Sec&& g, std::tuple<J&...> out, Q&&... states){
        // Q... are states and rhs-states in any mix, such that g(states[j]...) -> tuple of rhs-states
        const size_t n = rows(std::get<0>(out));
        for (size_t j = 0; j < n; ++j){
            decltype(auto) cols_j = g(states[j]...);
            static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(cols_j)>> == sizeof...(J), "g must return one column per matrix");
            [&]<size_t... k>(std::index_sequence<k...>){
                (fill_column(f, std::get<k>(out), j, std::get<k>(cols_j)), ...);
            }(std::index_sequence_for<J...>{});
        }
    }

    // The same transposed: F... are rhs-states, such that g(rhs_states[i]...) -> tuple of state-shaped rows
    template<typename Prim, typename Sec, typename... J, typename... F>
    static void for_each_row(Prim&& f, Sec&& g, std::tuple<J&...> out, F&&... rhs_states){
        const size_t n = rows(std::get<0>(out));
        for (size_t i = 0; i < n; ++i){
            decltype(auto) rows_i = g(rhs_states[i]...);
            static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(rows_i)>> == sizeof...(J), "g must return one row per matrix");
            [&]<size_t... k>(std::index_sequence<k...>){
                (fill_row(f, std::get<k>(out), i, std::get<k>(rows_i)), ...);
            }(std::index_sequence_for<J...>{});
        }
    }

    // out = c*src. out may be src.
    template<typename T>
    static void scale(jacobian_matrix<value_type<T>>& out, const T& c, const jacobian_matrix<value_type<T>>& src){
        const size_t n = src.size();
        for (size_t k = 0; k < n; ++k){
            out[k] = c * src[k];
        }
    }

    // The loops run down the columns, which are contiguous. The vectors multiplied, and solved for,
    // are states, and the products and right-hand sides rhs-states.
    struct linalg{

        using pivots_type = std::conditional_t<(N > 0), std::array<size_t, N>, std::vector<size_t>>;

        // out = J * v, a sum of the columns of J, for v a state. out must not be v.
        template<typename T>
        static void dot(rhs_type<value_type<T>>& out, const jacobian_matrix<value_type<T>>& J, const state_type<value_type<T>>& v){
            using S = value_type<T>;
            const size_t n = rows(J);
            const S* a = J.data();
            for (size_t i = 0; i < n; ++i){
                out[i] = 0;
            }
            for (size_t j = 0; j < n; ++j){
                const S* J_j = a + j*n;
                const cache_t<S> v_j = v[j];
                for (size_t i = 0; i < n; ++i){
                    out[i] += J_j[i] * v_j;
                }
            }
        }

        // out += a*J*v, the columns of J scaled by a*v, for v a state. out must not be v.
        template<typename T>
        static void dot_add(rhs_type<value_type<T>>& out, const T& a, const jacobian_matrix<value_type<T>>& J, const state_type<value_type<T>>& v){
            using S = value_type<T>;
            const size_t n = rows(J);
            const S* M = J.data();
            for (size_t j = 0; j < n; ++j){
                const S* J_j = M + j*n;
                const cache_t<S> av_j = a*v[j];
                for (size_t i = 0; i < n; ++i){
                    out[i] += J_j[i] * av_j;
                }
            }
        }

        // out = I - c*J. out may be J.
        template<typename T>
        static void identity_minus(jacobian_matrix<value_type<T>>& out, const T& c, const jacobian_matrix<value_type<T>>& J){
            const size_t n = rows(J);
            for (size_t j = 0; j < n; ++j){
                for (size_t i = 0; i < n; ++i){
                    if (i == j){
                        out(i, j) = T(1) - c*J(i, j);
                    } else {
                        out(i, j) = -c*J(i, j);
                    }
                }
            }
        }

        // LU factorization with partial pivoting, P*A = L*U, in place: A is overwritten with L below
        // the diagonal (its unit diagonal implied) and U on and above it. Step k of the elimination
        // swaps row k with row piv[k] >= k. Returns false if A is (nearly) singular.
        template<typename T>
        static bool lu_factor(jacobian_matrix<value_type<T>>& A, pivots_type& piv){
            using S = value_type<T>;
            const size_t n = rows(A);
            if constexpr (N == 0){
                piv.resize(n);
            }
            S* a = A.data();

            // Elimination below the diagonal, one column k at a time
            for (size_t k = 0; k < n; ++k){
                S* A_k = a + k*n;

                // The pivot row is the one with the largest entry of column k, on or below the diagonal
                size_t p = k;
                T max_val = abs(A_k[k]);
                for (size_t i = k+1; i < n; ++i){
                    T val = abs(A_k[i]);
                    if (val > max_val){
                        max_val = val;
                        p = i;
                    }
                }
                piv[k] = p;

                // Check singular. NaN passes, and surfaces in the solutions instead.
                if (max_val < 1e-15){
                    return false;
                }

                if (p != k){
                    for (size_t j = 0; j < n; ++j){
                        std::swap(a[k + j*n], a[p + j*n]);
                    }
                }

                // Column k of L, then the update of the columns after it
                for (size_t i = k+1; i < n; ++i){
                    A_k[i] /= A_k[k];
                }
                for (size_t j = k+1; j < n; ++j){
                    S* A_j = a + j*n;
                    const cache_t<S> u_kj = A_j[k];
                    for (size_t i = k+1; i < n; ++i){
                        A_j[i] -= A_k[i] * u_kj;
                    }
                }
            }
            return true;
        }

        // x = A^-1 * b, into x, a state of the shape of b, for b an rhs-state, from the LU and piv that
        // lu_factor wrote. b is left as it is. x may be b, where the two are of the same type.
        template<typename T>
        static void lu_solve(state_type<value_type<T>>& x, const jacobian_matrix<value_type<T>>& LU, const pivots_type& piv, const rhs_type<value_type<T>>& b){
            using S = value_type<T>;
            const size_t n = rows(LU);
            const S* a = LU.data();

            // The substitutions below work on x in place, starting from b
            if (static_cast<const void*>(&x) != static_cast<const void*>(&b)){
                for (size_t i = 0; i < n; ++i){
                    x[i] = b[i];
                }
            }

            // P*b, with the swaps in the order of the elimination
            for (size_t k = 0; k + 1 < n; ++k){
                if (piv[k] != k){
                    std::swap(x[k], x[piv[k]]);
                }
            }

            // Forward substitution, L * y = P*b, subtracting one column of L at a time
            for (size_t k = 0; k < n; ++k){
                const S* L_k = a + k*n;
                const cache_t<S> y_k = x[k];
                for (size_t i = k+1; i < n; ++i){
                    x[i] -= L_k[i] * y_k;
                }
            }

            // Backward substitution, U * x = y, from the last column of U
            for (size_t k = n; k-- > 0;){
                const S* U_k = a + k*n;
                x[k] /= U_k[k];
                const cache_t<S> x_k = x[k];
                for (size_t i = 0; i < k; ++i){
                    x[i] -= U_k[i] * x_k;
                }
            }
        }

    };

private:

    // f(J(i, j), col[i]) down column j
    template<typename Prim, typename S, typename V>
    static void fill_column(Prim& f, jacobian_matrix<S>& J, size_t j, const V& col){
        const size_t n = rows(J);
        for (size_t i = 0; i < n; ++i){
            f(J(i, j), col[i]);
        }
    }

    // f(J(i, j), row[j]) along row i
    template<typename Prim, typename S, typename V>
    static void fill_row(Prim& f, jacobian_matrix<S>& J, size_t i, const V& row){
        const size_t n = rows(J);
        for (size_t j = 0; j < n; ++j){
            f(J(i, j), row[j]);
        }
    }

    // The number of rows (and columns), a compile time constant for a static size
    template<typename T>
    static size_t rows(const jacobian_matrix<value_type<T>>& A){
        if constexpr (N > 0){
            return N;
        } else {
            return A.shape(0);
        }
    }

};


template<typename StateGetter, typename RhsGetter, size_t N>
struct ArraySystemDescriptor{

    using state_dtor = ArrayStateDescriptor<StateGetter>;
    using rhs_dtor = ArrayStateDescriptor<RhsGetter>;

    template<typename S>
    using state_type = state_dtor::template state_type<S>;

    template<typename S>
    using rhs_type = rhs_dtor::template state_type<S>;

    template<typename T>
    using value_type = T;

    template<typename T>
    static T norm_sqr(const value_type<T>& s){
        return s*s;
    }

    // f(state_proto[i], states[i]..., rhs_proto[i], rhs_states[i]...) for each index i
    template<typename F, typename SP, typename RP, typename... Q, typename... R>
    static void mixed_for_each(F&& f, SP&& state_proto, RP&& rhs_proto, std::tuple<Q...> states, std::tuple<R...> rhs_states){
        std::apply([&](auto&... q){
            std::apply([&](auto&... r){
                for (size_t i = 0; i < state_proto.size(); i++){
                    f(state_proto[i], q[i]..., rhs_proto[i], r[i]...);
                }
            }, rhs_states);
        }, states);
    }

    // ----------- Override -----------
    template<typename To, typename From>
    static void resize_like(rhs_type<To>& dst, const state_type<From>& ref){}
    // --------------------------------

    using JD = JacobianDescriptor<N, ArraySystemDescriptor<StateGetter, RhsGetter, N>, ndspan::Layout::F>;

};

// ---------------- Application on arbitrary rank Tensors ------------------

namespace detail{

constexpr size_t getSize(const auto... shape){
    if constexpr (sizeof...(shape) == 0){
        return 0;
    } else {
        return (shape*...*1);
    }
}

template<ndspan::Layout LY, size_t... Shape>
struct TensorGetter{

    static constexpr size_t SIZE = getSize(Shape...);

    template<typename U>
    using type = ndspan::Array<U, ndspan::Allocation::Auto, LY, Shape...>;

    template<typename To, typename From>
    static void resize_like(type<To>& dst, const type<From>& ref){
        if constexpr (SIZE == 0){
            dst.resize(ref.shape(), ref.ndim());
        }
    }
};

} // namespace ode::contracts::detail

template<ndspan::Layout LY, size_t... Shape>
struct TensorDescriptor : ArraySystemDescriptor<detail::TensorGetter<LY, Shape...>, detail::TensorGetter<LY, Shape...>, detail::getSize(Shape...)> {

    static constexpr size_t SIZE = detail::getSize(Shape...);

    using Base = ArraySystemDescriptor<detail::TensorGetter<LY, Shape...>, detail::TensorGetter<LY, Shape...>, SIZE>;
    
    template<typename S>
    using rhs_type = typename Base::template rhs_type<S>;

    template<typename S>
    using state_type = typename Base::template state_type<S>;

    template<typename To, typename From>
    static void resize_like(rhs_type<To>& dst, const state_type<From>& ref){
        if constexpr (SIZE == 0){
            dst.resize(ref.shape(), ref.ndim());
        }
    }

}; // struct TensorDescriptor


// ---------------- Application on simple vectors ------------------

namespace detail{

template<size_t N>
struct VectorGetter{

    template<typename U>
    using type = std::array<U, N>;

    template<typename To, typename From>
    static void resize_like(type<To>& dst, const type<From>& ref){}
};

template<>
struct VectorGetter<0>{

    template<typename U>
    using type = std::vector<U>;

    template<typename To, typename From>
    static void resize_like(type<To>& dst, const type<From>& ref){
        dst.resize(ref.size());
    }
};


} // namespace ode::contracts::detail

template<size_t N>
struct VectorDescriptor : ArraySystemDescriptor<detail::VectorGetter<N>, detail::VectorGetter<N>, N> {

    using Base = ArraySystemDescriptor<detail::VectorGetter<N>, detail::VectorGetter<N>, N>;
    
    template<typename S>
    using rhs_type = typename Base::template rhs_type<S>;

    template<typename S>
    using state_type = typename Base::template state_type<S>;

    template<typename To, typename From>
    static void resize_like(rhs_type<To>& dst, const state_type<From>& ref){
        if constexpr (N == 0){
            dst.resize(ref.size());
        }
    }

}; // struct VectorDescriptor

} // namespace ode::contracts
