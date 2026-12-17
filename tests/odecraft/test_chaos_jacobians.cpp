// The derivatives of a variational system: the Jacobian of the main system, the Jacobian of the
// whole system, [[J, 0], [dJ/dq*dq, J]], and the variational right-hand side J*dq, by automatic
// differentiation, from the main system's own Jacobian, and by first and second order differences.
// Also the block structure of the variational state descriptor, VarSD.

#include <cmath>

#include "../support/odecraft_test.hpp" // IWYU pragma: keep

namespace odetest {
namespace {

using ode::contracts::VarSD;

/// @brief The nonlinear system as an ode system of its own, with its exact Jacobian, and J*v from it:
/// only dJ/dq*v is left to the differences of a FinDiffTrait.
template<typename T, typename SD>
struct CustomNonlinear : ode::OdeSystem<CustomNonlinear<T, SD>, T, SD> {
    explicit CustomNonlinear(real_state_t<T, SD> scale) : findiffs_(std::move(scale)) {}

    void rhs(rhs_t<T, SD>& out, const T& t, const state_t<T, SD>& q) const { Nonlinear::Rhs(out, t, q); }
    void jac(jacmat_t<T, SD>& J, const T& t, const state_t<T, SD>& q) const { Nonlinear::jacobian<SD, T>(J, t, q); }
    void JdotV(rhs_t<T, SD>& out, const T& t, const state_t<T, SD>& q, const state_t<T, SD>& v) const {
        auto J = make_jacmat<SD, T>(q);
        jac(J, t, q);
        SD::JD::linalg::dot(out, J, v);
    }
    void gradJdotV(jacmat_t<T, SD>& B, const T& t, const state_t<T, SD>& q, const state_t<T, SD>& v) const {
        findiffs_.gradJdotV([this, &t](rhs_t<T, SD>& out, const state_t<T, SD>& q_){ rhs(out, t, q_); }, nullptr, B, q, v);
    }

private:
    ode::sys::FinDiffTrait<T, SD> findiffs_;
};

template<typename SD, typename T>
var_state_t<SD, T> sample_point(){
    return make_var_state<SD, T>({0.7, -0.4}, {0.6, 0.8});
}

template<typename T>
T sample_time(){
    return T(0.3);
}

/// @brief A variational solver of a problem, or an ode system, at the sample point, its differences
/// with steps that follow the scale. Only its derivatives are looked at.
template<typename SD, typename T, typename Problem>
auto variational_solver_of(Problem problem, double scale = default_scale, double atol = 1e-8){
    const auto q = sample_point<SD, T>();
    const auto tol = uniform_tolerances<VarSD<SD>, T>(q, T(1e-8), T(atol));
    return ode::chaos::getVariationalSolver<tags::RK45, T, SD>(as_system<SD, T>(std::move(problem), q.main, T(scale)),
        sample_time<T>(), q, T(1), tol.rtol, tol.atol);
}

/// @brief The exact derivatives at q, the sample point by default.
template<typename SD, typename T>
struct Exact {
    jacmat_t<T, SD> J, B;
    rhs_t<T, SD> f, Jdq;

    explicit Exact(const var_state_t<SD, T>& q = sample_point<SD, T>()) : J(make_jacmat<SD, T>(q.main)), B(J), f(ode::rhs_like<T, SD>(q.main)), Jdq(f) {
        Nonlinear::jacobian<SD, T>(J, sample_time<T>(), q.main);
        Nonlinear::jacobian_derivative<SD, T>(B, q.main, q.variation);
        Nonlinear::Rhs(f, sample_time<T>(), q.main);
        SD::JD::linalg::dot(Jdq, J, q.variation);
    }
};

/// @brief The accuracy of a central difference, with steps of cbrt(epsilon): epsilon^(2/3).
template<typename T>
double first_difference_accuracy(){
    return 50 * std::pow(epsilon<T>(), 2.0/3);
}

/// @brief The accuracy of a mixed second difference, with steps of epsilon^(1/4): sqrt(epsilon).
template<typename T>
double second_difference_accuracy(){
    return 500 * std::sqrt(epsilon<T>());
}

/// @brief The Jacobian of the main system, the full Jacobian and the variational Rhs of a solver at
/// q, the sample point by default.
template<typename SD, typename T, typename Solver>
auto derivatives_of(const Solver& solver, const var_state_t<SD, T>& q = sample_point<SD, T>()){
    auto J_main = make_jacmat<SD, T>(q.main);
    solver.JacMain(J_main, sample_time<T>(), q.main);
    auto J_full = make_jacmat<VarSD<SD>, T>(q);
    solver.jac(J_full, sample_time<T>(), q);
    auto rhs = ode::rhs_like<T, VarSD<SD>>(q);
    solver.rhs(rhs, sample_time<T>(), q);
    return std::tuple{J_main, J_full, rhs};
}

template<typename Body>
void for_each_kind(Body&& body){
    for_each_type<AllKinds<2>>([&]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            body.template operator()<SD>();
        }
    });
}


/// @brief Every derivative of a variational solver at q, within tol of the exact ones.
template<typename SD, typename T, typename Solver>
void check_derivatives_at(const Solver& solver, const var_state_t<SD, T>& q, double tol){
    const Exact<SD, T> exact(q);
    const auto [J_main, J_full, rhs] = derivatives_of<SD, T>(solver, q);
    CHECK_THAT(max_matrix_error(J_main, exact.J, 2), IsAtMost(tol));
    CHECK_THAT(max_matrix_error(J_full[0], exact.J, 2), IsAtMost(tol));
    CHECK_THAT(max_matrix_error(J_full[1], exact.B, 2), IsAtMost(tol));
    CHECK_THAT(max_error<SD>(rhs.main, exact.f), IsAtMost(tol));
    CHECK_THAT(max_error<SD>(rhs.variation, exact.Jdq), IsAtMost(tol));
}


TEMPLATE_TEST_CASE("Autodiff gives every derivative of a variational system exactly", "[chaos][jacobian][autodiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    const double tol = 50 * epsilon<T>();
    for_each_kind([&]<typename SD>(){
        // At the point the solver was made at, then at another: the variational system makes the
        // duals of the variables once, and moves them to each point
        const auto other = make_var_state<SD, T>({-0.5, 0.3}, {0.8, -0.6});
        const auto check = [&](const auto& solver){
            check_derivatives_at<SD, T>(solver, sample_point<SD, T>(), tol);
            check_derivatives_at<SD, T>(solver, other, tol);
        };
        // A generic main system differentiates itself, by duals
        check(variational_solver_of<SD, T>(Nonlinear{}));
    });
}

TEMPLATE_TEST_CASE("A variational system uses the Jacobian its main system provides", "[chaos][jacobian]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_kind([]<typename SD>(){
        const Exact<SD, T> exact;
        // Only the derivative of J along dq is left to differences, of bound B_accuracy
        const auto check = [&](const auto& solver, double B_accuracy){
            const auto [J_main, J_full, rhs] = derivatives_of<SD, T>(solver);
            CHECK_THAT(max_matrix_error(J_main, exact.J, 2), IsAtMost(own_jacobian_rounding<T>()));
            CHECK_THAT(max_matrix_error(J_full[0], exact.J, 2), IsAtMost(own_jacobian_rounding<T>()));
            CHECK_THAT(max_error<SD>(rhs.variation, exact.Jdq), IsAtMost(10 * epsilon<T>()));
            CHECK_THAT(max_matrix_error(J_full[1], exact.B, 2), IsAtMost(B_accuracy));
        };
        // A stiff system differences its Jacobian along dq, a first difference
        SECTION("an exact one"){
            check(variational_solver_of<SD, T>(NonlinearWithJac<T, SD>{}), first_difference_accuracy<T>());
        }
        SECTION("a nullable one that is set"){
            check(variational_solver_of<SD, T>(nullable_nonlinear<T, SD>(true)), first_difference_accuracy<T>());
        }
        // and a system of its own that defines no gradJdotV leaves it to second differences of its Rhs
        SECTION("the one of a system of its own"){
            using Sys = CustomNonlinear<T, SD>;
            check(variational_solver_of<SD, T>(Sys(uniform_like<SD, T>(sample_point<SD, T>().main, T(default_scale)))), second_difference_accuracy<T>());
        }
    });
}

TEMPLATE_TEST_CASE("Variational Jacobians by explicit steps converge at second order in them", "[chaos][jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    constexpr bool single = std::is_same_v<T, float>;
    const double dq = single ? 0.2 : 1e-2;
    const double shrink = single ? 2 : 10;
    for_each_kind([&]<typename SD>(){
        // The explicit step means differences of the whole system, whatever the main one provides
        const auto solver = variational_solver_of<SD, T>(Nonlinear{});
        const Exact<SD, T> exact;
        const auto q = sample_point<SD, T>();
        const auto errors_at = [&](double step){
            // The steps are a state, in the units of q: a displacement of each half
            const var_state_t<SD, T> dq_full{.main = uniform_like<SD, T>(q.main, T(step)), .variation = uniform_like<SD, T>(q.main, T(step))};
            auto J = make_jacmat<VarSD<SD>, T>(q);
            solver.jac(J, sample_time<T>(), q, dq_full);
            return std::pair{max_matrix_error(J[0], exact.J, 2).value, max_matrix_error(J[1], exact.B, 2).value};
        };
        const auto [main_coarse, block_coarse] = errors_at(dq);
        const auto [main_fine, block_fine] = errors_at(dq / shrink);
        CAPTURE(main_coarse, main_fine, block_coarse, block_fine);
        CHECK(main_coarse < 0.1 * dq);
        CHECK(std::abs(std::log(main_coarse / main_fine) / std::log(shrink) - 2) < 0.25);
        CHECK(std::abs(std::log(block_coarse / block_fine) / std::log(shrink) - 2) < 0.25);
    });
}

TEMPLATE_TEST_CASE("The main system of a variational solver is reached on its own", "[chaos][jacobian]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    const Exact<SD, T> exact;
    const auto q = sample_point<SD, T>();

    const auto solver = variational_solver_of<SD, T>(NonlinearWithJac<T, SD>{});
    auto f = ode::rhs_like<T, SD>(q.main);
    solver.RhsMain(f, sample_time<T>(), q.main);
    CHECK(same_state<SD>(f, exact.f));

    // and through the virtual interface of a chaotic solver
    const auto tol = uniform_tolerances<VarSD<SD>, T>(q, T(1e-8));
    auto boxed = ode::chaos::make_variational_solver<tags::RK45, T, SD>(as_system<SD, T>(NonlinearWithJac<T, SD>{}, q.main),
        sample_time<T>(), q, T(1), tol.rtol, tol.atol);
    auto J = make_jacmat<SD, T>(q.main);
    boxed->get_jac_main(J, sample_time<T>(), q.main);
    CHECK_THAT(max_matrix_error(J, exact.J, 2), IsAtMost(own_jacobian_rounding<T>()));
    boxed->get_rhs_main(f, sample_time<T>(), q.main);
    CHECK(same_state<SD>(f, exact.f));
}

TEMPLATE_TEST_CASE("The differences of a variational system need no absolute tolerance", "[chaos][jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    // Their steps follow the scale of the main system, which is positive
    const double no_atol = 0;
    CHECK_NOTHROW(variational_solver_of<SD, T>(PlainNonlinear<T, SD>{}, default_scale, no_atol));
    CHECK_NOTHROW(variational_solver_of<SD, T>(nullable_nonlinear<T, SD>(false), default_scale, no_atol));
    CHECK_NOTHROW(variational_solver_of<SD, T>(Nonlinear{}, default_scale, no_atol));
    CHECK_NOTHROW(variational_solver_of<SD, T>(NonlinearWithJac<T, SD>{}, default_scale, no_atol));
}


// Differences with steps of their own choosing, from the tolerances

TEMPLATE_TEST_CASE("Without a Jacobian or autodiff a variational system is differenced", "[chaos][jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_kind([]<typename SD>(){
        const Exact<SD, T> exact;
        const auto check = [&](const auto& solver){
            const auto [J_main, J_full, rhs] = derivatives_of<SD, T>(solver);
            CHECK_THAT(max_matrix_error(J_main, exact.J, 2), IsAtMost(first_difference_accuracy<T>()));
            CHECK_THAT(max_matrix_error(J_full[0], exact.J, 2), IsAtMost(first_difference_accuracy<T>()));
            CHECK_THAT(max_matrix_error(J_full[1], exact.B, 2), IsAtMost(second_difference_accuracy<T>()));
            CHECK_THAT(max_error<SD>(rhs.variation, exact.Jdq), IsAtMost(first_difference_accuracy<T>()));
            CHECK(same_state<SD>(rhs.main, exact.f));
        };
        SECTION("when it provides nothing"){
            using Sys = system_t<SD, T, PlainNonlinear<T, SD>>;
            STATIC_REQUIRE(has_findiff_jac<Sys>);
            check(variational_solver_of<SD, T>(PlainNonlinear<T, SD>{}));
        }
        SECTION("when its nullable Jacobian is null"){
            check(variational_solver_of<SD, T>(nullable_nonlinear<T, SD>(false)));
        }
    });
}

TEMPLATE_TEST_CASE("The differences of a variational system follow the scale of its main system", "[chaos][jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    const Exact<SD, T> exact;
    // The parts the variational system differences itself: J*dq, and dJ/dq*dq
    const auto [J_small, full_small, rhs_small] = derivatives_of<SD, T>(variational_solver_of<SD, T>(PlainNonlinear<T, SD>{}, 1e-8));
    const auto [J_large, full_large, rhs_large] = derivatives_of<SD, T>(variational_solver_of<SD, T>(PlainNonlinear<T, SD>{}, 10));
    // A scale above |q| sets the steps, and with them the results, which stay accurate
    CHECK(max_error<SD>(rhs_small.variation, rhs_large.variation).value > 0);
    CHECK(max_matrix_error(full_small[1], full_large[1], 2).value > 0);
    CHECK_THAT(max_error<SD>(rhs_large.variation, exact.Jdq), IsAtMost(10 * first_difference_accuracy<T>()));
    CHECK_THAT(max_matrix_error(full_large[1], exact.B, 2), IsAtMost(10 * second_difference_accuracy<T>()));
}


TEMPLATE_TEST_CASE("The variational descriptors work on both halves of their states", "[chaos][contracts]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_kind([]<typename SD>(){
        using V = VarSD<SD>;
        using VT = typename V::state_dtor;
        auto a = make_var_state<SD, T>({1, 2}, {3, 4});
        const auto b = make_var_state<SD, T>({10, 20}, {30, 40});

        ode::for_each<VT>([](T& a_i, const T& b_i){ a_i += b_i; }, a, b);
        CHECK(same_state<V>(a, make_var_state<SD, T>({11, 22}, {33, 44})));

        auto c = a;
        ode::mixed_for_each<V>([](T& c_i, const T& b_i, const T& f_i){ c_i = b_i + f_i; },
            std::forward_as_tuple(c, b), std::forward_as_tuple(make_var_rhs<SD, T>({1, 2}, {3, 4})));
        CHECK(same_state<V>(c, make_var_state<SD, T>({11, 22}, {33, 44})));
        CHECK(ode::all_true<VT>([](const T& x){ return x > 10; }, a));
        CHECK_FALSE(ode::all_true<VT>([](const T& x){ return x > 30; }, a));
        CHECK(size_of<V>(a) == 4);
        CHECK(to_double(V::template norm_sqr<T>(T(-2))) == 4);

        var_state_t<SD, T> resized{};
        VT::resize_like(resized, a);
        CHECK(size_of<V>(resized) == 4);

        // and the rhs at a state, (f, J*delta_q), takes its shape from it
        var_rhs_t<SD, T> f{};
        V::resize_like(f, a);
        CHECK(size_of<V>(f) == 4);

        std::ostringstream out;
        VT::console(out, a);
        CHECK(out.str() == "11 22\n33 44");
    });
}

TEMPLATE_TEST_CASE("The variational Jacobian descriptor solves with its block lower triangular matrices", "[chaos][contracts][linalg]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    const double tol = 100 * epsilon<T>();
    for_each_kind([&]<typename SD>(){
        using JD = typename VarSD<SD>::JD;
        // [[A, 0], [C, A]] with A = [[2, 1], [1, 3]] and C = [[1, 0], [2, 1]]
        const auto like = make_var_state<SD, T>({0, 0}, {0, 0});
        auto M = make_jacmat<VarSD<SD>, T>(like);
        M[0](0, 0) = 2; M[0](0, 1) = 1; M[0](1, 0) = 1; M[0](1, 1) = 3;
        M[1](0, 0) = 1; M[1](0, 1) = 0; M[1](1, 0) = 2; M[1](1, 1) = 1;
        // It solves for states: x, and b = M x = (A x.main, C x.main + A x.variation) = ((1, -2), (1 + 4.5, 1 + 3.5))
        const auto x = make_var_state<SD, T>({1, -1}, {2, 0.5});
        auto b = make_var_rhs<SD, T>({1, -2}, {5.5, 4.5});

        SECTION("dot and dot_add multiply a state with M"){
            auto out = make_var_rhs<SD, T>({0, 0}, {0, 0});
            JD::linalg::dot(out, M, x);
            CHECK_THAT(max_error<VarSD<SD>>(out, b), IsAtMost(tol));
            JD::linalg::dot_add(out, T(2), M, x);
            CHECK_THAT(max_error<VarSD<SD>>(out, make_var_rhs<SD, T>({3, -6}, {16.5, 13.5})), IsAtMost(tol));
        }
        SECTION("lu_solve inverts M"){
            typename JD::linalg::pivots_type piv{};
            auto LU = M;
            REQUIRE(JD::linalg::lu_factor(LU, piv));
            auto solved = like;
            auto rhs = b;
            JD::linalg::lu_solve(solved, LU, piv, rhs);
            CHECK_THAT(max_error<VarSD<SD>>(solved, x), IsAtMost(tol));
            if constexpr (!is_split<SD>){
                JD::linalg::lu_solve(b, LU, piv, b);   // in place
                CHECK_THAT(max_error<VarSD<SD>>(b, x), IsAtMost(tol));
            }
        }
        SECTION("identity_minus puts the identity on the diagonal blocks only"){
            auto I_cM = M;
            JD::linalg::identity_minus(I_cM, T(2), M);
            CHECK_THAT(abs_error(I_cM[0](0, 0), T(-3)), IsAtMost(tol));
            CHECK_THAT(abs_error(I_cM[0](0, 1), T(-2)), IsAtMost(tol));
            CHECK_THAT(abs_error(I_cM[1](1, 0), T(-4)), IsAtMost(tol));
            CHECK_THAT(abs_error(I_cM[1](0, 0), T(-2)), IsAtMost(tol));
        }
        SECTION("scale, for_each and all_true act on both blocks"){
            auto S = M;
            JD::scale(S, T(-1), M);
            CHECK(ode::all_true<JD>([](const T& v){ return v <= 0; }, S));
            CHECK_FALSE(ode::all_true<JD>([](const T& v){ return v < 0; }, S));
            ode::for_each<JD>([](T& s, const T& m){ s = m + 1; }, S, M);
            CHECK(ode::all_true<JD>([](const T& s, const T& m){ return s == m + 1; }, S, M));
        }
        SECTION("a singular diagonal block makes it singular"){
            auto S = M;
            S[0](1, 0) = 2; S[0](1, 1) = 1;   // A = [[2, 1], [2, 1]]
            typename JD::linalg::pivots_type piv{};
            CHECK_FALSE(JD::linalg::lu_factor(S, piv));
        }
    });
}

} // namespace
} // namespace odetest
