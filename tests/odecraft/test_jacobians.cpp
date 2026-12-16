// Every way a solver computes the Jacobian of its system: by automatic differentiation, from the
// system's own Jacobian, from a Jacobian that may be null, and by central differences, with steps
// chosen from the system's scale or given explicitly.

#include "../support/odecraft_test.hpp" // IWYU pragma: keep

#include <cmath>
#include <initializer_list>
#include <limits>

namespace odetest {
namespace {

using ode::SolverPolicy;

template<typename SD, typename T>
state_t<T, SD> sample_point(){
    return make_state<SD, T>({0.7, -0.4});
}

template<typename T>
T sample_time(){
    return T(0.3);
}

/// @brief A solver of `problem` at the sample point, whose Jacobian is what the tests look at: the
/// problem is made a system by as_system, with scale in every coordinate.
template<typename SD, typename T, typename Problem>
auto solver_of(Problem problem, double scale = default_scale){
    const auto q = sample_point<SD, T>();
    return ode::getSolver<SD, SolverPolicy::Static>(tags::RK45{}, as_system<SD, T>(std::move(problem), q, T(scale)), sample_time<T>(), q,
        uniform_like<SD, T>(q, T(1e-8)), uniform_like<SD, T>(q, T(1e-8)));
}

template<typename SD, typename T>
jacmat_t<T, SD> exact_jacobian(){
    auto J = make_jacmat<SD, T>(sample_point<SD, T>());
    Nonlinear::jacobian<SD, T>(J, sample_time<T>(), sample_point<SD, T>());
    return J;
}

/// @brief The steps that a system with scale in every coordinate chooses at the sample point.
template<typename SD, typename T>
state_t<T, SD> steps_of(double scale){
    const auto q = sample_point<SD, T>();
    auto dq = q;
    ode::fill_findiff_steps<T, SD>(dq, q, uniform_like<SD, T>(q, T(scale)));
    return dq;
}

/// @brief The accuracy of a central difference with steps of cbrt(epsilon), where its truncation
/// and its roundoff over the step meet: epsilon^(2/3).
template<typename T>
double difference_accuracy(){
    return 50 * std::pow(epsilon<T>(), 2.0/3);
}


TEMPLATE_TEST_CASE("An autodiff Jacobian is exact to rounding", "[jacobian][autodiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const auto solver = solver_of<SD, T>(Nonlinear{});
            STATIC_REQUIRE(has_autodiff_jac<system_of<decltype(solver)>>);

            auto J = make_jacmat<SD, T>(sample_point<SD, T>());
            solver.jac(J, sample_time<T>(), sample_point<SD, T>());
            CHECK_THAT(max_matrix_error(J, exact_jacobian<SD, T>(), 2), IsAtMost(20 * epsilon<T>()));
        }
    });
}

TEMPLATE_TEST_CASE("An autodiff Jacobian follows the point it is asked at", "[jacobian][autodiff]", ODECRAFT_TEST_SCALARS){
    // The solver makes the duals of the variables once, at its initial state, and moves them to each point
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const auto solver = solver_of<SD, T>(Nonlinear{});
            const auto q0 = sample_point<SD, T>();
            const auto q1 = make_state<SD, T>({-0.5, 0.3});
            auto J = make_jacmat<SD, T>(q0), J_exact = J;
            for (const auto* q : {&q1, &q0, &q1}){
                solver.jac(J, sample_time<T>(), *q);
                Nonlinear::jacobian<SD, T>(J_exact, sample_time<T>(), *q);
                CHECK_THAT(max_matrix_error(J, J_exact, 2), IsAtMost(20 * epsilon<T>()));
            }
        }
    });
}

TEMPLATE_TEST_CASE("An explicit Jacobian is the one the system provides", "[jacobian]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const auto solver = solver_of<SD, T>(NonlinearWithJac<T, SD>{});
            STATIC_REQUIRE((has_user_jac<system_of<decltype(solver)>> && !system_of<decltype(solver)>::hasNullableJac));

            auto J = make_jacmat<SD, T>(sample_point<SD, T>());
            solver.jac(J, sample_time<T>(), sample_point<SD, T>());
            CHECK_THAT(max_matrix_error(J, exact_jacobian<SD, T>(), 2), IsAtMost(own_jacobian_rounding<T>()));
        }
    });
}

TEMPLATE_TEST_CASE("A nullable Jacobian is used when it is set", "[jacobian][nullable]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const auto solver = solver_of<SD, T>(nullable_nonlinear<T, SD>(true));
            STATIC_REQUIRE(system_of<decltype(solver)>::hasNullableJac);

            auto J = make_jacmat<SD, T>(sample_point<SD, T>());
            solver.jac(J, sample_time<T>(), sample_point<SD, T>());
            CHECK_THAT(max_matrix_error(J, exact_jacobian<SD, T>(), 2), IsAtMost(own_jacobian_rounding<T>()));
        }
    });
}

TEMPLATE_TEST_CASE("An explicit step gives central differences of second order in it", "[jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    // Steps where truncation, O(dq^2), dominates the roundoff of T
    constexpr bool single = std::is_same_v<T, float>;
    const double dq = single ? 0.2 : 1e-2;
    const double shrink = single ? 2 : 10;

    for_each_type<AllKinds<2>>([&]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            // The explicit step always means differences, even for a system autodiff would apply to
            const auto solver = solver_of<SD, T>(Nonlinear{});
            const auto q = sample_point<SD, T>();
            const auto error_at = [&](double step){
                auto J = make_jacmat<SD, T>(q);
                solver.jac(J, sample_time<T>(), q, uniform_like<SD, T>(q, T(step)));

                auto J_approx = J;
                solver.jac_approx(J_approx, sample_time<T>(), q, uniform_like<SD, T>(q, T(step)));
                CHECK(max_matrix_error(J, J_approx, 2).value == 0);
                return max_matrix_error(J, exact_jacobian<SD, T>(), 2).value;
            };

            const double coarse = error_at(dq);
            const double fine = error_at(dq / shrink);
            CAPTURE(coarse, fine);
            CHECK(coarse < 0.1 * dq);
            CHECK(std::abs(std::log(coarse / fine) / std::log(shrink) - 2) < 0.2);
        }
    });
}

TEMPLATE_TEST_CASE("The virtual interface computes the same Jacobians", "[jacobian][virtual]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    const auto q = sample_point<SD, T>();
    const auto tol = uniform_tolerances<SD, T>(q, T(1e-8));
    ode::BoxedSolver<T, SD, ode::UtilPolicy::Virtual> solver = ode::make_vsolver<SD>(tags::RK45{}, as_system<SD, T>(Nonlinear{}, q), sample_time<T>(), q, tol.rtol, tol.atol);

    auto J = make_jacmat<SD, T>(q);
    solver->get_jac(J, sample_time<T>(), q);
    CHECK_THAT(max_matrix_error(J, exact_jacobian<SD, T>(), 2), IsAtMost(20 * epsilon<T>()));

    auto J_explicit = J, J_reference = J;
    const auto dq = uniform_like<SD, T>(q, T(1e-2));
    solver->get_jac(J_explicit, sample_time<T>(), q, dq);
    solver_of<SD, T>(Nonlinear{}).jac(J_reference, sample_time<T>(), q, dq);
    CHECK(max_matrix_error(J_explicit, J_reference, 2).value == 0);
}

TEMPLATE_TEST_CASE("The free finite-difference functions difference any function", "[jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const T t = sample_time<T>();
            const auto q = sample_point<SD, T>();
            const auto f = [&t](rhs_t<T, SD>& out, const state_t<T, SD>& x){ Nonlinear::Rhs(out, t, x); };
            auto y = q;
            auto ydot1 = ode::rhs_like<T, SD>(q), ydot2 = ydot1;
            auto J = make_jacmat<SD, T>(q);

            ode::jac_approx<T, SD>(f, J, y, ydot1, ydot2, q, uniform_like<SD, T>(q, T(1e-3)));
            CHECK_THAT(max_matrix_error(J, exact_jacobian<SD, T>(), 2), IsAtMost(std::is_same_v<T, float> ? 1e-2 : 1e-6));
            CHECK(same_state<SD>(y, q));   // the point it differences around is restored
        }
    });
}


// Differences with steps of their own choosing, from scale

TEMPLATE_TEST_CASE("A null nullable Jacobian falls back to differences", "[jacobian][nullable][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const auto solver = solver_of<SD, T>(nullable_nonlinear<T, SD>(false));
            auto J = make_jacmat<SD, T>(sample_point<SD, T>());
            solver.jac(J, sample_time<T>(), sample_point<SD, T>());
            CHECK_THAT(max_matrix_error(J, exact_jacobian<SD, T>(), 2), IsAtMost(difference_accuracy<T>()));

            auto J_approx = J;
            solver.jac_approx(J_approx, sample_time<T>(), sample_point<SD, T>(), steps_of<SD, T>(default_scale));
            CHECK(max_matrix_error(J, J_approx, 2).value == 0);
        }
    });
}

TEMPLATE_TEST_CASE("Without a Jacobian or autodiff the system is differenced with steps that follow scale", "[jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const auto q = sample_point<SD, T>();
            const auto jacobian_with_scale = [&](double scale){
                const auto solver = solver_of<SD, T>(PlainNonlinear<T, SD>{}, scale);
                STATIC_REQUIRE(has_findiff_jac<system_of<decltype(solver)>>);
                auto J = make_jacmat<SD, T>(q);
                solver.jac(J, sample_time<T>(), q);
                auto J_approx = J;
                solver.jac_approx(J_approx, sample_time<T>(), q, steps_of<SD, T>(scale));
                CHECK(max_matrix_error(J, J_approx, 2).value == 0);
                return J;
            };

            // The step is cbrt(epsilon) * max(scale, |q|): below |q| the scale does not matter
            const auto J_small_scale = jacobian_with_scale(1e-8);
            CHECK_THAT(max_matrix_error(J_small_scale, exact_jacobian<SD, T>(), 2), IsAtMost(difference_accuracy<T>()));
            CHECK(max_matrix_error(J_small_scale, jacobian_with_scale(1e-6), 2).value == 0);

            // Above it, the step and with it the result follow the scale
            const auto J_large_scale = jacobian_with_scale(10);
            CHECK(max_matrix_error(J_small_scale, J_large_scale, 2).value > 0);
            CHECK_THAT(max_matrix_error(J_large_scale, exact_jacobian<SD, T>(), 2), IsAtMost(10 * difference_accuracy<T>()));
        }
    });
}

TEMPLATE_TEST_CASE("The free step function follows the scale it is given", "[jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const T t = sample_time<T>();
            const auto q = sample_point<SD, T>(); // (0.7, -0.4)
            const T eps_cbrt = ode::eps_cbrt<T>();
            const auto steps_with = [&q](std::initializer_list<T> scale){
                auto dq = q;
                ode::fill_findiff_steps<T, SD>(dq, q, make_state<SD, T>(scale));
                return dq;
            };

            // cbrt(epsilon) * max(scale_i, |q_i|): |q_i| above scale_i, and scale_i above |q_i|
            const T dq_0 = eps_cbrt*T(0.7), dq_1 = eps_cbrt*T(0.4), dq_1_scale = eps_cbrt*T(10);
            const auto dq = steps_with({T(1e-8), T(1e-8)});
            CHECK_THAT(max_error<SD>(dq, make_state<SD, T>({dq_0, dq_1})), IsAtMost(epsilon<T>()));
            CHECK_THAT(max_error<SD>(steps_with({T(1e-8), T(10)}), make_state<SD, T>({dq_0, dq_1_scale})), IsAtMost(epsilon<T>()));

            // and jac_approx with them differences to the accuracy those steps allow
            const auto f = [&t](rhs_t<T, SD>& out, const state_t<T, SD>& x){ Nonlinear::Rhs(out, t, x); };
            auto y = q;
            auto ydot1 = ode::rhs_like<T, SD>(q), ydot2 = ydot1;
            auto J = make_jacmat<SD, T>(q);
            ode::jac_approx<T, SD>(f, J, y, ydot1, ydot2, q, dq);
            CHECK_THAT(max_matrix_error(J, exact_jacobian<SD, T>(), 2), IsAtMost(difference_accuracy<T>()));
            CHECK(same_state<SD>(y, q));
        }
    });
}

TEMPLATE_TEST_CASE("The step along a direction follows the scale of each element", "[jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const T t = sample_time<T>();
            const T c = ode::eps_cbrt<T>();
            const auto q = sample_point<SD, T>(); // (0.7, -0.4)
            // Elements of very different sizes, the second below its |q| and the first above it
            const auto scale = make_state<SD, T>({1e6, 0.1});
            const auto step_along = [&](std::initializer_list<T> v){
                return ode::directional_step<T, SD>(c, q, make_state<SD, T>(v), scale);
            };

            // Along an axis, the step of jac_approx along it, whatever the size of the other: c of
            // max(scale_j, |q_j|). Along a longer v the step is shorter, and h*v the same
            CHECK_THAT(rel_error(step_along({0, 1}), T(c*T(0.4))), IsAtMost(8 * epsilon<T>()));
            CHECK_THAT(rel_error(step_along({0, 2}), T(c*T(0.2))), IsAtMost(8 * epsilon<T>()));
            CHECK_THAT(rel_error(step_along({1, 0}), T(c*T(1e6))), IsAtMost(8 * epsilon<T>()));
            CHECK(step_along({0, 0}) == T(0));

            // and J*v along the second element is a central difference as accurate as a column of
            // jac_approx, the first element's size notwithstanding
            const auto f = [&t](rhs_t<T, SD>& out, const state_t<T, SD>& x){ Nonlinear::Rhs(out, t, x); };
            const auto v = make_state<SD, T>({0, 1});
            auto y = q;
            auto Jv = ode::rhs_like<T, SD>(q), ydot = Jv, exact_Jv = Jv;
            ode::jvp_approx<T, SD>(f, Jv, y, ydot, q, v, scale);
            SD::JD::linalg::dot(exact_Jv, exact_jacobian<SD, T>(), v);
            CHECK_THAT(max_error<SD>(Jv, exact_Jv), IsAtMost(difference_accuracy<T>()));
        }
    });
}

TEMPLATE_TEST_CASE("The derivative of a Jacobian along a direction differences the Jacobian", "[jacobian][findiff]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<AllKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const T t = sample_time<T>();
            const auto q = sample_point<SD, T>();
            const auto scale = uniform_like<SD, T>(q, T(default_scale));
            const auto jac = [&t](jacmat_t<T, SD>& J, const state_t<T, SD>& x){ Nonlinear::jacobian<SD, T>(J, t, x); };
            auto y = q;
            auto B = make_jacmat<SD, T>(q), J = B, exact = B;

            // dJ/dq*v, a first difference of the Jacobian along v
            const auto v = make_state<SD, T>({0.6, 0.8});
            ode::grad_jvp_approx_by_jac<T, SD>(jac, B, y, J, q, v, scale);
            Nonlinear::jacobian_derivative<SD, T>(exact, q, v);
            CHECK_THAT(max_matrix_error(B, exact, 2), IsAtMost(difference_accuracy<T>()));

            // and zero along no direction, with no call of the Jacobian
            size_t calls = 0;
            ode::grad_jvp_approx_by_jac<T, SD>([&](jacmat_t<T, SD>& J_, const state_t<T, SD>& x){ ++calls; jac(J_, x); },
                B, y, J, q, make_state<SD, T>({0, 0}), scale);
            CHECK(calls == 0);
            CHECK(ode::all_true<typename SD::JD>([](const T& b){ return b == 0; }, B));
        }
    });
}

} // namespace
} // namespace odetest
