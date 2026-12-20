// The limits on the step size, min_step and max_step, which mean the same for every stepper: the
// first step is clamped to them, max_step only caps the steps, and an adaptive stepper that cannot
// meet its tolerances at the smallest step allowed stops with MinStep. A step that misses the
// tolerances is never accepted.

#include "../support/odecraft_test.hpp" // IWYU pragma: keep

namespace odetest {
namespace {

using ode::StepperStatus;
using SD = StaticSize<2>;

using AdaptiveSteppers = std::tuple<tags::RK23, tags::RK45, tags::DOP853, tags::BDF>;

/// @brief The limits on the steps of a solver, and its first step: 0 for none, and for an automatic one.
template<typename T>
struct Steps {
    T min = 0;
    T max = 0;
    T first = 0;
};

template<typename Stepper, typename T, typename Problem>
auto limited_solver(Problem problem, const state_t<T, SD>& q0, const T& tol, const Steps<T>& steps, int dir = 1){
    const auto tols = uniform_tolerances<SD, T>(q0, tol);
    return ode::getSolver<Stepper, T, SD>(as_system<SD, T>(std::move(problem), q0), T(0), q0, tols.rtol, tols.atol, steps.min, steps.max, steps.first, dir);
}

/// @brief Runs body.template operator()<Stepper>() for every stepper of the tuple, each in a section.
template<typename Steppers, typename Body>
void for_each_stepper(Body&& body){
    for_each_type<Steppers>([&]<typename Stepper>(){
        DYNAMIC_SECTION(Stepper::name){
            body.template operator()<Stepper>();
        }
    });
}

/// @brief q = (sin t, -sin t) up to t_cliff, where q' starts to oscillate wildly, between +-1e6, so
/// that no step of an ordinary size meets its tolerances beyond it.
struct Cliff {
    double t_cliff;

    void Rhs(auto& out, const auto& t, const auto& q) const {
        const double time = to_double(t);
        const double f = time <= t_cliff ? std::cos(time) : 1e6 * std::sin(1e4 * time);
        out[0] = q[0]*0 + f;
        out[1] = q[1]*0 - f;
    }

    template<typename T>
    static state_t<T, SD> at(const T& t){
        const T s = sin(t);
        return make_state<SD, T>({s, T(-s)});
    }
};

/// @brief q' jumps from 0 to `slope` right after t = 0. Whatever the step, the stages disagree by
/// `slope`, so the error is proportional to the step and never meets the tolerances if slope is large.
struct Jump {
    double slope;

    void Rhs(auto& out, const auto& t, const auto& q) const {
        const double f = to_double(t) > 0 ? slope : 0.0;
        out[0] = q[0]*0 + f;
        out[1] = q[1]*0 - f;
    }
};

/// @brief The oscillator at w radians per unit of time, as q = (x, x'/w).
struct FastOscillator {
    double w;

    void Rhs(auto& out, const auto& /*t*/, const auto& q) const {
        out[0] = q[1] * w;
        out[1] = q[0] * (-w);
    }
};

/// @brief q' = -10*(q - cos t) - sin t, so that q = cos t, with a Jacobian given as zero. Newton's
/// iterations then converge only for a step below about 0.12.
template<typename T>
struct WrongJacobian {
    void Rhs(rhs_t<T, SD>& out, const T& t, const state_t<T, SD>& q) const {
        const T c = cos(t);
        const T s = sin(t);
        out[0] = -10*(q[0] - c) - s;
        out[1] = -10*(q[1] - c) - s;
    }
    void Jac(jacmat_t<T, SD>& J, const T& /*t*/, const state_t<T, SD>& /*q*/) const {
        for (size_t i = 0; i < 2; i++){
            for (size_t j = 0; j < 2; j++){
                J(i, j) = 0;
            }
        }
    }
};

/// @brief The size of the last step, and how far it may be from what the stepper used: t is rounded.
template<typename T, typename Solver>
double last_step(const Solver& solver){
    return to_double(T(abs(T(solver.t_new() - solver.t_old()))));
}

template<typename T, typename Solver>
double rounding(const Solver& solver){
    return 4 * epsilon<T>() * (1 + std::abs(to_double(solver.t_new())));
}

/// @brief The dense output of the last step meets both of its ends, and follows `exact` in between.
template<typename T, typename Solver, typename Exact>
void check_dense_output(const Solver& solver, const Exact& exact, double tolerance){
    const T t_old = solver.t_old();
    const T h = solver.t_new() - t_old;
    const auto dense = solver.light_interp();
    auto out = solver.vector_new();
    // Not at the ends themselves, where it returns the states without interpolating. The
    // derivatives are at most about 1, so it has moved by no more than the distance from the end.
    const T gap = h * T(1e-5);
    const double at_ends = 2 * to_double(T(abs(gap))) + 2000 * epsilon<T>();
    dense(out, T(t_old + gap));
    CHECK_THAT(max_error<SD>(out, solver.vector_old()), IsAtMost(at_ends));
    dense(out, T(solver.t_new() - gap));
    CHECK_THAT(max_error<SD>(out, solver.vector_new()), IsAtMost(at_ends));
    for (int i = 1; i < 8; i++){
        const T t = t_old + h * i / 8;
        CAPTURE(i);
        dense(out, t);
        CHECK_THAT(max_error<SD>(out, exact(t)), IsAtMost(tolerance));
    }
}

/// @brief Stopped by the minimum step, with its states collapsed onto the last accepted one.
template<typename T, typename Solver>
void check_stopped_at(const Solver& solver, const T& t, const state_t<T, SD>& q){
    CHECK(solver.status() == StepperStatus::MinStep);
    CHECK_FALSE(solver.is_running());
    CHECK(solver.t() == t);
    CHECK(solver.t_new() == t);
    CHECK(solver.t_old() == t);
    CHECK(same_state<SD>(solver.vector_new(), q));
    CHECK(same_state<SD>(solver.vector_old(), q));
}


TEMPLATE_TEST_CASE("The first step is clamped to the limits", "[step-limits]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_stepper<AllSteppers>([]<typename Stepper>(){
        const auto q0 = Oscillator::at<SD>(T(0));
        const T lo = T(0.01);
        const T hi = T(0.02);
        const auto first = [&](const Steps<T>& steps, const T& tol){
            return T(limited_solver<Stepper>(Oscillator{}, q0, tol, steps).stepsize());
        };
        CHECK(first({.min = lo, .max = hi, .first = T(3)}, T(1e-3)) == hi);
        CHECK(first({.min = lo, .max = hi, .first = T(1e-4)}, T(1e-3)) == lo);
        CHECK(first({.min = lo, .max = hi, .first = T(0.015)}, T(1e-3)) == T(0.015));
        if constexpr (!is_fixed_step<Stepper>){ // automatic
            CHECK(first({.max = T(1e-5)}, T(1e-3)) == T(1e-5));
            CHECK(first({.min = T(10)}, T(1e-3)) == T(10));
        }

        auto solver = limited_solver<Stepper>(Oscillator{}, q0, T(1e-3), {.min = lo, .max = hi, .first = T(0.015)});
        REQUIRE(solver.SetICs(T(0), q0, T(3)));
        CHECK(solver.stepsize() == hi);
        REQUIRE(solver.SetICs(T(0), q0, T(1e-4)));
        CHECK(solver.stepsize() == lo);
        CHECK(solver.min_step() == lo);
        CHECK(solver.max_step() == hi);
    });
}

TEMPLATE_TEST_CASE("No step is above max_step, which never stops the solver", "[step-limits][interpolation]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_stepper<AllSteppers>([]<typename Stepper>(){
        for (int dir : {1, -1}){
            for (const T& first : {T(0), T(3)}){ // automatic, and far above the limit
                if (is_fixed_step<Stepper> && first == 0){
                    continue;
                }
                CAPTURE(dir, first);
                const T max_step = T(0.01);
                auto solver = limited_solver<Stepper>(Oscillator{}, Oscillator::at<SD>(T(0)), T(1e-2), {.max = max_step, .first = first}, dir);
                for (int i = 0; i < 60; i++){
                    REQUIRE(solver.advance());
                    CAPTURE(i);
                    CHECK(last_step<T>(solver) <= to_double(max_step) + rounding<T>(solver));
                    CHECK(solver.stepsize() <= max_step);
                    // q'' = -q: Euler and BDF at order 1 are off by up to t*h/2
                    check_dense_output<T>(solver, [](const T& t){ return Oscillator::at<SD>(t); }, 5e-3);
                }
                CHECK(solver.stepsize() == max_step);
                CHECK(solver.is_running());
            }
        }
    });
}

TEMPLATE_TEST_CASE("No step is below min_step", "[step-limits][interpolation]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_stepper<AllSteppers>([]<typename Stepper>(){
        for (int dir : {1, -1}){
            CAPTURE(dir);
            const T min_step = T(0.01);
            auto solver = limited_solver<Stepper>(Oscillator{}, Oscillator::at<SD>(T(0)), T(1e-3), {.min = min_step, .first = T(1e-5)}, dir);
            for (int i = 0; i < 60; i++){
                REQUIRE(solver.advance());
                CAPTURE(i);
                CHECK(last_step<T>(solver) >= to_double(min_step) - rounding<T>(solver));
                CHECK(solver.stepsize() >= min_step);
            }
        }
    });
}

TEMPLATE_TEST_CASE("A solver that cannot meet its tolerances at min_step stops on its last accepted state", "[step-limits][failure]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_stepper<AdaptiveSteppers>([]<typename Stepper>(){
        const T min_step = T(0.02);
        auto solver = limited_solver<Stepper>(Cliff{.t_cliff = 1}, Cliff::at(T(0)), T(1e-2), {.min = min_step, .max = T(0.05)});
        T t = solver.t();
        auto q = solver.vector_new();
        while (solver.advance()){
            CHECK(last_step<T>(solver) >= to_double(min_step) - rounding<T>(solver));
            t = solver.t();
            q = solver.vector_new();
            REQUIRE(t < T(2)); // no step over the cliff is accepted
        }
        check_stopped_at<T>(solver, t, q);
        // min_step short of the cliff, at most, and still on the solution
        CHECK(to_double(t) <= 1);
        CHECK(to_double(t) > 1 - 0.0201);
        CHECK_THAT(max_error<SD>(q, Cliff::at(t)), IsAtMost(5e-2));
    });
}

TEMPLATE_TEST_CASE("A failed attempt is retried at exactly min_step", "[step-limits][interpolation]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_stepper<AdaptiveSteppers>([]<typename Stepper>(){
        // The first attempt crosses the cliff. The size it then asks for is less than half of it,
        // below min_step, so the retry is at min_step, short of the cliff.
        const T min_step = T(0.047);
        auto solver = limited_solver<Stepper>(Cliff{.t_cliff = 0.05}, Cliff::at(T(0)), T(1e-2), {.min = min_step, .first = T(0.1)});
        REQUIRE(solver.advance());
        CHECK(solver.t_new() == min_step);
        CHECK(solver.stepsize() >= min_step);
        CHECK_THAT(max_error<SD>(solver.vector_new(), Cliff::at(min_step)), IsAtMost(1e-4));
        check_dense_output<T>(solver, [](const T& t){ return Cliff::at(t); }, 1e-4);

        // The next step crosses it even at min_step
        const auto q = solver.vector_new();
        CHECK_FALSE(solver.advance());
        check_stopped_at<T>(solver, min_step, q);
    });
}

TEMPLATE_TEST_CASE("BDF retries at min_step when Newton fails", "[step-limits][bdf]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    const auto q0 = make_state<SD, T>({1, 1});
    const T first = T(0.142);

    SECTION("and accepts the step if it converges there"){
        const T min_step = T(0.0725); // above half the first step
        auto solver = limited_solver<tags::BDF>(WrongJacobian<T>{}, q0, T(0.1), {.min = min_step, .first = first});
        REQUIRE(solver.advance());
        CHECK(solver.t_new() == min_step);
        const auto exact = [](const T& t){ const T c = cos(t); return make_state<SD, T>({c, c}); };
        check_dense_output<T>(solver, exact, 1e-2);
    }
    SECTION("and stops if it does not"){
        auto solver = limited_solver<tags::BDF>(WrongJacobian<T>{}, q0, T(0.1), {.min = T(0.13), .first = first});
        CHECK_FALSE(solver.advance());
        check_stopped_at<T>(solver, T(0), q0);
    }
}

TEMPLATE_TEST_CASE("A step that can never succeed stops at machine precision", "[step-limits][failure]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_stepper<AdaptiveSteppers>([]<typename Stepper>(){
        const auto q0 = make_state<SD, T>({1, 1});
        // An error of 1e6 times the first step is left at the smallest one, 100 epsilon times the first
        auto solver = limited_solver<Stepper>(Jump{.slope = 1e4 / epsilon<T>()}, q0, T(1e-3), {.first = T(1)});
        CHECK(solver.min_step() == T(0));
        CHECK_FALSE(solver.advance());
        check_stopped_at<T>(solver, T(0), q0);
    });
}

TEMPLATE_TEST_CASE("The machine-precision floor is relative to the time scale", "[step-limits]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_stepper<AllSteppers>([]<typename Stepper>(){
        // Optical frequencies, in seconds: every step is far below epsilon. Lower in float, where
        // the squares in auto_step and in the error norm of DOP853 overflow at 1e15
        const double w = std::is_same_v<T, float> ? 1e9 : 1e15;
        const Settings<T> s = settings<Stepper, T>();
        auto solver = limited_solver<Stepper>(FastOscillator{.w = w}, Oscillator::at<SD>(T(0)), s.rtol, {.first = T(s.stepsize / T(w))});
        CHECK(solver.min_step() == T(0));
        const bool reached = solver.advance_until(T(T(5) / T(w)));
        CAPTURE(solver.message());
        REQUIRE(reached);
        CHECK_THAT(max_error<SD>(current_state(solver), Oscillator::at<SD>(T(5))), IsAtMost(s.error));
    });
}

} // namespace
} // namespace odetest
