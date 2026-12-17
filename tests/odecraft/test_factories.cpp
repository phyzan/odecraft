// Building solvers: the factories that return a solver by its own type and those that box it, with
// and without events, the stepper catalogs, a stepper declared outside the library, a system that
// holds a trait, and the virtual interface the boxed solvers are used through.

#include "../support/odecraft_test.hpp" // IWYU pragma: keep

#include <concepts>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "../support/renamed_stepper.hpp"


namespace odetest {
namespace {

template<typename T, typename SD>
struct Setup {
    T t0 = 0;
    state_t<T, SD> q0 = Oscillator::at<SD>(T(0));
    Tolerances<SD, T> tol = uniform_tolerances<SD, T>(q0, T(std::is_same_v<T, float> ? 1e-6 : 1e-10));
};

/// @brief An event every 0.5 units of time.
template<typename SD, typename T>
ode::EventList<T, state_t<T, SD>> ticks(){
    return ode::make_event_list<T, state_t<T, SD>>(ode::make_periodic_event<T, state_t<T, SD>>("tick", T(0.5)));
}

/// @brief Whether a solver is built from a list of events, followed by the arguments of its stepper.
template<typename Solver, typename T, typename SD>
inline constexpr bool takes_events = std::constructible_from<Solver,
    ode::EventList<T, state_t<T, SD>>, system_t<SD, T, Oscillator>, T, state_t<T, SD>, real_state_t<T, SD>, real_state_t<T, SD>>;


TEMPLATE_TEST_CASE("getSolver and getEventStepper give a solver by its own type", "[factories]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    for_each_type<AllSteppers>([]<typename Stepper>(){
        DYNAMIC_SECTION(Stepper::name){
            using Plain = typename Stepper::template type<T, SD, system_t<SD, T, Oscillator>>;
            using WithEvents = ode::DynamicEventStepper<Stepper, T, SD, system_t<SD, T, Oscillator>>;
            const auto check = []<typename Expected>(std::type_identity<Expected>, auto solver){
                STATIC_REQUIRE(std::is_same_v<decltype(solver), Expected>);
                // A solver is static: only the classes that hold one implement an interface
                STATIC_REQUIRE_FALSE(std::is_polymorphic_v<Expected>);
                CHECK(solver.method() == Stepper::name);
                REQUIRE(solver.advance_until(T(1)));
                CHECK_THAT(max_error<SD>(current_state(solver), Oscillator::at<SD>(T(1))), IsAtMost(settings<Stepper, T>().error));
            };
            check(std::type_identity<Plain>{}, make_solver<Stepper, SD>(Oscillator{}, T(0), Oscillator::at<SD>(T(0))));
            check(std::type_identity<WithEvents>{}, make_event_solver<Stepper, SD>({}, Oscillator{}, T(0), Oscillator::at<SD>(T(0))));

            STATIC_REQUIRE_FALSE(takes_events<Plain, T, SD>);
            STATIC_REQUIRE(takes_events<WithEvents, T, SD>);
        }
    });
}

TEMPLATE_TEST_CASE("make_stepper and make_event_stepper put a solver behind an interface", "[factories][virtual]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    STATIC_REQUIRE(std::is_same_v<ode::BoxedSolver<T, RuntimeSize>, pbox::Box<ode::OdeSolver<T, RuntimeSize>>>);
    STATIC_REQUIRE(std::is_same_v<ode::BoxedEventSolver<T, RuntimeSize>, pbox::Box<ode::OdeEventSolver<T, RuntimeSize>>>);
    for_each_type<StateKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            const Setup<T, SD> s;
            SECTION("without events"){
                ode::BoxedSolver<T, SD> solver = ode::make_stepper<tags::DOP853, T, SD>(as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol);
                CHECK(solver->get_method() == "DOP853");
                REQUIRE(solver->do_advance_until(T(1)));
                state_t<T, SD> q = s.q0;
                solver->get_current_vector(q);
                CHECK_THAT(max_error<SD>(q, Oscillator::at<SD>(T(1))), IsAtMost(settings<tags::DOP853, T>().error));
            }
            SECTION("with events"){
                ode::BoxedEventSolver<T, SD> solver = ode::make_event_stepper<tags::BDF, T, SD>(
                    ticks<SD, T>(), as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol);
                CHECK(solver->get_method() == "BDF");
                CHECK(solver->get_event_col().size() == 1);
                REQUIRE(solver->do_advance_to_event());
                CHECK(solver->get_time() == T(0.5));
            }
            SECTION("with an empty list of events"){
                ode::BoxedEventSolver<T, SD> solver = ode::make_event_stepper<tags::BDF, T, SD>({}, as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol);
                CHECK(solver->get_event_col().size() == 0);
                CHECK_FALSE(solver->do_advance_to_event());
                REQUIRE(solver->do_advance_until(T(1)));
                state_t<T, SD> q = s.q0;
                solver->get_current_vector(q);
                CHECK_THAT(max_error<SD>(q, Oscillator::at<SD>(T(1))), IsAtMost(settings<tags::BDF, T>().error));
            }
        }
    });
}


/// @brief Counts the times that the object it is a member of has been copied or moved.
struct TransferCounter {
    int* count;

    explicit TransferCounter(int& total) : count(&total) {}
    TransferCounter(const TransferCounter& other) : count(other.count) { ++*count; } // moves come here too
    TransferCounter& operator=(const TransferCounter&) = default;
};

/**
 * @brief The oscillator as a system of the user's own, which counts its transfers.
 *
 * Its derivatives are those of a trait, which it holds and hands its Rhs to.
 */
template<typename T, typename SD>
struct CountedOscillator : ode::OdeSystem<CountedOscillator<T, SD>, T, SD> {
    TransferCounter transfers;

    CountedOscillator(real_state_t<T, SD> scale, int& total) : transfers(total), findiffs_(std::move(scale)) {}

    void rhs(rhs_t<T, SD>& out, const T& t, const state_t<T, SD>& q) const { Oscillator::Rhs(out, t, q); }
    void jac(jacmat_t<T, SD>& J, const T& t, const state_t<T, SD>& q) const { findiffs_.jac(rhs_at(t), J, q); }
    void JdotV(rhs_t<T, SD>& out, const T& t, const state_t<T, SD>& q, const state_t<T, SD>& v) const { findiffs_.JdotV(rhs_at(t), nullptr, out, q, v); }
    void gradJdotV(jacmat_t<T, SD>& B, const T& t, const state_t<T, SD>& q, const state_t<T, SD>& v) const { findiffs_.gradJdotV(rhs_at(t), nullptr, B, q, v); }

private:
    auto rhs_at(const T& t) const {
        return [this, &t](rhs_t<T, SD>& out, const state_t<T, SD>& q){ rhs(out, t, q); };
    }

    ode::sys::FinDiffTrait<T, SD> findiffs_;
};

TEMPLATE_TEST_CASE("A boxed solver is built where it stays", "[factories][virtual]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    const Setup<T, SD> s;
    const auto scale = uniform_like<SD, T>(s.q0, T(1));
    // It is not built elsewhere first and then moved into its box, or the system would move with it.
    // "Elsewhere" is the stack, which a large solver of static size may not fit in.
    const auto transfers = [&](auto factory){
        int total = 0;
        [[maybe_unused]] const auto solver = factory(CountedOscillator<T, SD>(scale, total));
        return total;
    };
    const int direct = transfers([&](auto system){ return ode::getSolver<tags::RK45, T, SD>(std::move(system), s.t0, s.q0, s.tol.rtol, s.tol.atol); });
    const int boxed = transfers([&](auto system){ return ode::make_stepper<tags::RK45, T, SD>(std::move(system), s.t0, s.q0, s.tol.rtol, s.tol.atol); });
    CHECK(boxed == direct);

    const int direct_with_events = transfers([&](auto system){ return ode::getEventStepper<tags::RK45, T, SD>(ticks<SD, T>(), std::move(system), s.t0, s.q0, s.tol.rtol, s.tol.atol); });
    const int boxed_with_events = transfers([&](auto system){ return ode::make_event_stepper<tags::RK45, T, SD>(ticks<SD, T>(), std::move(system), s.t0, s.q0, s.tol.rtol, s.tol.atol); });
    CHECK(boxed_with_events == direct_with_events);
}

TEMPLATE_TEST_CASE("Every factory takes a system that holds a trait", "[factories]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    using ode::contracts::VarSD;
    const Setup<T, SD> s;
    int transfers = 0;
    const CountedOscillator<T, SD> system(uniform_like<SD, T>(s.q0, T(1)), transfers);

    CHECK(ode::getSolver<tags::RK45, T, SD>(system, s.t0, s.q0, s.tol.rtol, s.tol.atol).method() == "RK45");
    CHECK(ode::make_stepper<tags::RK45, T, SD>(system, s.t0, s.q0, s.tol.rtol, s.tol.atol)->get_method() == "RK45");
    CHECK(ode::getEventStepper<tags::RK45, T, SD>(ticks<SD, T>(), system, s.t0, s.q0, s.tol.rtol, s.tol.atol).method() == "RK45");
    CHECK(ode::make_event_stepper<tags::RK45, T, SD>(ticks<SD, T>(), system, s.t0, s.q0, s.tol.rtol, s.tol.atol)->get_method() == "RK45");
    // {} is an empty list of events, also where objective functions may be given instead
    CHECK(ode::getEventStepper<tags::RK45, T, SD>({}, system, s.t0, s.q0, s.tol.rtol, s.tol.atol).event_col().size() == 0);
    CHECK(ode::make_event_stepper<tags::RK45, T, SD>({}, system, s.t0, s.q0, s.tol.rtol, s.tol.atol)->get_event_col().size() == 0);

    const auto rk45 = ode::Steppers::id<tags::RK45>;
    CHECK(ode::Steppers::make_stepper<T, SD>(rk45, system, s.t0, s.q0, s.tol.rtol, s.tol.atol)->get_method() == "RK45");
    CHECK(ode::Steppers::make_event_stepper<T, SD>(rk45, ticks<SD, T>(), system, s.t0, s.q0, s.tol.rtol, s.tol.atol)->get_method() == "RK45");

    const auto x = [](const T& /*t*/, const state_t<T, SD>& q) -> T { return q[0]; };
    const std::tuple objectives{ode::ObjFunData<T, decltype(x)>{.func = x}};
    CHECK(ode::getEventStepper<tags::RK45, T, SD>(objectives, system, s.t0, s.q0, s.tol.rtol, s.tol.atol).method() == "RK45");

    CHECK(ode::ODE<T, SD>(tags::RK45{}, system, s.t0, s.q0, s.tol.rtol, s.tol.atol).solver()->get_method() == "RK45");

    namespace chaos = ode::chaos;
    const auto var_q0 = make_var_state<SD, T>({1, 0}, {0, 1});
    const auto var_tol = uniform_tolerances<VarSD<SD>, T>(var_q0, T(1e-6));
    CHECK(chaos::getVariationalSolver<tags::RK45, T, SD>(system, s.t0, var_q0, T(1), var_tol.rtol, var_tol.atol).method() == "RK45");
    CHECK(chaos::make_variational_solver<tags::RK45, T, SD>(system, s.t0, var_q0, T(1), var_tol.rtol, var_tol.atol)->get_method() == "RK45");
    CHECK(chaos::getVariationalEventSolver<tags::RK45, T, SD>({}, system, s.t0, var_q0, T(1), var_tol.rtol, var_tol.atol).method() == "RK45");
    CHECK(chaos::make_variational_event_solver<tags::RK45, T, SD>({}, system, s.t0, var_q0, T(1), var_tol.rtol, var_tol.atol)->get_method() == "RK45");
    CHECK(chaos::VariationalODE<T, SD>(tags::RK45{}, system, s.t0, var_q0, T(1), var_tol.rtol, var_tol.atol).solver()->get_method() == "RK45");
}


TEMPLATE_TEST_CASE("A catalog builds the stepper an id names", "[factories][catalog]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    const Setup<T, SD> s;
    using Ids = ode::Steppers;
    for (const Ids::Id id : {Ids::id<tags::Euler>, Ids::id<tags::RK4>, Ids::id<tags::RK23>, Ids::id<tags::RK45>, Ids::id<tags::DOP853>, Ids::id<tags::BDF>}){
        const std::string name(Ids::getName(id));
        CAPTURE(name);
        // The fixed-step ones need a step
        const T step = (name == "Euler" || name == "RK4") ? T(1e-3) : T(0);
        ode::BoxedSolver<T, SD> plain = Ids::make_stepper<T, SD>(id, as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol, T(0), T(0), step);
        ode::BoxedEventSolver<T, SD> with_events = Ids::make_event_stepper<T, SD>(id, ticks<SD, T>(), as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol, T(0), T(0), step);
        CHECK(plain->get_method() == name);
        CHECK(with_events->get_method() == name);
        REQUIRE(plain->do_advance_until(T(0.5)));
        CHECK_THAT(max_error<SD>(plain->get_new_vector(), Oscillator::at<SD>(plain->get_new_time())), IsAtMost(1e-2));
        REQUIRE(with_events->do_advance_to_event());
        CHECK(with_events->get_time() == T(0.5));
    }
}

TEMPLATE_TEST_CASE("A stepper declared outside the library is chosen like the built-in ones", "[factories][catalog]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    const Setup<T, SD> s;
    STATIC_REQUIRE(tags::RenamedRK45::name == "RenamedRK45");

    auto solver = ode::getSolver<tags::RenamedRK45, T, SD>(as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol);
    CHECK(solver.method() == "RenamedRK45");
    REQUIRE(solver.advance_until(T(1)));
    CHECK_THAT(max_error<SD>(current_state(solver), Oscillator::at<SD>(T(1))), IsAtMost(settings<tags::RK45, T>().error));

    using Mine = ode::Catalog<tags::RK45, tags::RenamedRK45>;
    auto boxed = Mine::make_stepper<T, SD>(Mine::getID("RenamedRK45"), as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol);
    CHECK(boxed->get_method() == "RenamedRK45");
    CHECK(boxed->clone()->get_method() == "RenamedRK45");

    // Events are a layer on top of it, as of any other
    auto with_events = ode::make_event_stepper<tags::RenamedRK45, T, SD>(ticks<SD, T>(), as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol);
    CHECK(with_events->get_method() == "RenamedRK45");
    REQUIRE(with_events->do_advance_to_event());
    CHECK(with_events->get_time() == T(0.5));
}


TEMPLATE_TEST_CASE("The virtual interface reaches every method of a solver", "[factories][virtual]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    for_each_type<StateKinds<2>>([]<typename SD>(){
        DYNAMIC_SECTION(kind_name<SD>){
            using State = state_t<T, SD>;
            const Setup<T, SD> s;
            const auto events = [](){
                return ode::make_event_list<T, State>(ode::make_periodic_event<T, State>("tick", T(0.25)),
                    ode::make_precise_event<T, State>("x = 0", [](const T& /*t*/, const State& q) -> T { return q[0]; }, T(0)));
            };
            // The boxed solver against the same one held by its concrete type, moved in lockstep
            auto concrete = ode::getEventStepper<tags::RK45, T, SD>(events(), as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol);
            ode::BoxedEventSolver<T, SD> boxed = ode::make_event_stepper<tags::RK45, T, SD>(events(), as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol);
            ode::OdeEventSolver<T, SD>& solver = *boxed;

            const auto same_as_concrete = [&](){
                CHECK(solver.get_time() == concrete.t());
                CHECK(solver.get_new_time() == concrete.t_new());
                CHECK(solver.get_old_time() == concrete.t_old());
                CHECK(same_state<SD>(solver.get_new_vector(), concrete.vector_new()));
                CHECK(same_state<SD>(solver.get_old_vector(), concrete.vector_old()));
                State q = s.q0;
                solver.get_current_vector(q);
                CHECK(same_state<SD>(q, current_state(concrete)));
                CHECK(solver.get_stepsize() == concrete.stepsize());
                CHECK(solver.get_step_count() == concrete.step_count());
                CHECK(solver.get_status() == concrete.status());
                CHECK(solver.get_at_event() == concrete.at_event());
            };

            SECTION("accessors"){
                CHECK(solver.get_ics_time() == s.t0);
                CHECK(same_state<SD>(solver.get_ics_vector(), s.q0));
                CHECK(solver.get_direction() == 1);
                CHECK(same_state<SD>(solver.get_rtol(), s.tol.rtol));
                CHECK(same_state<SD>(solver.get_atol(), s.tol.atol));
                CHECK(solver.get_min_step() == T(0));
                CHECK(solver.get_max_step() == ode::inf<T>());
                CHECK(solver.get_is_running());
                CHECK(solver.get_message() == "Running");
                CHECK(solver.get_validate_ics(s.t0, s.q0));
                CHECK(solver.get_has_valid_ics());
                CHECK(solver.get_method() == "RK45");
                CHECK(solver.get_auto_step() == concrete.auto_step());
                CHECK(solver.get_auto_step(T(1), s.q0) == concrete.auto_step(T(1), s.q0));
                auto out = ode::rhs_like<T, SD>(s.q0);
                solver.get_rhs(out, T(0), make_state<SD, T>({2, 3}));
                CHECK(same_state<SD>(out, make_rhs<SD, T>({3, -2})));
                auto J = make_jacmat<SD, T>(s.q0), J_concrete = J;
                solver.get_jac(J, T(0), s.q0);
                concrete.jac(J_concrete, T(0), s.q0);
                CHECK(max_matrix_error(J, J_concrete, 2).value == 0);
                solver.get_jac(J, T(0), s.q0, uniform_like<SD, T>(s.q0, T(1e-3)));
                concrete.jac(J_concrete, T(0), s.q0, uniform_like<SD, T>(s.q0, T(1e-3)));
                CHECK(max_matrix_error(J, J_concrete, 2).value == 0);
                std::ostringstream text;
                text << std::setprecision(5);
                solver.show_state(text);
                CHECK_THAT(text.str(), Catch::Matchers::ContainsSubstring("Running"));
            }
            SECTION("advancing"){
                REQUIRE(solver.do_advance());
                REQUIRE(concrete.advance());
                same_as_concrete();

                REQUIRE(solver.do_advance_by(T(0.1)));
                REQUIRE(concrete.advance_by(T(0.1)));
                same_as_concrete();

                REQUIRE(solver.do_advance_until(T(0.4)));
                REQUIRE(concrete.advance_until(T(0.4)));
                same_as_concrete();

                size_t calls = 0;
                const ode::observer_t<T, State> count = [&calls](const T&, const State&, const T*){ ++calls; return true; };
                REQUIRE(solver.do_advance_until(T(0.6), count));
                REQUIRE(concrete.advance_until(T(0.6)));
                CHECK(calls > 0);
                same_as_concrete();
                REQUIRE(solver.do_advance_until(T(0.7), nullptr));
                REQUIRE(concrete.advance_until(T(0.7)));
                same_as_concrete();

                std::vector<T> landed;
                const std::vector<T> checkpoints = {T(0.8), T(0.9)};
                const ode::observer_t<T, State> record = [&landed](const T& t, const State&, const T* t_ptr){
                    if (t_ptr){
                        landed.push_back(t);
                    }
                    return true;
                };
                REQUIRE(solver.do_advance_until(T(1), record, std::span<const T>(checkpoints)));
                REQUIRE(solver.do_advance_until(T(1.1), nullptr, std::span<const T>(checkpoints.data(), 0)));
                REQUIRE(concrete.advance_until(T(1.1)));
                CHECK(landed == checkpoints);
                same_as_concrete();

                // Without an observer the checkpoints change nothing, but still have to be ahead
                CHECK_THROWS_AS(solver.do_advance_until(T(1.4), nullptr, std::span<const T>(checkpoints)), std::runtime_error);
                const std::vector<T> ahead = {T(1.2), T(1.3)};
                REQUIRE(solver.do_advance_until(T(1.4), nullptr, std::span<const T>(ahead)));
                REQUIRE(concrete.advance_until(T(1.4)));
                same_as_concrete();
            }
            SECTION("events"){
                CHECK(solver.get_event_col().size() == 2);
                CHECK(solver.get_event_idx("x = 0") == 1);
                REQUIRE(solver.do_advance_to_event());
                CHECK(solver.get_at_event(0));
                CHECK_FALSE(solver.get_at_canon_event());
                CHECK(solver.get_current_event().event->name() == "tick");
                REQUIRE(solver.do_advance_to_event(std::vector<size_t>{1}));
                CHECK(solver.get_current_event().idx == 1);
                REQUIRE(solver.do_advance_to_event(std::vector<std::string>{"tick"}));
                CHECK(solver.get_at_event(0));
                REQUIRE(solver.do_advance_to_event(T(10), std::vector<size_t>{0}));
                CHECK_FALSE(solver.do_advance_to_event(T(solver.get_time() + T(0.1)), std::vector<std::string>{"x = 0"}));
            }
            SECTION("restarting and cloning"){
                REQUIRE(solver.do_advance_until(T(0.5)));
                std::unique_ptr<ode::OdeSolver<T, SD>> copy = solver.clone();
                CHECK(copy->get_time() == T(0.5));
                CHECK(copy->get_method() == "RK45");

                solver.do_reset();
                CHECK(solver.get_time() == s.t0);
                CHECK(solver.get_step_count() == 0);
                CHECK(copy->get_time() == T(0.5)); // a solver of its own
                REQUIRE(solver.do_set_ics(T(1), Oscillator::at<SD>(T(1))));
                CHECK(solver.get_time() == T(1));
                const auto step = solver.get_state_interpolator(1, 1);
                CHECK(step->t_start() == step->t_end());
            }
        }
    });
}

TEMPLATE_TEST_CASE("A solver is put behind an interface by the class that holds it", "[factories][virtual]", ODECRAFT_TEST_SCALARS){
    using T = TestType;
    using SD = StaticSize<2>;
    const Setup<T, SD> s;

    auto concrete = ode::getEventStepper<tags::RK45, T, SD>(ticks<SD, T>(), as_system<SD, T>(Oscillator{}, s.q0), s.t0, s.q0, s.tol.rtol, s.tol.atol);
    using Solver = decltype(concrete);
    REQUIRE(concrete.advance_until(T(0.25)));

    // Each holds a copy of the solver, as it stands
    ode::DerivedOdeSolver<Solver, T, SD> plain(concrete);
    ode::DerivedEventSolver<Solver, T, SD> with_events(concrete);
    STATIC_REQUIRE(std::is_base_of_v<ode::OdeSolver<T, SD>, decltype(plain)>);
    STATIC_REQUIRE_FALSE(std::is_base_of_v<ode::OdeEventSolver<T, SD>, decltype(plain)>);
    ode::OdeSolver<T, SD>& plain_interface = plain;
    ode::OdeEventSolver<T, SD>& event_interface = with_events;
    CHECK(plain_interface.get_step_count() == concrete.step_count());
    CHECK(event_interface.get_time() == T(0.25));

    REQUIRE(event_interface.do_advance_to_event());
    CHECK(event_interface.get_time() == T(0.5));
    CHECK(with_events.stepper().at_event());
    CHECK(plain_interface.get_time() == T(0.25));
    CHECK(concrete.t() == T(0.25));

    // A clone, and a copy, keep the interface and the state
    const std::unique_ptr<ode::OdeSolver<T, SD>> clone = event_interface.clone();
    const auto* event_clone = dynamic_cast<const ode::OdeEventSolver<T, SD>*>(clone.get());
    REQUIRE(event_clone != nullptr);
    CHECK(event_clone->get_at_event());
    auto copy = with_events;
    CHECK(copy.get_at_event());
    copy = ode::DerivedEventSolver<Solver, T, SD>(concrete);
    CHECK(copy.get_time() == T(0.25));
    CHECK(with_events.get_time() == T(0.5));
    CHECK(clone->get_time() == T(0.5));
}

} // namespace
} // namespace odetest
