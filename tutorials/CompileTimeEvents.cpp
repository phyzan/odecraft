#include <odecraft/odecraft.hpp>

using namespace ode;


/*
Assuming that the solution of a 2D ODE system is accessed via q[0] and q[1], we define two objective functions that detect when q[0] crosses 1 and when q[1] crosses 2.
*/


// ====================== Struct declarations =========================

// Define the objective functions as structs with operator() overloads to allow
// the compiler to inline the calls by passing the structs as template parameters to the solver class.
template<typename T>
struct Obj1{
    inline T operator()(T t, const auto& q) const{
        return q[0] - 1;
    }
};

template<typename T>
struct Obj2{
    inline T operator()(const T& t, const auto& q) const{
        return q[1] - 2;
    }
};

// Define the Rhs of the ODE system, e.g. simple harmonic oscillator
struct MyOdeRhs{

    // Declare parameters as `auto` to allow for automatic differentiation with dual numbers
    inline void operator()(auto& out, const auto& /*t*/, const auto& q) const{
        out[0] = q[1];
        out[1] = -q[0];
    }
};

// The ODE system: a generic one, whose Jacobian is by automatic differentiation
template<typename T, typename SD>
using MyOde = GenericOdeSystem<T, SD, MyOdeRhs>;


// ===================== Class declaration =========================

// Class that hardcodes the ODE system and the **two** objective functions,
// and uses the StaticEventStepper to handle events.
// Stepper is the tag of the stepper to build on, e.g. tags::RK45
template<typename Stepper, typename T, typename SD, SolverPolicy SP = SolverPolicy::Static>
class MySolver : public StaticEventStepper<Stepper, T, SD, MyOde<T, SD>, SP, Obj1<T>, Obj2<T>>{

public:

    using Base = StaticEventStepper<Stepper, T, SD, MyOde<T, SD>, SP, Obj1<T>, Obj2<T>>;

    // Following the convention that the first argument of solvers is the ODE system, we pass MyOde as the first argument to the base class constructor.
    // The rest of the arguments are forwarded to the base class constructor.
    template<typename... Args>
    MySolver(
        // ------------- Main constructor -------------
        std::tuple<T, int> data1, // {accuracy, direction} for Obj1
        std::tuple<T, int> data2, // {accuracy, direction} for Obj2
        real_state_t<T, SD> scale, // the typical size of each coordinate
        Args&&... args) // arguments to be forwardes into `Solver`
        // ---------------------------------------------
        : Base(
            std::tuple{ // forward {objective_function, accuracy, direction} for each objective
                ObjFunData{Obj1<T>{}, std::get<0>(data1), std::get<1>(data1)},
                ObjFunData{Obj2<T>{}, std::get<0>(data2), std::get<1>(data2)},
            },
            MyOde<T, SD>{MyOdeRhs{}, std::move(scale)}, // ODE to be forwarded into `Solver`
            std::forward<Args>(args)... // the rest of the arguments to be forwarded into `Solver`
        ) {}
};


// ==================== Main function =========================
int main(){

    using T = double;
    using SD = contracts::VectorDescriptor<2>;
    using State = std::array<T, 2>;

    const size_t count = 4;
    // Now advance each solver until `count` encounters with any objective functions have been detected.

    State q0 = {T{0.0}, T{5.0}}; // initial conditions
    State tol = {T{1e-6}, T{1e-6}}; // per component error tolerance
    State scale = {T{1}, T{1}}; // the typical size of each coordinate


    // Using the `MySolver` class
    {
        std::cout << "---------- Using MySolver class ----------" << std::endl;
        auto solver = MySolver<tags::RK45, T, SD>{
            {T{0.0}, 1},
            {T{0.0}, 1},
            scale, // the typical size of each coordinate
            T{0.0}, // initial time
            q0, // initial state
            tol, // relative tolerance
            tol, // absolute tolerance
            T{1e-6}, // minimum step size
            T{0.1}, // maximum step size
            T{0.01}, // initial step size
            1 // integration direction
        };

        size_t event_count = 0;
        while (event_count < count && solver.advance()){
            if (solver.is_at_objective()){
                std::cout << "Event detected at t = " << solver.t() << ", objective index = " << solver.current_objective() << std::endl;
                event_count++;
            }
        }
    }
    

    // Using ode::getEventStepper by passing the same function as lambdas
    {
        std::cout << "\n---------- Using getEventStepper with lambdas ----------" << std::endl;

        auto solver = getEventStepper<tags::RK45, ode::SolverPolicy::Static, T, SD>(
            std::tuple{
                ObjFunData{
                    // passing the lambda and ftol automatically deduces the template
                    // parameters for ObjFunData, so we don't need to explicitly specify them.
                    .func=[](T t, const State& q){
                        return q[0] - 1;
                    },
                    .ftol=T{0.0},
                    .dir=1,
                },
                ObjFunData{
                    .func=[](T t, const State& q){
                        return q[0] - 2;
                    },
                    .ftol=T{0.0},
                    .dir=1,
                },
            },
            // the type of the lambda is deduced, but T and SD are given explicitly
            define_generic_ode_system<T, SD>(
                    ODECRAFT_LAMBDA(out, t, q){
                        out[0] = q[1];
                        out[1] = -q[0];
                    },
                    scale // the typical size of each coordinate
                ),
            T{0.0}, // initial time
            q0, // initial state
            tol, // relative tolerance
            tol, // absolute tolerance
            T{1e-6}, // minimum step size
            T{0.1}, // maximum step size
            T{0.01}, // initial step size
            1 // integration direction
        );

        size_t event_count = 0;
        while (event_count < count && solver.advance()){
            if (solver.is_at_objective()){
                std::cout << "Event detected at t = " << solver.t() << ", objective index = " << solver.current_objective() << std::endl;
                event_count++;
            }
        }
    }

    // For single events, use the `SingleStaticEventStepper` class:

    {
        std::cout << "\n---------- Using SingleStaticEventStepper class ----------" << std::endl;

        SingleStaticEventStepper<tags::RK45, T, SD, MyOde<T, SD>, ode::SolverPolicy::Static, Obj1<T>> solver(
            ObjFunData{
                .func=Obj1<T>{},
                .ftol=T{0.0},
                .dir=1,
            },
            MyOde<T, SD>{MyOdeRhs{}, scale},
            T{0.0}, // initial time
            q0, // initial state
            tol, // relative tolerance
            tol, // absolute tolerance
            T{1e-6}, // minimum step size
            T{0.1}, // maximum step size
            T{0.01}, // initial step size
            1 // integration direction
        );

        size_t event_count = 0;
        while (event_count < count && solver.advance()){
            if (solver.is_at_objective()){
                std::cout << "Event detected at t = " << solver.t() << ", objective index = " << solver.current_objective() << std::endl;
                event_count++;
            }
        }
    }

    // or if maximum accuracy is desired, you can use the following constructor:
    {
        std::cout << "\n---------- Using SingleStaticEventStepper class with simpler constructor ----------" << std::endl;
        SingleStaticEventStepper<tags::RK45, T, SD, MyOde<T, SD>, ode::SolverPolicy::Static, Obj1<T>> solver(
            Obj1<T>{},
            0,
            MyOde<T, SD>{MyOdeRhs{}, scale},
            T{0.0}, // initial time
            q0, // initial state
            tol, // relative tolerance
            tol, // absolute tolerance
            T{1e-6}, // minimum step size
            T{0.1}, // maximum step size
            T{0.01}, // initial step size
            1 // integration direction
        );

        size_t event_count = 0;
        while (event_count < count && solver.advance()){
            if (solver.is_at_objective()){
                std::cout << "Event detected at t = " << solver.t() << ", objective index = " << solver.current_objective() << std::endl;
                event_count++;
            }
        }
    }

}

/*
g++ -std=c++20 -O3 -Iinclude -Iexternal/xdiff/include -Iexternal/xdiff/external/lazex/include -Iexternal/polybox/include -Iexternal/ndspan/include tutorials/CompileTimeEvents.cpp -o compile_time_events && ./compile_time_events
*/