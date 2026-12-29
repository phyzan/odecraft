<p align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
        <img src="docs/logo-light.svg" alt="OdeCraft" width="440">
    </picture>
</p>

<p align="center">
    <strong>A Modern C++ Library for Ordinary Differential Equations</strong><br>
    High-performance, templated ODE solvers with flexible event detection mechanisms
</p>

<p align="center">
    <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="C++20">
    <img src="https://img.shields.io/badge/header--only-2ea44f?style=flat-square" alt="Header only">
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-f97316?style=flat-square" alt="MIT license"></a>
</p>

<br>

<p align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/ivp-dark.svg">
        <img src="docs/ivp-light.svg" alt="dq/dt = f(t, q), q(t₀) = q₀" height="52">
    </picture>
</p>

<p align="center">
    <a href="#overview">Overview</a> &nbsp;·&nbsp;
    <a href="#getting-started">Getting started</a> &nbsp;·&nbsp;
    <a href="#cmake-options">CMake options</a> &nbsp;·&nbsp;
    <a href="#choosing-a-stepper">Choosing a stepper</a>
</p>

---

# Overview

**OdeCraft** is a modern, object-oriented C++ library for solving **Ordinary Differential Equations (ODEs)**.

The library implements standard integration algorithms, but utilizes a **template-based design** to allow for arbitrary precision, automatic differentiation, and lazy evaluation,
while offering a clean interface for defining and integrating ODE systems.

It relies on a state-abstract design, where the state `q` and rhs-state `dq/dt` of an ODE system `dq/dt = f(t, q)` can be user-defined classes, or standard containers like `std::vector` or `std::array`. The requirement is that the state classes must be appropriately given as templated aliases in a system descriptor struct, the *state contract*, which among other information, provides a zip function that iterates through the state elements. That is because the library does not assume an array-like state class, even though that is the most ordinary case.

`OdeCraft` also provides a flexible event detection system for runtime or compile-time event handling.

# Getting Started

**OdeCraft** can be cloned using:
```bash
git clone --recursive https://github.com/phyzan/odecraft.git
```
which will also pull all of its submodule dependencies. These can be updated via
```bash
git submodule update --init --recursive
```

## Requirements
- A C++20 compiler: GCC 11 or later, or Clang 16 or later (the oldest versions tested).
- CMake 3.24 or later (3.25 or later to build the tests).

On Debian or Ubuntu, the package manager's default versions:

```bash
sudo apt install build-essential   # GCC, g++, make and the C/C++ libraries
sudo apt install clang             # Clang
sudo apt install cmake             # CMake
```

# Arbitrary precision

Every solver, system and event takes its real scalar type `T` (e.g. `double`) as a template parameter, so it can integrate in any precision. Besides `float`, `double` and `long double`, the library supports [`mpfr::mpreal`](https://github.com/advanpix/mpreal), the C++ wrapper of the [MPFR](https://www.mpfr.org/) multiprecision library.

`mpreal` is a single header, `mpreal.h`, on top of MPFR and GMP. On Debian or Ubuntu:

```bash
sudo apt install libmpfr-dev libgmp-dev   # MPFR and GMP
sudo apt install libmpfrc++-dev           # mpreal.h
```

A program that uses it links MPFR and GMP, with `-lmpfr -lgmp`, or in CMake:

```cmake
find_library(MPFR_LIBRARY mpfr REQUIRED)
find_library(GMP_LIBRARY gmp REQUIRED)
target_link_libraries(your_target PRIVATE odecraft::odecraft ${MPFR_LIBRARY} ${GMP_LIBRARY})
```

Set the precision, in bits, before creating the states and the solver: each `mpreal` keeps the precision it was created with.

```cpp
#include <odecraft/odecraft.hpp>
#include <mpreal.h>

mpfr::mpreal::set_default_prec(100); // about 30 decimal digits
using T = mpfr::mpreal;
// ... then everything as with double, e.g. ode::make_stepper<ode::tags::RK45, T, SD>(...)
```

The tolerances may then go as far below the epsilon of `double` as the precision allows. Every `mpreal` operation allocates its result on the heap, which dominates the runtime.

## Lazy evaluation: `LazyType<mpfr::mpreal>`

`lazex::LazyType<mpfr::mpreal>`, from [LazeX](https://github.com/phyzan/lazex) (bundled as a submodule of `xdiff`), is a drop-in replacement for `mpfr::mpreal` that gives the same results with far fewer allocations: it evaluates each arithmetic expression as a whole, in scratch values allocated once per thread and reused, instead of allocating a temporary for every operation.

```cpp
#include <odecraft/odecraft.hpp>
#include <lazex/apps/lazex_mpreal.hpp> // includes mpreal.h

lazex::set_default_mpreal_prec(100); // not mpfr::mpreal::set_default_prec
using T = lazex::LazyType<mpfr::mpreal>;
```

Set its precision with `lazex::set_default_mpreal_prec`, which also updates the scratch values already allocated. It does so only in the calling thread: every other thread that uses `LazyType` must call it too. Linking is the same as for `mpfr::mpreal`. See [the notes on `LazyType<mpfr::mpreal>`](https://github.com/phyzan/lazex#notes-for-lazytypempfrmpreal), e.g. on its rounding mode, and on [thread safety](https://github.com/phyzan/lazex#-thread-safety).

[`tutorials/ArbitraryPrecision.cpp`](tutorials/ArbitraryPrecision.cpp) integrates the same system with `double`, `long double`, `mpfr::mpreal` and `LazyType<mpfr::mpreal>`, and times each.

# Linking headers via CMake

In an external project, use

```cmake
add_subdirectory(path/to/odecraft)
target_link_libraries(your_target PRIVATE odecraft::odecraft)
```
This gives you `<odecraft/...>`, `<xdiff/...>` etc. includes, the required C++20 standard, and [options](#cmake-options) (toggle with e.g. `-D<OPTION>=ON`)

# CMake options

CMake options that toggle preprocessor macros across the library and its bundled dependencies:

| CMake Option | Effect |
|--------------|-------|
| `ODECRAFT_RK4_DENSE` | Enable accurate RK4 dense output for the `RK4` solver, but for large ODE systems this can be expensive. |
| `ODECRAFT_NO_WARN` | Disable ODE solver console warnings. |
| `ODECRAFT_NO_NAN_CHECK` | Disable NaN/inf checks on solver output, for performance. |

Configuring OdeCraft on its own (`cmake -S . -B build`) builds nothing. It writes `build/compile_commands.json`, with an entry for every header, for clangd and other tools.

See useful [options](https://github.com/phyzan/lazex#cmake-options) for the `lazex` submodule.

# Math functions

Put `ODECRAFT_USING_MATH;` in every namespace of yours that calls `abs()`, `sqrt()`, `pow()`, `sin()` or other math functions **unqualified**.

One line per namespace, or once at global scope:

```cpp
#include <odecraft/odecraft.hpp>

ODECRAFT_USING_MATH

int main(){
    ...
}
```

# The `OdeSystem` class

All ODE integrators require an object that describes the ODE to be integrated. This object must be instnatiated from a class that derives from the `ode::OdeSystem` template class, overriding the required
member functions. In particular, the most important ones are the `rhs` (`dq/dt = f(t, q)`) and `jac` (Jacobian, `df/dq`) members. There are some ready-made functions in the `ode::` namespace that instantiate `OdeSystem` objects, as explained in the next subsection.

## Built-in ODE factories

The factories are in `<odecraft/OdeSystem/Factory.hpp>`, and differ in how the system computes its Jacobian matrix, which only the implicit integrators and the variational solvers use:

| Factory | System | Jacobian |
|---------|--------|----------|
| `ode::define_ode_system<T, SD>(rhs, scale)` | `ode::FinDiffOdeSystem<T, SD, Rhs>` | by central finite differences |
| `ode::define_generic_ode_system<T, SD>(rhs, proto)` | `ode::GenericOdeSystem<T, SD, Rhs>` | by automatic differentiation |
| `ode::define_stiff_ode_system<T, SD>(rhs, jac, scale)` | `ode::StiffOdeSystem<T, SD, Rhs, Jac>` | the one given, `jac(J, t, q)`, which writes `J(i, j) = df_i/dq_j`. A nullable `jac` (e.g. a `std::function`) that is null falls back to finite differences |

## A system of your own

An `OdeSys` is any class that derives from the interface `ode::OdeSystem<OdeSys, T, SD>` (in `<odecraft/OdeSystem/OdeSystem.hpp>`), passing itself as the first template argument. The interface holds and computes nothing. The class defines:

- `rhs(out, t, q)`, the right-hand-side of the differential equation, and `jac(J, t, q)`, its Jacobian.
- for the variational solvers, `JdotV(out, t, q, v)`, the derivative `J*v` of the Rhs along a state `v`, and `gradJdotV(B, t, q, v)`, the Jacobian `dJ/dq*v` of `J*v`. They call them through `rhs_and_JdotV` and `jac_and_gradJdotV`, which a system that gets both from one evaluation can override.

A method that a solver needs and the class leaves out stops the compilation at a static assertion. Instead of writing the derivatives, the class can take them from a trait, in `<odecraft/OdeSystem/SystemTraits.hpp>`, by storing it as a private helper.

| Trait | Derivatives | Constructor |
|-------|-------------|-------------|
| `ode::sys::FinDiffTrait` | `jac`, `JdotV` and `gradJdotV`, by finite differences of `rhs` | `scale` |
| `ode::sys::AutoDiffTrait` | `jac`, `JdotV`, `gradJdotV` and the two joint ones, by automatic differentiation of `rhs`, a template over the element type of its states | `proto` |
| `ode::sys::StiffTrait` | `JdotV` and `gradJdotV`, from the `jac` of the class | `scale` |


## Choosing a stepper

A stepper is chosen by its *tag*, a type: `ode::tags::Euler`, `ode::tags::RK4`, `ode::tags::RK23`, `ode::tags::RK45`, `ode::tags::DOP853` or `ode::tags::BDF`. There is one factory for each kind of solver, and its template arguments are the tag, the scalar type and the system descriptor:

| Factory | Returns |
|---------|---------|
| `ode::getSolver<Stepper, T, SD>(ode, t0, q0, args...)` | a solver, by its own type |
| `ode::getEventStepper<Stepper, T, SD>(events, ode, t0, q0, args...)` | a solver with events, by its own type |
| `ode::make_stepper<Stepper, T, SD>(ode, t0, q0, args...)` | allocates a solver on the heap and returns a pbox::Box that takes full ownership, providing the virtual interface `ode::OdeSolver` |
| `ode::make_event_stepper<Stepper, T, SD>(events, ode, t0, q0, args...)` | a solver with event detection, boxed behind the interface `ode::OdeEventSolver` |

`events` is a list made with `ode::make_event_list`, as above, or `{}` for none. List the events in the order you prefer: if several trigger at exactly the same time, only the first of them counts. The others are skipped at that time, and if they have a mask, which changes the state, it is not applied.

`args` are `rtol` and `atol`, and then, all optional, `min_step`, `max_step`, `stepsize` and `dir`. Only `Euler` and `RK4` need a `stepsize`, because their step is fixed: they throw without one.

```cpp
auto solver = ode::getSolver<ode::tags::BDF, T, SD>(lorenz, T{0.0}, y0, rtol, atol);
```

The step limits mean the same for every stepper, and 0, the default, means no limit:

- The first step, `stepsize` or an automatic one, is clamped to `[min_step, max_step]`. That is all they do to `Euler` and `RK4`, whose step is fixed.
- `max_step` only caps the steps, and never stops the solver.
- A step that misses the tolerances is never accepted: an adaptive stepper retries it with smaller ones, down to exactly `min_step`. If it fails there too, the solver stops on its last accepted state, with the status `MinStep`.
- Retries also stop at machine precision, `100*eps*max(|t|, h)` for a step that starts with size `h`, whenever that is above `min_step`. It is relative, so the unit of time does not matter. If it is above `max_step`, `max_step` is used instead.

A solver by its own type has no virtual methods. The boxed ones are held by a class that implements the interface, and it can hold a solver of your own as well, e.g. one with events known at compile time:

```cpp
ode::DerivedOdeSolver<decltype(solver), T, SD> boxed(solver); // ode::DerivedEventSolver, for one with a list of events
const ode::OdeSolver<T, SD>& base = boxed;
base.get_time(); // solver.t()
```

The variational solvers have the same four factories in `ode::chaos`, which take the renormalization period after `q0`: `getVariationalSolver`, `getVariationalEventSolver`, `make_variational_solver` and `make_variational_event_solver`.

To choose one at runtime, a `Catalog` of tags maps each to an id and a name. `ode::Steppers` is the catalog of the built-in ones:

```cpp
ode::Steppers::Id id = ode::Steppers::getID("DOP853"); // or ode::Steppers::id<ode::tags::DOP853>
auto solver = ode::Steppers::make_stepper<T, SD>(id, lorenz, T{0.0}, y0, rtol, atol); // or make_event_stepper<T, SD>(id, events, lorenz, ...)
std::cout << solver->get_method(); // DOP853
```

`Catalog::from_stepper` hands the tag of an id to a generic lambda, for anything else that takes a tag.

Unlike an enum, the set of steppers is open. A stepper of your own is a class template, say `mylib::Midpoint<T, SD, OdeSys, typename Derived = void>`, built on `ode::BaseSolver` like those in `include/odecraft/Steppers` (see `tests/support/renamed_stepper.hpp` for one outside `namespace ode`). Declaring its tag, at global scope, makes it usable wherever the built-in ones are, and it can be listed in a catalog of your own:

```cpp
ODECRAFT_DECLARE_STEPPER(Midpoint, mylib::Midpoint) // declares ode::tags::Midpoint

using MySteppers = ode::Catalog<ode::tags::RK45, ode::tags::BDF, ode::tags::Midpoint>;
```

# A simple example

```cpp
#include <odecraft/odecraft.hpp>

ODECRAFT_USING_MATH

using T = double;

struct Lorenz{
	
    T sigma = 10.0;
    T rho = 28.0;
    T beta = 8.0/3.0;

    /*
	Writing `auto` is the simplest way to allow for automatic differentiation
	*/
    inline void operator()(auto& dq_dt, const auto& /*t*/, const auto& q) const {
        //3D lorenz system, args = {sigma, rho, beta}
        dq_dt[0] = sigma*(q[1] - q[0]);
        dq_dt[1] = q[0]*(rho - q[2]) - q[1];
        dq_dt[2] = q[0]*q[1] - beta*q[2];
    }
};


int main(){

    using SD = ode::contracts::VectorDescriptor<3>;// Simplest (S)ystem (D)escriptor for 3D systems
    using State = std::array<T, 3>; // This SD's state type, which is also the type of its rhs

    State y0 = {1.0, 1.0, 1.0};
    // The tolerances bound the error of each coordinate, in its units, so they have the shape of
    // a state, with real elements (ode::real_state_t): here State
    State rtol = {1e-9, 1e-9, 1e-9};
    State atol = {1e-12, 1e-12, 1e-12};

    // The ODE system: generic, so its Jacobian is by automatic differentiation. It takes any state
    // of the system, for its shape (see "The ODE system")
    const auto lorenz = ode::define_generic_ode_system<T, SD>(Lorenz{}, y0);

    T min_step{0}; // no minimum
    T max_step{0}; // no maximum
    T first_step{0}; // first step, 0 to pick one automatically
    int dir = 1; // integration direction

    {
        ode::BoxedEvent<T, State> event = ode::make_precise_event<T, State>(
            "MyEvent",
            [&](T t, const State& q){
                return q[1]*sin(t) - 2; // event when y*sin(t) = 2
            },
            T{1e-10} // detection precision
        );

        ode::EventList<T, State> event_list = ode::make_event_list<T, State>(std::move(event));

        auto solver = ode::make_event_stepper<ode::tags::RK45, T, SD>(
            std::move(event_list),
            lorenz,
            T{0.0},
            y0,
            rtol, atol,
            min_step, max_step, first_step,
            dir
        );

        solver->do_advance_to_event(10000, {"MyEvent"});

        std::cout << std::setprecision(12); solver->show_state(std::cout);

        // fill `v` with the current state vector
        State v;
        solver->get_current_vector(v);

        std::cout << "Event value (should be close to 2): "
        << (v[1] * sin(solver->get_time())) << std::endl;
    }

    /*
    Integrate the augmented system of equations which doubles the system size,
    to approximate the Lyapunov exponent (~0.906)
    */

    {
        using FullState = ode::contracts::VarState<State>;

        FullState full_q0{.main = y0, .variation = {1, 0, 0}};
        FullState full_rtol{.main = rtol, .variation = rtol};
        FullState full_atol{.main = atol, .variation = atol};

        auto solver = ode::chaos::make_variational_solver<ode::tags::RK45, T, SD>(
            lorenz,
            T{0.0},
            full_q0,
            T{0.1},
            full_rtol, full_atol,
            min_step, max_step, first_step,
            dir
        );

        solver->do_advance_until(10000);

        std::cout << "\n------ Integrating augmented system ------ \n\n";
        std::cout << "Lyapunov exponent: " << solver->get_lyapunov_exponent() << "\n";
        std::cout << "Steps required: " << solver->get_step_count() << std::endl;
    }

    return 0;
}
```
