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

It also provides a flexible event detection system for runtime or compile-time event handling.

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
- C++20 compatible compiler: GCC or Clang.
- **qhull**, for Delaunay triangulation (scattered-data interpolation).
- **mpfr** and **gmp**, and their header-only `C++` wrapper [mpreal](https://github.com/advanpix/mpreal) (optional, see [below](#mpreal)).

qhull, mpfr and gmp come as prebuilt packages:

| Platform | Command |
|---|---|
| Debian / Ubuntu | `sudo apt install libqhull-dev libmpfr-dev libgmp-dev` |
| Fedora | `sudo dnf install qhull-devel mpfr-devel gmp-devel` |
| Arch | `sudo pacman -S qhull mpfr gmp` |
| macOS (Homebrew) | `brew install qhull mpfr gmp` |
| Windows (MSYS2, UCRT64 shell) | `pacman -S mingw-w64-ucrt-x86_64-qhull mingw-w64-ucrt-x86_64-mpfr mingw-w64-ucrt-x86_64-gmp` |

### mpreal

The header-only interface (`<odecraft/odecraft.hpp>`, `odecraft::odecraft`) never includes mpreal, so it builds without it: to use `mpfr::mpreal` as a scalar type, include `mpreal.h` and link MPFR and GMP in your own project. The pre-compiled `ode::crafted` library does need it, as its `mpreal_t` is built on it: it expects `mpreal.h` on the system include path, and links MPFR and GMP itself. The test suite downloads its own copy, so it needs no install.

It is a single header, so you can install it system-wide from its repository (version 3.7.2):

```bash
sudo curl -fsSL -o /usr/local/include/mpreal.h https://raw.githubusercontent.com/advanpix/mpreal/mpfrc++-3.7.2/mpreal.h
```

On Debian/Ubuntu it is also packaged, as `sudo apt install libmpfrc++-dev`. On Windows (MSYS2), download it into `/ucrt64/include` instead. To keep it elsewhere, add its directory in your own CMakeLists: `target_include_directories(odecraft_crafted SYSTEM PUBLIC /path/to/dir)`.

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
| `DEBUG` | Debug build: `-O0 -g3 -ggdb3 -fno-omit-frame-pointer -UNDEBUG` (asserts enabled), instead of the default optimized release build (`-O3 -DNDEBUG`, LTO where supported). Also triggered by `-DCMAKE_BUILD_TYPE=Debug`. |
| `ODECRAFT_BUILD_CRAFTED` | Build the API for the `ode::crafted` namespace. Defaults to `ON` when configuring odecraft directly, `OFF` when pulled in via `add_subdirectory` by another project. |
| `ODECRAFT_USE_LAZY_MPREAL` | Compile `ode::crafted`'s `mpreal_t` as `lazex::LazyType<mpfr::mpreal>` instead of plain `mpfr::mpreal`. The lazy wrapper elides temporaries in compound expressions, a large win for MPFR where every temporary is a heap allocation. **On by default**; turn it off for plain `mpfr::mpreal`. Either way the type is spelled `mpreal_t`, so nothing else in your code changes. |

For example, the `ode::crafted` namespace can be built with the following command:

```bash
cmake -S . -B build \
  -DLAZEX_MPFR_RND=MPFR_RNDN \
  -DODECRAFT_RK4_DENSE=OFF \
  -DODECRAFT_NO_WARN=ON \
  -DODECRAFT_NO_NAN_CHECK=ON \
  -DODECRAFT_USE_LAZY_MPREAL=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

See useful [options](https://github.com/phyzan/lazex#cmake-options) for the `lazex` submodule.

## Calling math functions: `ODECRAFT_USING_MATH`

Put `ODECRAFT_USING_MATH;` in every namespace of yours that calls `abs()`, `sqrt()`, `pow()` or other math functions **unqualified**.

One line per namespace, or once at global scope:

```cpp
#include <odecraft/odecraft.hpp>

ODECRAFT_USING_MATH

using T = double;

struct Lorenz{

    // The Rhs of the Lorenz system
    // Written generic with `auto` to allow for automatic differentiation
    T sigma = 10.0;
    T rho = 28.0;
    T beta = 8.0/3.0;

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

## The ODE system: `OdeSys`

Every solver takes its ODE system as its first argument, or right after its events if it has any, and its type as the template parameter `OdeSys`. Most problems need no class for it: a factory makes the system out of a callable Rhs, `rhs(out, t, q)`.

### Ready-made systems

The factories are in `<odecraft/OdeSystem/Factory.hpp>`, and differ in how the system computes its derivatives, which only the implicit steppers (BDF) and the variational solvers use:

| Factory | System | Jacobian |
|---------|--------|----------|
| `ode::define_ode_system<T, SD>(rhs, scale)` | `ode::FinDiffOdeSystem<T, SD, Rhs>` | by central finite differences |
| `ode::define_generic_ode_system<T, SD>(rhs, proto)` | `ode::GenericOdeSystem<T, SD, Rhs>` | by automatic differentiation |
| `ode::define_stiff_ode_system<T, SD>(rhs, jac, scale)` | `ode::StiffOdeSystem<T, SD, Rhs, Jac>` | the one given, `jac(J, t, q)`, which writes `J(i, j) = df_i/dq_j`. A nullable `jac` (e.g. a `std::function`) that is null falls back to finite differences |

```cpp
auto oscillator = ode::define_ode_system<T, SD>([](auto& dq_dt, const auto& /*t*/, const auto& q){
    dq_dt[0] = q[1];
    dq_dt[1] = -q[0];
}, scale);
```

The Rhs of a `GenericOdeSystem` must be written with `auto` parameters, as `Lorenz` above: it is called on dual numbers, and a static assertion says so when it cannot be. Its derivatives take no steps, so instead of a scale it takes `proto`, any state of the shape of those of the system, e.g. the initial one.

`scale` is the typical size of each coordinate, in the units of the coordinates, so it has the shape of a state with real elements (`ode::real_state_t<T, SD>`), and each of its elements must be positive. The steps of the finite differences are `dq_i = cbrt(eps) * max(scale_i, |q_i|)`, the step that balances truncation against roundoff in a central difference: the size of a coordinate is its own where it is large, and `scale_i` where it is near zero and its own tells nothing. A step is a displacement of the coordinates, so the steps `dq` are a state too.

The tolerances `rtol` and `atol` have the same shape: both bound the error of each coordinate after a step, in its units. Each element of `atol` must be positive, or the solver throws: a relative tolerance alone would allow no error at all in a coordinate that is zero. The error estimate of a step, an rhs-state, is weighed component by component by the error weight `atol_i + rtol_i * |q_i|`, a state: not to be confused with the system's `scale`, which only sets the steps of finite differences.

The Rhs and the Jacobian may throw: the exception propagates out of the stepping call, and leaves the solver stopped on its last accepted state, with the status `Interrupted`, until new initial conditions are set.

### A system of your own

An `OdeSys` is any class that derives from the interface `ode::OdeSystem<OdeSys, T, SD>` (in `<odecraft/OdeSystem/OdeSystem.hpp>`), passing itself as the first template argument. The interface holds and computes nothing. The class defines:

- `rhs(out, t, q)`, the Rhs, and `jac(J, t, q)`, its Jacobian.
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
| `ode::make_stepper<Stepper, T, SD>(ode, t0, q0, args...)` | a solver, boxed behind the interface `ode::OdeSolver` |
| `ode::make_event_stepper<Stepper, T, SD>(events, ode, t0, q0, args...)` | a solver with events, boxed behind the interface `ode::OdeEventSolver` |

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

`Catalog::from_stepper` hands the tag of an id to a generic lambda, for anything else that takes a tag. The pre-compiled `ode::crafted` interface takes its steppers by their id in `Steppers`.

Unlike an enum, the set of steppers is open. A stepper of your own is a class template, say `mylib::Midpoint<T, SD, OdeSys, typename Derived = void>`, built on `ode::BaseSolver` like those in `include/odecraft/Steppers` (see `tests/support/renamed_stepper.hpp` for one outside `namespace ode`). Declaring its tag, at global scope, makes it usable wherever the built-in ones are, and it can be listed in a catalog of your own:

```cpp
ODECRAFT_DECLARE_STEPPER(Midpoint, mylib::Midpoint) // declares ode::tags::Midpoint

using MySteppers = ode::Catalog<ode::tags::RK45, ode::tags::BDF, ode::tags::Midpoint>;
```
