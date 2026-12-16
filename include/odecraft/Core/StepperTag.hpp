#pragma once

/**
 * @file StepperTag.hpp
 * @brief What every stepper declares: its friends, the classes that call its overrides, and its tag,
 * the type it is chosen by.
 */

#include <concepts>
#include <string_view>
#include <utility>


namespace ode{

template<typename Derived, typename T, typename SD, typename OdeSys>
class BaseSolver;

template<typename Stepper, typename T, typename SD, typename OdeSys, typename Derived>
class DynamicEventStepper;

} // namespace ode


// Befriends the classes that call the protected overrides of the most derived one (see the naming
// contract in BaseSolver.hpp). Every class built on them uses it: a stepper, or a layer on top of one.
// Qualified, so that it works in any namespace: an unqualified friend class template would
// declare a new template in the enclosing namespace instead (e.g. ode::chaos::BaseSolver).
#define ODECRAFT_DERIVED_STEPPER \
    template<typename, typename, typename, typename> friend class ::ode::BaseSolver; \
    template<typename, typename, typename, typename, typename> friend class ::ode::DynamicEventStepper


/**
 * @brief Declare ode::tags::NAME, the tag of the stepper class template STEPPER.
 *
 * A tag is how a stepper is chosen: given to the factories as a template argument, e.g.
 * make_stepper<tags::RK45, T, SD>(...), for a choice at compile time, or listed in a Catalog for a
 * choice at runtime. Tags are types, so the set of steppers is open: one of your own is selectable
 * like the built-in ones once its tag is declared, and it can be put in a Catalog next to them.
 *
 * STEPPER must be a class template STEPPER<T, SD, OdeSys, Derived> built on BaseSolver, and NAME is
 * the name its solvers report through method(). The stepper need not be in `ode`, but its tag always
 * is, in ode::tags: use this at global scope, after the stepper, which it names in full, e.g.
 * ODECRAFT_DECLARE_STEPPER(Midpoint, mylib::Midpoint). Since all tags share ode::tags, two steppers
 * cannot be declared under the same NAME.
 *
 * It also declares the overload of ode::detail::stepper_tag through which a solver finds the tag
 * of its stepper, by argument-dependent lookup.
 */
#define ODECRAFT_DECLARE_STEPPER(NAME, STEPPER)                                                             \
namespace ode::tags {                                                                                       \
struct NAME {                                                                                               \
    static constexpr std::string_view name = #NAME;                                                         \
                                                                                                            \
    template<typename T, typename SD, typename OdeSys, typename Derived = void>                             \
    using type = STEPPER<T, SD, OdeSys, Derived>;                                                           \
};                                                                                                          \
}                                                                                                           \
namespace ode::detail {                                                                                     \
template<typename T, typename SD, typename OdeSys, typename Derived>                                        \
::ode::tags::NAME stepper_tag(const STEPPER<T, SD, OdeSys, Derived>*, ::ode::detail::adl_tag);              \
}


namespace ode::detail{

/// @brief Whether S is a stepper tag, such as the ones ODECRAFT_DECLARE_STEPPER declares.
template<typename S>
concept isStepper = requires {
    { S::name } -> std::convertible_to<std::string_view>;
};


// From a solver back to the tag of the stepper it is built on

struct adl_tag {};

template<typename F>
concept has_stepper_tag = requires(const F* p) { stepper_tag(p, adl_tag{}); };

template<typename F>
struct stepper_type_getter {
    using type = void;
};

template<typename F> requires has_stepper_tag<F>
struct stepper_type_getter<F> {
    using type = decltype(stepper_tag(std::declval<const F*>(), adl_tag{}));
};

} // namespace ode::detail
