#pragma once


#include <cstdint>
#include <string_view>


namespace ode{

enum class StepperStatus : std::uint8_t{
    NewStep, // Stepper is running, located at a new adapted step
    BetweenSteps, // Stepper is running, located between two adapted steps
    Uninitialized, // Initial conditions not set
    BadICS, // Invalid ics (nans or infs)
    MinStep, // The tolerances need a stepsize below the minimum allowed (min_step, or machine precision)
    Diverges, // State reached nan/inf
    SingularMatrix, // The linear system of an implicit step is singular
    Interrupted, // A user function threw during a step
};


inline constexpr std::string_view status_message(StepperStatus status){
    switch (status){
        case StepperStatus::Uninitialized:
            return "Uninitialized";
        case StepperStatus::BadICS:
            return "Ics contain Nan/Inf";
        case StepperStatus::MinStep:
            return "Required stepsize is below the minimum allowed (min_step, or machine precision)";
        case StepperStatus::Diverges:
            return "Integrator diverges";
        case StepperStatus::Interrupted:
            return "Step interrupted by an exception from a user function";
        case StepperStatus::SingularMatrix:
            return "Linear system of the implicit step is singular";
        default:
            return "Running";
    }
}

} // namespace ode
