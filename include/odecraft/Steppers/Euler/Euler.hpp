#pragma once

#include <odecraft/Core/BaseSolver/BaseSolver.hpp>

namespace ode{

template<typename T, typename SD, typename OdeSys, typename Derived = void>
class Euler : public BaseSolver<GetDerived<Euler<T, SD, OdeSys, Derived>, Derived>, T, SD, OdeSys>{

    ODECRAFT_DERIVED_STEPPER;
    
    using Base = BaseSolver<GetDerived<Euler<T, SD, OdeSys, Derived>, Derived>, T, SD, OdeSys>;

public:
    using State = state_t<T, SD>;
    using RhsState = rhs_t<T, SD>;
    using RealState = real_state_t<T, SD>;

    static constexpr int ERR_EST_ORDER = 1;
    static constexpr bool IS_IMPLICIT = false;

    DEFAULT_RULE_OF_FOUR(Euler)
    Euler(OdeSys ode, T t0, const State& q0, T stepsize, int dir=1);

    // Constructor signature that follows the main constructor pattern. The step is fixed, so it must be
    // given (a stepsize of 0 throws), and the limits only clamp it once, when it is set
    Euler(OdeSys ode, T t0, State q0, RealState rtol, RealState atol, T min_step=0, T max_step=0, T stepsize=0, int dir=1);

    /// @brief Same as BaseSolver::SetICs, but if no stepsize is given (0), the solver keeps the one it has.
    bool        SetICs(T t0, State y0, T stepsize = 0, int direction = 0);

protected:

    StepResult  adapt_impl(T& t_new, T& habs_new, State& q_new, const T& t, const T& habs, const State&);
    auto        local_interp_impl() const;

private:

    worker_t<RhsState> ydot_scratch_; // the rhs at the start of the step

};

} // namespace ode

ODECRAFT_DECLARE_STEPPER(Euler, ode::Euler)
