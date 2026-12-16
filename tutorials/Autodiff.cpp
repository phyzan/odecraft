#include <chrono>
#include <iostream>

#include <odecraft/odecraft.hpp>


using namespace ode;

using SD = contracts::VectorDescriptor<3>;
using State = std::array<double, 3>;
using RhsState = rhs_t<double, SD>; // the type of dy/dt, here the same as State
using JacMat = jacmat_t<double, SD>;

constexpr double sigma = 10.0, rho = 28.0, beta = 8.0/3.0;

// The plainest Rhs: it takes doubles only, so the Jacobian is by finite differences
struct LorenzSimple{
    void operator()(RhsState& dy_dt, double /*t*/, const State& q) const {
        dy_dt[0] = sigma*(q[1] - q[0]);
        dy_dt[1] = q[0]*(rho - q[2]) - q[1];
        dy_dt[2] = q[0]*q[1] - beta*q[2];
    }
};

// The exact Jacobian, J(i, j) = df_i/dq_j, for a StiffOdeSystem
struct LorenzJacobian{
    void operator()(JacMat& J, double /*t*/, const State& q) const {
        // written column by column: J is column-major
        J(0, 0) = -sigma;  J(1, 0) = rho - q[2];  J(2, 0) = q[1];   // d/dx
        J(0, 1) = sigma;   J(1, 1) = -1.0;        J(2, 1) = q[0];   // d/dy
        J(0, 2) = 0.0;     J(1, 2) = -q[0];       J(2, 2) = -beta;  // d/dz
    }
};

// A generic Rhs, with auto parameters, can be called on dual numbers: a GenericOdeSystem
// differentiates it exactly, which is significantly faster for BDF than finite differences
struct LorenzAutodiff{
    void operator()(auto& dy_dt, const auto& /*t*/, const auto& q) const {
        dy_dt[0] = sigma*(q[1] - q[0]);
        dy_dt[1] = q[0]*(rho - q[2]) - q[1];
        dy_dt[2] = q[0]*q[1] - beta*q[2];
    }
};


// The variational solver of a Lorenz system, and the Lyapunov exponent it computes
template<typename OdeSys>
void test_solver(OdeSys ode, const char* label) {

    using T = double;

    State y0 = {1.0, 1.0, 1.0};
    State y0_var = {1.0, 1.0, 1.0};
    State rtol = {1e-9, 1e-9, 1e-9};
    State atol = {1e-12, 1e-12, 1e-12};

    contracts::VarState<State> q0{.main=y0, .variation=y0_var};
    contracts::VarState<State> var_rtol{.main=rtol, .variation=rtol};
    contracts::VarState<State> var_atol{.main=atol, .variation=atol};

    auto solver = chaos::getVariationalSolver<ode::SolverPolicy::Static, SD>(
        tags::BDF{},
        std::move(ode),
        T{0.0}, // the scalar type is deduced from the times
        q0,
        T{0.1}, // the renormalization period
        var_rtol,
        var_atol,
        0.0,
        0.0,
        0.0,
        1
    );


    std::cout << "\n------- Running test for case: " << "\033[1m" << label << "\033[0m" << "-------" << std::endl;
    auto t_start = std::chrono::high_resolution_clock::now();
    solver.advance_until(5000);
    auto t_end = std::chrono::high_resolution_clock::now();
    std::cout << "Expected Lyapunov exponent: ~0.905\n";
    std::cout << "Computed Lyapunov exponent: " << solver.lyapunov_exponent() << "\n";
    std::cout << "Computation completed in " << "\033[1m"
              << std::chrono::duration_cast<std::chrono::duration<double>>(t_end - t_start).count()*1000
              << " ms\033[0m\n\n";
}


int main(){

    // The typical size of each coordinate, which sets the steps of any finite differences
    const State scale = {10.0, 10.0, 10.0};

    std::cout << "\n---------- Testing VariationalSolver ------------------\n" << std::endl;

    std::cout << " (This might take too long if compiled in debug mode)" << std::endl;
    test_solver(define_ode_system<double, SD>(LorenzSimple{}, scale), "Finite differences for Jacobian");
    test_solver(define_stiff_ode_system<double, SD>(LorenzSimple{}, LorenzJacobian{}, scale), "Exact Jacobian");
    // Nothing to difference, so no scale: any state will do, for its shape
    test_solver(define_generic_ode_system<double, SD>(LorenzAutodiff{}, State{}), "Automatic differentiation for Jacobian");

}

/*
g++ -std=c++20 -O3 -Iinclude -Iexternal/xdiff/include -Iexternal/xdiff/external/lazex/include -Iexternal/polybox/include -Iexternal/ndspan/include tutorials/Autodiff.cpp -o autodiff && ./autodiff
*/