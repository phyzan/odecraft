#pragma once


#include "ndspan/core/layoutmap.hpp"
#include "odecraft/Contracts/DenseDescriptor.hpp"
#include <odecraft/DenseOde/OdeInt.hpp>
#include <odecraft/Steppers/Steppers.hpp>

namespace ode::interp {

// The System Descriptor of a streamline: its state, and its rhs, the field there, are both one
// axis, of size NDIM, or a runtime size if NDIM = 0
template<size_t NDIM>
using FieldSD = ::ode::contracts::TensorDescriptor<ndspan::Layout::C, NDIM>;

template<size_t NDIM>
using FieldState = state_t<double, FieldSD<NDIM>>;

namespace detail{

// A state of size ndim with every component set to value
template<size_t NDIM>
inline FieldState<NDIM> uniform_state(size_t ndim, double value){
    FieldState<NDIM> out(ndim);
    for (size_t i = 0; i < ndim; i++){
        out[i] = value;
    }
    return out;
}

} // namespace ode::interp::detail


// The streamline functions are virtual, so they take the stepper by its id in the catalog of the
// built-in ones, ode::Steppers, rather than by its tag: e.g. Steppers::id<tags::RK45>.
template<size_t NDIM>
struct VirtualVectorField {

    virtual ~VirtualVectorField() = default;

    virtual int ndim() const = 0;

    virtual bool contains(const double* coords) const = 0;
    
    virtual pbox::Box<OdeResult<double, FieldSD<NDIM>>> streamline(
        const double* x0,
        double length,
        double rtol,
        double atol,
        double min_step,
        double max_step,
        double stepsize,
        int direction,
        Steppers::Id method,
        bool normalized,
        const std::vector<double>& t_eval
    ) const = 0;

    virtual pbox::Box<OdeResult<double, FieldSD<NDIM>>> streamline(
        const double* x0,
        double length,
        double rtol,
        double atol,
        double min_step,
        double max_step,
        double stepsize,
        int direction,
        Steppers::Id method,
        bool normalized
    ) const = 0;

    virtual pbox::Box<ODE<double, FieldSD<NDIM>>> get_streamline_ode(
        const double* x0,
        double rtol,
        double atol,
        double min_step,
        double max_step,
        double stepsize,
        int direction,
        Steppers::Id method,
        bool normalized
    ) const = 0;

}; // class VirtualVectorField

struct EmptyVectorField {};

/// @brief The base of VectorField: it derives from the interface a vector field is reached through
/// (VirtualVectorField, or an empty class), and holds the defaults of the methods every vector
/// field must implement.
template<typename Derived, int NDIM, bool AS_VIRTUAL>
class VectorFieldHook : public std::conditional_t<AS_VIRTUAL, VirtualVectorField<NDIM>, EmptyVectorField> {

protected:

    auto interp_impl(double* /*out*/, const double* /*coords*/) const { static_assert(sizeof(Derived) == 0, "VectorFieldHook::interp_impl not implemented"); }
    auto ndim_impl() const { static_assert(sizeof(Derived) == 0, "VectorFieldHook::ndim_impl not implemented"); }
    auto contains_impl(const double* /*coords*/) const { static_assert(sizeof(Derived) == 0, "VectorFieldHook::contains_impl not implemented"); }
};


// Derived classes implement interp_impl, ndim_impl and contains_impl. Methods follow the naming
// contract in Core/BaseSolver/BaseSolver.hpp.
template<typename Derived, int NDIM, bool AS_VIRTUAL>
class VectorField : public VectorFieldHook<Derived, NDIM, AS_VIRTUAL> {


public:

    bool interp(double* out, const double* coords) const;
    int ndim() const;
    bool contains(const double* coords) const;

    void OdeFuncNorm(double* out, double t, const double* q) const;

    void OdeFunc(double* out, double t, const double* q) const;

    pbox::Box<OdeResult<double, FieldSD<NDIM>>> streamline(
        const double* x0,
        double length,
        double rtol,
        double atol,
        double min_step,
        double max_step,
        double stepsize,
        int direction,
        Steppers::Id method,
        bool normalized,
        const std::vector<double>& t_eval
    ) const;

    pbox::Box<OdeResult<double, FieldSD<NDIM>>> streamline(
        const double* x0,
        double length,
        double rtol,
        double atol,
        double min_step,
        double max_step,
        double stepsize,
        int direction,
        Steppers::Id method,
        bool normalized
    ) const;

    pbox::Box<ODE<double, FieldSD<NDIM>>> get_streamline_ode(
        const double* x0,
        double rtol,
        double atol,
        double min_step,
        double max_step,
        double stepsize,
        int direction,
        Steppers::Id method,
        bool normalized
    ) const;

protected:

    VectorField() = default;

    DEFAULT_RULE_OF_FOUR(VectorField)

}; // class VectorField

} // namespace ode::interp
