#pragma once

#include <odecraft/Toolkit/Tools.hpp>

namespace ode::interp::rgi{


template<typename T, int NDIM>
class RegularGrid{

    static_assert(NDIM >= 0, "NDIM must be non-negative");

    static constexpr ndspan::Allocation ALLOC = (NDIM == 0 ? ndspan::Allocation::Heap : ndspan::Allocation::Stack);

public:

    /*
    axes.size()     : ndim. If NDIM is known at compile time, this is checked to match NDIM in debug mode, otherwise it can be any positive integer.
    axis[i].size()  : number of grid points along axis i
    axis[i].data()  : pointer to the grid points along axis i
    */
    template<typename AxisData>
    RegularGrid(const AxisData& axes);

    int                 ndim() const;

    T                   length(int axis) const;

    const ndspan::Array1D<T, 0>&   x(int i) const;

    bool                contains(const T& x, int axis) const;

    bool                contains(const T* coords) const;

    int                 find_left_idx(const T& x, int axis) const;

    inline const auto&  data() const {return data_;}

    inline const int*   shape() const {return shape_.data();}

private:

    std::vector<ndspan::Array1D<T, 0>> data_;
    std::vector<int> shape_;
};

} // namespace ode::interp::rgi
