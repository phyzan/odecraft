#pragma once

#include <odecraft/Core/SolverFactory.hpp>
#include <odecraft/Core/VirtualBase.hpp>
#include <odecraft/OdeSystem/OdeSystem.hpp>
#include <odecraft/Steppers/Steppers.hpp>
#include <odecraft/Toolkit/Tools.hpp>
#include <polybox/polybox.hpp>


namespace ode{

template<typename T, typename SD>
using streamline_t = std::vector<state_t<T, SD>>;


template<typename T, typename SD, typename DynamicalSystem>
class VectorField{
    static_assert(std::is_same_v<T, value_t<T, SD>>, "The value type of the System Descriptor must be the same as the Real scalar type `T`");
public:

    VectorField(DynamicalSystem field) : ode_system_(std::move(field)) {}

    VectorField() = default;
    VectorField(const VectorField&) = delete;
    VectorField(VectorField&&) noexcept = default;
    VectorField& operator=(const VectorField&) = delete;
    VectorField& operator=(VectorField&&) noexcept = default;

    // --------------- Attributes ---------------

    template<typename... Args>
    pbox::Box<OdeSolver<T, SD>> make_stepper(Steppers::Id method, state_t<T, SD> x0, Args... args) const {
        return Steppers::make_stepper<T, SD>(method, ode_system_, T{0}, std::move(x0), std::forward<Args>(args)...);
    }

    /**
    * @brief Generate a set of streamlines that follow the vector field and cover the n-dimensional domain.
    *
    * @param xmin       Lower bounds of the domain.
    * @param xmax       Upper bounds of the domain.
    * @param min_length Minimum allowed streamline length, measured in the integration parameter `s` (see note).
    * @param max_length Maximum allowed streamline length, measured in the integration parameter `s` (see note).
    * @param ds         Spacing in `s` between output samples along each streamline. Smaller values give
    *                   smoother curves when plotting, but do not affect integration accuracy.
    * @param grid       Number of grid points along each dimension. Higher values give denser streamlines.
    * @param rtol       Relative tolerance of the integrator.
    * @param atol       Absolute tolerance of the integrator.
    * @param min_step   Minimum integration step size.
    * @param max_step   Maximum integration step size.
    * @param stepsize   Initial integration step size.
    * @param method     Numerical integration method.
    *
    * @return The generated streamlines.
    *
    * @note Streamline length is defined as the range of the integration parameter `s`, where
    *       `dx/ds = v(x)`. It equals the actual curve length only if the vector field has unit norm
    *       everywhere, under whichever norm or metric suits the problem. The field is not normalized
    *       internally, so this is the caller's responsibility. For a non-normalized field,
    *       `min_length` and `max_length` are simply bounds on the extent of `s`.
    */
    std::vector<streamline_t<T, SD>> make_streamlines(state_t<T, SD> xmin, state_t<T, SD> xmax, T min_length, T max_length, T ds, state_t<int, SD> grid, T rtol, T atol, T min_step, T max_step, T stepsize, Steppers::Id method) {

        using ST = typename SD::state_dtor;
        using State = state_t<T, SD>;
        using Index = state_t<int, SD>;

        if (max_length <= ds || max_length <= 0 || ds <= 0){
            throw std::domain_error("max_length and ds must be positive, and max_length must be greater than ds");
        }
        if (!all_true<ST>([](const int n_i){ return n_i > 1; }, grid)){
            throw std::domain_error("The grid must have at least 2 points along every element");
        }
        if (!all_true<ST>([](const T& xmin_i, const T& xmax_i){ return xmin_i < xmax_i; }, xmin, xmax)){
            throw std::domain_error("xmin must be less than xmax along every element");
        }

        real_state_t<T, SD> rtol_full, atol_full;
        State dx;
        Index i_start, i_curr;

        ST::resize_like(rtol_full, xmin);
        ST::resize_like(dx, xmin);
        ST::resize_like(i_start, xmin);
        ST::resize_like(i_curr, xmin);
        SD::state_dtor::resize_like(atol_full, xmin);

        for_each<ST>([&](T& rtol_i, const int n_i, T& dx_i, const T& xmin_i, const T& xmax_i, T& atol_i){
            rtol_i = rtol;
            atol_i = atol;
            dx_i = (xmax_i - xmin_i) / (n_i - 1);
        }, rtol_full, grid, dx, xmin, xmax, atol_full);

        pbox::Box<OdeSolver<T, SD>> solver = this->make_stepper(method,
            xmin, std::move(rtol_full), std::move(atol_full),
            min_step, max_step, stepsize, +1);

        // The cells of the grid, one flag each: whether a line went through it. A cell is found by its
        // flat index, the elements of its index in the order for_each visits them, the first slowest.
        size_t n_cells = 1;
        for_each<ST>([&n_cells](const int n_i){ n_cells *= size_t(n_i); }, grid);
        std::vector<uint8_t> is_full(n_cells, 0);
        std::vector<size_t> reached; // the cells the current line marked, by flat index

        const auto Flat = [&](const Index& idx) -> size_t {
            size_t flat = 0;
            for_each<ST>([&flat](const int i, const int n_i){
                flat = flat*static_cast<size_t>(n_i) + static_cast<size_t>(i);
            }, idx, grid);
            return flat;
        };

        // The grid point nearest x
        const auto GetIdx = [&](Index& idx, const State& x) {
            for_each<ST>([&](int& idx_i, const T& xi, const T& xmin_i, const T& dx_i){
                using std::round;
                idx_i = int(round((xi - xmin_i) / dx_i));
            }, idx, x, xmin, dx);
        };

        const auto InBounds = [&](const Index& idx){
            return all_true<ST>([](const int i, const int n_i){
                return i >= 0 && i < n_i;
            }, idx, grid);
        };

        const auto Contained = [&](const State& x){
            return all_true<ST>([](const T& xi, const T& xmin_i, const T& xmax_i){
                return xmin_i <= xi && xi <= xmax_i;
            }, x, xmin, xmax);
        };

        const int max_pts = int(max_length / ds) + 1; //per integration direction

        // Integrates from line[0] in the direction given, writing the i-th point to line[i*direction].
        // Returns the number of steps.
        const auto IntegrateDirection = [&](OdeSolver<T, SD>& stepper, T& s_total, State* line, int& n_steps_tot, const int direction) -> int {
            if (!stepper.do_set_ics(0, line[0], stepsize, direction)) {
                return 0;
            }
            int n_steps = 0;
            State q_new{line[0]};

            GetIdx(i_start, line[0]);
            while ((n_steps < max_pts) && stepper.do_advance_by(ds)){
                stepper.get_current_vector(q_new);
                GetIdx(i_curr, q_new);
                n_steps++;
                n_steps_tot++;
                line[n_steps*direction] = q_new;

                const bool same_cell = all_true<ST>([](const int i1, const int i2){
                    return i1 == i2;
                }, i_start, i_curr);

                if (!same_cell && InBounds(i_curr)){
                    const size_t cell = Flat(i_curr);
                    if (is_full[cell]){
                        break;  // Stop if cell already occupied
                    }
                    // Mark cell and record it
                    is_full[cell] = 1;
                    reached.push_back(cell);
                    i_start = i_curr;
                }

                // Outside the domain the field is zero, so the line would only stay where it is: it
                // ends on the first point past the edge
                if (!Contained(q_new)){
                    break;
                }
            }
            s_total += abs(stepper.get_time());
            return n_steps;
        };

        // The line through x0, if it is long enough. worker_line holds 2*max_pts + 1 points, the seed
        // in the middle.
        const auto GetStreamline = [&](bool& success, streamline_t<T, SD>& worker_line, const State& x0) -> streamline_t<T, SD> {
            assert((worker_line.size() == size_t(2*max_pts + 1)) && "Line array must have 2*max_pts + 1 points");

            worker_line[max_pts] = x0;
            int n_steps_tot = 0;
            T s_total = 0;
            State* const line = &worker_line[max_pts];
            reached.clear();

            IntegrateDirection(*solver, s_total, line, n_steps_tot, +1);
            const int n_steps_bwd = IntegrateDirection(*solver, s_total, line, n_steps_tot, -1);

            // if the streamline is long enough and n_steps_tot  > 1, we keep it. Its points are the
            // n_steps_bwd ones behind the seed, the seed itself and the ones ahead of it: n_steps_tot + 1
            if (s_total > min_length && n_steps_tot > 1){
                const int n_points = n_steps_tot + 1;
                const State* const first = &worker_line[max_pts - n_steps_bwd];

                // Cells were already marked during integration - just mark the initial point
                GetIdx(i_start, x0);
                if (InBounds(i_start)){
                    is_full[Flat(i_start)] = 1;
                }
                success = true;
                return streamline_t<T, SD>(first, first + n_points);
            }

            // Failed streamline - unmark the cells it marked during integration
            for (const size_t cell : reached){
                is_full[cell] = 0;
            }
            success = false;
            return {};
        };

        std::vector<streamline_t<T, SD>> streamlines;

        // Seeds a line at the grid point idx, unless a line already went through its cell
        const auto TryTrajectory = [&](streamline_t<T, SD>& worker_line, const Index& idx) {
            if (!InBounds(idx)){
                return;
            }
            State x0{xmin};
            for_each<ST>([](T& x0_i, const int i, const T& xmin_i, const T& dx_i){
                x0_i = xmin_i + i * dx_i;
            }, x0, idx, xmin, dx);

            assert(Contained(x0) && "Initial point out of bounds");
            if (!is_full[Flat(idx)]) {
                bool success;
                auto new_line = GetStreamline(success, worker_line, x0);
                if (success) {
                    streamlines.push_back(std::move(new_line));
                }
            }
        };

        // Seeding streamlines from edges working inwards (shell by shell):
        streamline_t<T, SD> line(2*max_pts + 1, xmin);

        int min_n = std::numeric_limits<int>::max();
        for_each<ST>([&min_n](const int n_i){ min_n = std::min(min_n, n_i); }, grid);
        const int max_shells = (min_n + 1) / 2;

        // Shell level: minimum distance to any boundary
        const auto ShellLevel = [&](const Index& idx) -> int {
            int min_dist = std::numeric_limits<int>::max();
            for_each<ST>([&min_dist](const int i, const int n_i){
                min_dist = std::min(min_dist, std::min(i, n_i - 1 - i));
            }, idx, grid);
            return min_dist;
        };

        // The next index of the shell's bounding box [shell, n_i - shell), the first element fastest.
        // False once all of them have been visited.
        const auto Next = [&](Index& idx, const int shell) -> bool {
            bool carry = true;
            for_each<ST>([&carry, shell](int& i, const int n_i){
                if (carry){
                    if (++i < n_i - shell){
                        carry = false;
                    } else {
                        i = shell;
                    }
                }
            }, idx, grid);
            return !carry;
        };

        Index idx;
        ST::resize_like(idx, xmin);
        for (int shell = 0; shell < max_shells; shell++) {
            // Iterate over all grid points within the current shell's bounding box
            for_each<ST>([shell](int& i){ i = shell; }, idx);
            do {
                // Only process points that are exactly on this shell boundary
                if (ShellLevel(idx) == shell) {
                    TryTrajectory(line, idx);
                }
            } while (Next(idx, shell));
        }

        return streamlines;
    }
    // ------------------------------------------

private:
    // pbox::Box<OdeSolver<T, SD>> stepper_;
    AutonomousSystemMap<T, SD, DynamicalSystem> ode_system_;
};


// marker: what to write between consecutive points of a streamline
template<typename T, typename SD>
void write_streamlines(std::ostream& out, const std::vector<streamline_t<T, SD>>& lines, std::string_view marker) {
    for (const streamline_t<T, SD>& line : lines){
        for (const state_t<T, SD>& x : line){
            SD::state_dtor::console(out, x) << marker;
        }
        out << "\n\n";
    }
}

} // namespace ode
