# TODO

- [ ] Merge the duplicate vector field code.
- [ ] Add an error control class, so that steppers don't all need the same arguments. Euler and RK4 should not take `rtol`, `atol`, `min_step` or `max_step` in their constructors.
- [ ] Stop throwing errors and handle bad input another way, to allow for GPU support later.
- [ ] Simplify contracts, especially the jacobian descriptor.
- [ ] Remove the ode::crafted namespace, it is hard to maintain and will be mostly unused