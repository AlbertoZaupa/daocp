# A Dual Active-Set Solver for OCPs

This repository implements a dual active-set solver for Quadratic Programs (QPs) with Optimal Control structure:

```math
\begin{aligned}
\underset{x, u}{\min} \quad
& \frac{1}{2} x_N^{\top} Q_N x_N + q_N^{\top} x_N \\
& \quad + \sum_{t=0}^{N-1} \left(
    \frac{1}{2}
    \begin{bmatrix} u_t \\ x_t \end{bmatrix}^{\top}
    \begin{bmatrix} R_t & S_t \\ S_t^{\top} & Q_t \end{bmatrix}
    \begin{bmatrix} u_t \\ x_t \end{bmatrix}
    + \begin{bmatrix} r_t \\ q_t \end{bmatrix}^{\top}
      \begin{bmatrix} u_t \\ x_t \end{bmatrix}
\right) \\
\text{subject to} \quad
& x_{t+1} = A_t x_t + B_t u_t + w_t,
  \quad t = 0, \ldots, N-1, \\
& u_t^{\min} \leq u_t \leq u_t^{\max},
  \quad t = 0, \ldots, N-1, \\
& x_t^{\min} \leq x_t \leq x_t^{\max},
  \quad t = 1, \ldots, N, \\
& c_t^{\min} \leq C_{u,t} u_t + C_{x,t} x_t \leq c_t^{\max},
  \quad t = 0, \ldots, N-1, \\
& c_N^{\min} \leq C_{x,N} x_N \leq c_N^{\max}, \\
& x_0 \text{ given.}
\end{aligned}
```

The solver is a C library, with only the linear algebra backend `blasfeo` as an external dependency. At the moment the solver can be used from Python (steps below), and in C from its native API. Have a look at `examples/python/di.py` to see how to formulate and solve OCPs and use DAOCP in a Model Predictive Control setting.

Our solution method is described in [this arXiv preprint](https://arxiv.org/abs/2609.33451). The underlying dual active set algorithm is heavily inspired by [DAQP](https://github.com/darnstrom/daqp). As of November 2026, DAQP's `multistage` backend implements a very similar approach to exploit OCP structure.

## Installation

These instructions describe how to install the DAOCP python wrapper. If you haven't cloned the repository yet, run:

```sh
git clone https://github.com/AlbertoZaupa/daocp.git --recurse-submodules
```

Otherwise, make sure you clone the `blasfeo` source code by running:

```sh
git submodule update --init
```

Before starting the build process, create/select a python interepreter and install
the required dependencies
```sh
pip install -r requirements.txt
```

Now you need to set the target CPU architecture for `blasfeo` to build against. A few examples:

- If you have an Apple Silicon chip: `ARMV8A_APPLE_M1`.
- If you have an Intel chip (unless quite old): `X64_INTEL_HASWELL`.
- Otherwise select `GENERIC`

You may look into `blasfeo/Makefile.rule` to see the list of available targets.
Create a `config.mk` file in the top-level directory and write the line:
`
```makefile
BLASFEO_TARGET=YOUR_TARGET
```

Now you are ready to build the solver, as well as the Python wrapper to run the examples. Simply run `make` from the top-level directory (use `make clean` if you want to delete your installation).

You can install DAOCP as a module available globally for your python interpreter by running
```sh
python -m pip install --no-build-isolation ./interfaces/python
```

## Updating a QP in Python

Use `solver.update(x0, q=None, r=None)` for an affine update. Omitted linear costs keep their current values.

To replace the full QP, pass `A`, `B`, and `R` by keyword, together with the other problem data. Optional QP inputs use their constructor defaults, so include any bounds or general constraints that define the original structure.

```python
solver.update(A=A_new, B=B_new, w=w_new, Q=Q_new, R=R_new,
              lbu=lbu_new, ubu=ubu_new, x0=x0_new)
result = solver.solve()
```

The horizon, dimensions, bound indices, constraint row structure, and slack penalties stay fixed. The caller must preserve each general inequality's state-only, input-only, or mixed classification. The solver tries to reuse the working set by default. Pass `discard_ws=True` to start with an empty working set.

## Running the examples

Examples to test and time the solver include (you can find more in `examples/python`):

- `examples/python/di.py`: standard double integrator regulation problem.
- `examples/python/atlas.py`: stabilization of a humanoid robot model.
- `examples/python/quadruped.py`: problem involving a quadruped with a manipulator installed on its back.

First make sure that you install the required Python dependencies:

```sh
pip install -r examples/python/requirements.txt
```

Then you can just run (from the top level directory):

```sh
python examples/python/di.py
```

## Benchmarks
You can find the three benchmarks described in our paper in the following repositories:
- [Atlas benchmark](https://github.com/AlbertoZaupa/icra2027_atlasbench)
- [Quadruped benchmark](https://github.com/AlbertoZaupa/dfki-quad-daocp)
- [Quadrotor benchmark](https://github.com/AlbertoZaupa/icra2027_quadbench)

## Citing DAOCP
If you find DAOCP useful, you can cite our work through
```bibtex
@article{daocp,
  title   = {{DAOCP}: a dual active set solver for optimal control problems},
  author  = {Zaupa, Alberto and Erickson, Samuel and Johansson, Mikael},
  journal = {arXiv preprint arXiv:2609.33451},
  year    = {2026},
  doi     = {10.48550/arXiv.2609.33451}
}
```