/*
 * Copyright (c) 2026 Alberto Zaupa
 * SPDX-License-Identifier: MIT
 * See LICENSE in the project root for license information.
 */

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <string>
#include <stdexcept>
#include <iostream>
#include <limits>
extern "C" {
    #include <daocp.h>
    #include <internal.h>
}

namespace py = pybind11;
using Array = py::array_t<f64, py::array::c_style | py::array::forcecast>;
using vecu32 = std::vector<u32>;
using vecf64 = std::vector<f64>;
constexpr f64 f64INFINITY = std::numeric_limits<f64>::infinity();

const f64* retain_data(std::vector<Array>& owners, const Array& array) {
    owners.push_back(array);
    return array.data();
}

bool check_symm(const f64* matrix, u32 n) {
    f64 scale = 1.0;
    for (u32 i = 0; i < n * n; ++i) {
        if (!std::isfinite(matrix[i])) return false;
        scale = std::max(scale, std::abs(matrix[i]));
    }
    const f64 tolerance = 1e-10 * scale;
    for (u32 row = 0; row < n; ++row)
        for (u32 column = 0; column < row; ++column)
            if (std::abs(matrix[row * n + column] - matrix[column * n + row]) >
                tolerance)
                return false;
    return true;
}

bool check_spd(const f64* matrix, u32 n, f64 regularization) {
    std::vector<f64> L(static_cast<size_t>(n) * n, 0.0);
    for (u32 row = 0; row < n; ++row) {
        for (u32 column = 0; column <= row; ++column) {
            f64 value = matrix[row * n + column];
            if (row == column) value += regularization;
            for (u32 k = 0; k < column; ++k)
                value -= L[row * n + k] * L[column * n + k];
            if (row == column) {
                if (!std::isfinite(value) || value <= 0.0) return false;
                L[row * n + column] = std::sqrt(value);
            } else {
                L[row * n + column] = value / L[column * n + column];
            }
        }
    }
    return true;
}

std::tuple<u32, u32> validate_and_parse_bounds(
    Array &l, Array &u, Array &Z_in, Array &z_in,
    vecf64 &Z_out, vecf64 &z_out, vecu32 &idxb, vecu32 &idxe, u32 n
) {
    if (l.ndim() != 1)
        throw py::value_error("bounds must be described as 1D numpy arrays");
    if (u.ndim() != 1)
        throw py::value_error("bounds must be described as 1D numpy arrays");
    if (Z_in.ndim() != 1)
        throw py::value_error("slacks must be described as 1D numpy arrays");
    if (z_in.ndim() != 1)
        throw py::value_error("slacks must be described as 1D numpy arrays");

    u32 nb_tentative = l.shape(0);
    if (nb_tentative != n || u.shape(0) != n)
        throw py::value_error("bounds must size equal to the number of variables/constraints.");
    if (Z_in.shape(0) != n || z_in.shape(0) != n)
        throw py::value_error("slack penalties must have size equal to the number of bounds.");
 
    const f64* l_data = l.data();
    const f64* u_data = u.data();
    const f64* Z_data = Z_in.data();
    const f64* z_data = z_in.data();
    u32 nb = 0;
    u32 ne = 0;
    for (u32 i=0; i<nb_tentative; ++i) 
        if (l_data[i] != -f64INFINITY || u_data[i] != f64INFINITY) {
            if (l_data[i] == f64INFINITY)
                throw py::value_error("lower bounds cannot be +oo");
            if (u_data[i] == -f64INFINITY)
                throw py::value_error("upper bounds cannot be -oo");
            if (l_data[i] > u_data[i])
                throw py::value_error("lower bounds must be < than upper bounds.");
            if ((Z_data[i] == f64INFINITY || z_data[i] == f64INFINITY) && u_data[i] - l_data[i] == 0.0) {
                    idxe.push_back(i);
                    ++ne;
            } else {
                if (Z_data[i] <= 0.0)
                    throw py::value_error("quadratic slack penalties must be positive");
                if (z_data[i] < 0.0)
                    throw py::value_error("linear slack penalties must be non-negative");
                Z_out.push_back(1 / Z_data[i]); // Store the inverse of quadratic penalties
                z_out.push_back(z_data[i]);
                idxb.push_back(i);
                ++nb;
            }
        }
    return std::tuple<u32, u32>(nb, ne);
}

void validate_cost_data(
    std::vector<Array> &owned_data,
    py::object RSQ, std::string name, 
    u32 rows, u32 cols, bool is_vector,
    bool required, bool symm, bool spd, 
    std::vector<const f64*> &dst, u32 len
) {
    Array RSQ_input = Array::ensure(RSQ);
    if (required && RSQ.is_none()) throw py::value_error(name + " must be provided.");
    if (!RSQ_input) {
        if (!is_vector) throw py::value_error(name + " must be either a 2D matrix, a list, or a 3D matrix");
        else throw py::value_error(name + " must be either a vector, a list, or a 2D matrix");
    }

    if (RSQ.is_none()) for (u32 t=0; t<len; ++t) dst[t] = NULL;
    else if ((!is_vector && RSQ_input.ndim() == 2) || (is_vector && RSQ_input.ndim()==1)) { // Single matrix/vector case
        if (!is_vector) {
            if (RSQ_input.shape(0) != rows || RSQ_input.shape(1) != cols)
                throw py::value_error(name + " has incorrect dimensions");
        } else {
            if (RSQ_input.shape(0) != rows) throw py::value_error(name + " has incorrect dimensions"); 
        }
        const f64* data = retain_data(owned_data, RSQ_input);
        if (symm && !check_symm(data, rows)) throw py::value_error(name + " must be symmetric.");
        if (spd && !check_spd(data, rows, -1e-16)) throw py::value_error(name + " must be positive definite.");
        for (u32 t=0; t<len; ++t) dst[t] = data;
    } else if ((!is_vector && RSQ_input.ndim() == 3) || (is_vector && RSQ_input.ndim() == 2)) { // List of matrices/vectors
        py::sequence RSQ_list = py::reinterpret_borrow<py::sequence>(RSQ);
        if (!(py::len(RSQ_list) == len)) throw py::value_error(name + " should be a list of length " + std::to_string(len));

        for (u32 t=0; t<len; ++t) {
            Array RSQ_input = Array::ensure(RSQ_list[t]);
            if (!is_vector) {
            if (RSQ_input.shape(0) != rows || RSQ_input.shape(1) != cols)
                throw py::value_error(name + " has incorrect dimensions");
            } else {
                if (RSQ_input.shape(0) != rows) throw py::value_error(name + " has incorrect dimensions"); 
            }
            const f64* data = retain_data(owned_data, RSQ_input);
            if (symm && !check_symm(data, rows)) throw py::value_error(name + " must be symmetric.");
            if (spd && !check_spd(data, rows, -1e-16)) throw py::value_error(name + " must be positive definite.");
            dst[t] = data; 
        }
    } else throw py::value_error(name + " has incorrect dimensions");
}

void update_field(
    std::vector<Array> &owned_data, py::object &field, 
    std::string name, u32 base_dims, std::vector<const f64*> &ptr_list,
    u32 rows, u32 cols, bool check_rows, bool check_cols,
    u32 list_start, u32 list_len
) {
    Array input = Array::ensure(field);
    if (!input || (!field.is_none() && input.ndim() != base_dims && input.ndim() != base_dims+1))
        throw py::value_error(name + " must be either a " + std::to_string(base_dims) + "-D array or a list of such.");
    if (field.is_none()) for (u32 t=list_start; t<list_len; ++t) ptr_list[t] = NULL;
    else if (input.ndim() == base_dims) {
        if ((check_rows && input.shape(0) != rows) || (check_cols && input.shape(1) != cols))
                throw py::value_error(name + " has incorrect dimensions."); 
        const f64* data = retain_data(owned_data, input);
        for (u32 t=list_start; t<list_len; ++t) ptr_list[t] = data;
    } else {
        py::sequence input_list = py::reinterpret_borrow<py::sequence>(input);
        if (!(py::len(input_list) == list_len-list_start)) throw py::value_error(name + " should be a list of length " + std::to_string(list_len-list_start));
        for (u32 t=list_start; t<list_len; ++t) {
            Array input_t = Array::ensure(input_list[t-list_start]);
            if ((check_rows && input_t.shape(0) != rows) || (check_cols && input_t.shape(1) != cols))
                throw py::value_error(name + " has incorrect dimensions.");
            ptr_list[t] = retain_data(owned_data, input_t);
        }
    }
}

template <typename T_dst, typename T_src=T_dst>
void nested_vector2pointer_vector(std::vector<T_dst*> &dst, std::vector<std::vector<T_src>> &src) {
    dst.reserve(src.size());
    for (u32 i=0; i<src.size(); ++i) dst.push_back((T_dst*) src[i].data());
}

struct SolveInfo {
    std::string status;
    u32 iters;
    f64 solve_time;
};

struct SolveResult {
    py::array x;
    py::array u;
    py::array lam_bx;
    py::array lam_bu;
    py::list lam_g;
    py::array pi;
    SolveInfo info;
};

const char* status_string(daocp_status status) {
    switch (status) {
        case DAOCP_SOLVED: return "SOLVED";
        case DAOCP_INFEASIBLE: return "INFEASIBLE";
        case DAOCP_MAX_ITER: return "MAX_ITER";
        case DAOCP_ILL_CONDITIONED: return "ILL_CONDITIONED";
        default: return "UNKNOWN";
    }
}

class OCPsolver {
public:
    f64 setup_time;
    
    OCPsolver(py::object A, py::object B, py::object w,
              py::object Q, py::object R, py::object S,
              py::object q, py::object r,
              py::object lbx, py::object ubx,
              py::object lbu, py::object ubu,
              py::object C, py::object c_l, py::object c_u,
              py::object x0, u32 N, py::object max_iter,
              py::object greedy, py::object pr_tol, py::object du_tol,
              py::object Zbx, py::object Zbu, py::object Zg,
              py::object zbx, py::object zbu, py::object zg,
              bool check_cost, bool detect_constr_sparsity)
    {   
        /**** PARSE ARGUMENTS ****/
        daocp_args_set_default(&args);
        if (!max_iter.is_none()) args.max_iter = max_iter.cast<u32>();
        if (!greedy.is_none() && greedy.cast<bool>()) args.selection = DAOCP_SELECT_GREEDY;
        if (!pr_tol.is_none() && pr_tol.cast<f64>()) args.primal_tol = pr_tol.cast<f64>();
        if (!du_tol.is_none() && du_tol.cast<f64>()) args.dual_tol = du_tol.cast<f64>();
        if (!N || !args.max_iter)
            throw py::value_error("N and max_iter must be positive");
        if (!std::isfinite(args.primal_tol) || !std::isfinite(args.dual_tol) || args.primal_tol <= 0 || args.dual_tol <= 0)
            throw py::value_error("pr_tol and du_tol must be finite and positive");
        
        /**** Initialize vector members ****/
        idxbx.resize(N+1); idxbxe.resize(N+1);
        idxbu.resize(N); idxbue.resize(N); idxg.resize(N+1);
        idxge.resize(N+1); nbxe.resize(N+1); nbue.resize(N); nge.resize(N+1);
        A_ptr.resize(N); B_ptr.resize(N); w_ptr.resize(N);
        R_ptr.resize(N); S_ptr.resize(N); Q_ptr.resize(N+1);
        r_ptr.resize(N); q_ptr.resize(N+1);
        lbx_ptr.resize(N+1); ubx_ptr.resize(N+1);
        lbu_ptr.resize(N+1); ubu_ptr.resize(N+1);
        C_ptr.resize(N+1); cl_ptr.resize(N+1); cu_ptr.resize(N+1);
        Zbx_parsed.resize(N+1); Zbu_parsed.resize(N+1); 
        Zg_parsed.resize(N+1); zbx_parsed.resize(N+1); 
        zbu_parsed.resize(N+1); zg_parsed.resize(N+1); 
        C_rows.resize(N+1);

        /**** NP ARRAYS TO KEEP ALIVE UNTIL THE CONSTRUCTOR RETURNS ****/
        // This is only necessary because the arguments are py::object,
        // and are (possibly) converted to continuous f64 arrays inside
        // this constructor. We therefore in general need to preserve
        // the result of Array::ensure().
        std::vector<Array> owned_data;

        /**** PARSE DYNAMICS ****/
        Array A_input = Array::ensure(A);
        Array B_input = Array::ensure(B);
        if (A.is_none() || !A_input || (A_input.ndim() != 2 && A_input.ndim() != 3))
            throw py::value_error("A must be a matrix or a list of matrices");
        if (B.is_none() || !B_input || (B_input.ndim() != 2 && B_input.ndim() != 3))
            throw py::value_error("B must be a matrix or a list of matrices");
        if ((A_input.ndim()==3 && A_input.shape(0)!=N) || (B_input.ndim()==3 && B_input.shape(0)!=N))
            throw py::value_error("A and B must be N-long lists");
        const py::ssize_t state_dim = A_input.shape(A_input.ndim() - 1);
        const py::ssize_t input_dim = B_input.shape(B_input.ndim() - 1);
        if (state_dim == 0) throw py::value_error("nx must be nonzero");
        if (input_dim == 0) throw py::value_error("nu must be nonzero");
        if (A_input.shape(A_input.ndim() - 2) != state_dim)
            throw py::value_error("A must be square at every stage");
        if (B_input.shape(B_input.ndim() - 2) != state_dim)
            throw py::value_error("B must have the same number of rows as A at every stage");
        const u32 nx = static_cast<u32>(state_dim);
        const u32 nu = static_cast<u32>(input_dim);
        // Read A
        if (A_input.ndim() == 2) {
           const f64* A_data = retain_data(owned_data, A_input);
           for (u32 t=0; t<N; ++t) A_ptr[t] = A_data;
        } else {
            py::sequence A_list = py::reinterpret_borrow<py::sequence>(A);
            for (u32 t=0; t<N; ++t) A_ptr[t] = retain_data(owned_data, Array::ensure(A_list[t]));
        }
        // Read B
        if (B_input.ndim() == 2) {
            const f64* B_data = retain_data(owned_data, B_input);
            for (u32 t=0; t<N; ++t) B_ptr[t] = B_data;
        } else {
            py::sequence B_list = py::reinterpret_borrow<py::sequence>(B);
            for (u32 t=0; t<N; ++t) B_ptr[t] = retain_data(owned_data, Array::ensure(B_list[t]));
        }
        // Read w
        if (w.is_none()) for (u32 t=0; t<N; ++t) w_ptr[t] = NULL;
        else {
            Array w_input = Array::ensure(w);
            if (!w_input) throw py::value_error("w must be either a 1D numpy array, a list or a 2D numpy array");

            if (w_input.ndim() == 1) {
                if (w_input.shape(0) != nx) throw py::value_error("w must be (nx,)");
                const f64* w_data = retain_data(owned_data, w_input);
                for (u32 t=0; t<N; ++t) w_ptr[t] = w_data;
            } else if (w_input.ndim() == 2) {
                py::sequence w_list = py::reinterpret_borrow<py::sequence>(w);
                if (!(py::len(w_list) == N)) throw py::value_error("w should be a list of length " + std::to_string(N));
                for (u32 t=0; t<N; ++t) {
                    Array w_input = Array::ensure(w_list[t]);
                    if (w_input.shape(0) != nx) throw py::value_error("w must be (nx,)");
                    w_ptr[t] = retain_data(owned_data, w_input);
                }
            } else throw py::value_error("w has incorrect dimensions");
        }

        /**** DIMENSIONS ****/
        dims_mem = (u32*) malloc((
            6*(N+1) // nx, nbx, ne, ng, nu, nbu
        )*sizeof(u32));
        dims.N = N;
        dims.nx = dims_mem;
        dims.nu = dims.nx + N+1; dims.nu[N] = 0;
        dims.nbx = dims.nu + N+1;
        dims.nbu = dims.nbx + N+1; dims.nbu[N] = 0;
        dims.ng = dims.nbu + N+1;
        dims.ne = dims.ng + N+1; 
        for (u32 t=0; t<N+1; ++t) dims.nx[t] = nx;
        for (u32 t=0; t<N; ++t) dims.nu[t] = nu;
        
        /**** PARSE COST ****/
        /*********** 
        CURRENTLY NO COST VALIDATION IS PERFORMED, EXCEPT FOR REQUIRING
        SYMMETRY AND R TO BE POSITIVE DEFINITE. 
        PROPER COST VALIDATION WOULD REQUIRE CHECKING THAT THE SCHUR 
        COMPLEMENTS R[t] + B[t]'P[t+1]B[t] ARE POSITIVE DEFINITE. 
        WE'LL SOON DO THAT.
        ************/
        validate_cost_data(owned_data, R, "R", nu, nu, false, true, true, check_cost, R_ptr, N);
        validate_cost_data(owned_data, Q, "Q", nx, nx, false, false, true, false, Q_ptr, N+1);
        validate_cost_data(owned_data, S, "S", nx, nu, false, false, false, false, S_ptr, N);
        validate_cost_data(owned_data, r, "r", nu, 0, true, false, false, false, r_ptr, N);
        validate_cost_data(owned_data, q, "q", nx, 0, true, false, false, false, q_ptr, N+1);
        
        /**** PARSE STATE BOUNDS ****/
        dims.nbx[0] = dims.ne[0] = 0;
        Array lbx_check = Array::ensure(lbx);
        if (!lbx.is_none() && lbx_check && lbx_check.ndim() == 1) { // lbx is a single array 
            Array ubx_check = Array::ensure(ubx);
            if (!ubx_check || ubx_check.ndim() != 1)
                throw py::value_error("when lbx is specified as a single numpy array, so must be ubx");
            // Check that slack penalties are valid objects.
            Array Zbx_check = Array::ensure(Zbx);
            Array zbx_check = Array::ensure(zbx);
            if (!Zbx_check || (Zbx_check.ndim() != 1 && !Zbx.is_none()))
                throw py::value_error("Invalid Zbx.");
            if (!zbx_check || (zbx_check.ndim() != 1 && !zbx.is_none()))
                throw py::value_error("Invalid zbx.");

            // Default initialization for the slacks
            Array Zbx_default(nx);
            std::fill(Zbx_default.mutable_data(), Zbx_default.mutable_data()+nx, f64INFINITY);
            Array zbx_default(nx);
            std::fill(zbx_default.mutable_data(), zbx_default.mutable_data()+nx, 0.0);
            
            auto nbne_tuple = validate_and_parse_bounds(
                lbx_check, ubx_check, Zbx.is_none() ? Zbx_default : Zbx_check, 
                zbx.is_none() ? zbx_default : zbx_check, 
                Zbx_parsed[1], zbx_parsed[1], idxbx[1], idxbxe[1], nx
            );
            u32 nbx = std::get<0>(nbne_tuple);
            u32 nbxe = std::get<1>(nbne_tuple);
            
            for (u32 t=1; t<N+1; ++t) this->nbxe[t] = nbxe;
            for (u32 t=1; t<N+1; ++t) dims.nbx[t] = nbx;
            for (u32 t=1; t<N+1; ++t) dims.ne[t] = nbxe;
            for (u32 t=2; t<N+1; ++t) {
                idxbx[t] = idxbx[1]; idxbxe[t] = idxbxe[1];
                Zbx_parsed[t] = Zbx_parsed[1]; zbx_parsed[t] = zbx_parsed[1];
            }
            lbx_ptr[0] = ubx_ptr[0] = NULL;
            const f64* lbx_data = retain_data(owned_data, lbx_check);
            const f64* ubx_data = retain_data(owned_data, ubx_check);
            for (u32 t=1; t<N+1; ++t) {
                lbx_ptr[t] = lbx_data;   
                ubx_ptr[t] = ubx_data;
            }
        } else if (!lbx.is_none()) { // lbx is a list
            if (!py::isinstance<py::sequence>(lbx))
                throw py::value_error("lbx must be either a single numpy array or a list.");
            if (!py::isinstance<py::sequence>(ubx))
                throw py::value_error("when lbx is specified as a list, so must be ubx");
            if (!Zbx.is_none() && !py::isinstance<py::sequence>(Zbx))
                throw py::value_error("quadratic slack penalties are specified incorrectly");
            if (!zbx.is_none() && !py::isinstance<py::sequence>(zbx))
                throw py::value_error("linear slack penalties are specified incorrectly");

            // Check consistency of bounds
            py::sequence lbx_list = py::reinterpret_borrow<py::sequence>(lbx);
            py::sequence ubx_list = py::reinterpret_borrow<py::sequence>(ubx);
            if (py::len(lbx_list) != N)
                throw py::value_error("lbx must be a list of N numpy arrays.");
            if (py::len(ubx_list) != N)
                throw py::value_error("ubx must be a list of N numpy arrays.");
            // Check consistency of slack penalty vectors (if provided)
            py::sequence Zbx_list;
            py::sequence zbx_list;
            if (!Zbx.is_none())
                Zbx_list = py::reinterpret_borrow<py::sequence>(Zbx);
            if (!zbx.is_none())
                zbx_list = py::reinterpret_borrow<py::sequence>(zbx);
            if (!Zbx.is_none() && py::len(Zbx_list) != N)
                throw py::value_error("Zbx must be a list of N numpy arrays.");
            if (!zbx.is_none() && py::len(zbx_list) != N)
                throw py::value_error("zbx must be a list of N numpy arrays.");
            // Default values for Zbx and zbx
            Array Zbx_default(nx);
            std::fill(Zbx_default.mutable_data(), Zbx_default.mutable_data()+nx, f64INFINITY);
            Array zbx_default(nx);
            std::fill(zbx_default.mutable_data(), zbx_default.mutable_data()+nx, 0.0);

            for (u32 t=0; t<N; ++t) {
                Array lbx_check = Array::ensure(lbx_list[t]);
                Array ubx_check = Array::ensure(ubx_list[t]);
                if (!lbx_check || !ubx_check)
                    throw py::value_error("lbx and ubx must be a list of numpy arrays.");
                Array Zbx_in = Zbx.is_none() ? Zbx_default : Array::ensure(Zbx_list[t]);
                Array zbx_in = zbx.is_none() ? zbx_default : Array::ensure(zbx_list[t]);
                if ((!Zbx.is_none() && !Zbx_in) || (!zbx.is_none() && !zbx_in))
                    throw py::value_error("Zbx and zbx must be a list a numpy arrays.");

                auto nbne_tuple = validate_and_parse_bounds(
                    lbx_check, ubx_check, Zbx_in, zbx_in,
                    Zbx_parsed[t+1], zbx_parsed[t+1], idxbx[t+1], idxbxe[t+1], nx
                );
                dims.nbx[t+1] = std::get<0>(nbne_tuple);
                dims.ne[t+1] = this->nbxe[t+1] = std::get<1>(nbne_tuple);
                lbx_ptr[t+1] = retain_data(owned_data, lbx_check);
                ubx_ptr[t+1] = retain_data(owned_data, ubx_check);
            }
            lbx_ptr[0] = ubx_ptr[0] = NULL;
        } else {
            if (!ubx.is_none())
                throw py::value_error("If lbx is unspecified, so must be ubx.");
            for (u32 t=1; t<N+1; ++t) {
                dims.nbx[t] = 0;
                dims.ne[t] = 0;
            }
        }

        /**** PARSE INPUT BOUNDS ****/
        Array lbu_check = Array::ensure(lbu);
        if (!lbu.is_none() && lbu_check && lbu_check.ndim() == 1) { // lbu is a single array 
            Array ubu_check = Array::ensure(ubu);
            if (!ubu_check || ubu_check.ndim() != 1)
                throw py::value_error("when lbu is specified as a single numpy array, so must be ubu");
            // Check that slack penalties are valid objects.
            Array Zbu_check = Array::ensure(Zbu);
            Array zbu_check = Array::ensure(zbu);
            if (!Zbu_check || (Zbu_check.ndim() != 1 && !Zbu.is_none()))
                throw py::value_error("Invalid Zbu.");
            if (!zbu_check || (zbu_check.ndim() != 1 && !zbu.is_none()))
                throw py::value_error("Invalid zbu.");

            // Default initialization for the slacks
            Array Zbu_default(nu);
            std::fill(Zbu_default.mutable_data(), Zbu_default.mutable_data()+nu, f64INFINITY);
            Array zbu_default(nu);
            std::fill(zbu_default.mutable_data(), zbu_default.mutable_data()+nu, 0.0);
            
            auto nbne_tuple = validate_and_parse_bounds(
                lbu_check, ubu_check, Zbu.is_none() ? Zbu_default : Zbu_check, 
                zbu.is_none() ? zbu_default : zbu_check, 
                Zbu_parsed[0], zbu_parsed[0], idxbu[0], idxbue[0], nu
            );
            u32 nbu = std::get<0>(nbne_tuple);
            u32 nbue = std::get<1>(nbne_tuple);
            
            for (u32 t=0; t<N; ++t) this->nbue[t] = nbue;
            for (u32 t=0; t<N; ++t) dims.nbu[t] = nbu;
            for (u32 t=0; t<N; ++t) dims.ne[t] += nbue;
            for (u32 t=1; t<N; ++t) {
                idxbu[t] = idxbu[0]; idxbue[t] = idxbue[0];
                Zbu_parsed[t] = Zbu_parsed[0]; zbu_parsed[t] = zbu_parsed[0];
            }
            const f64* lbu_data = retain_data(owned_data, lbu_check);
            const f64* ubu_data = retain_data(owned_data, ubu_check);
            for (u32 t=0; t<N; ++t) {
                lbu_ptr[t] = lbu_data;
                ubu_ptr[t] = ubu_data;
            }
        } else if (!lbu.is_none()) { // lbu is a list
            if (!py::isinstance<py::sequence>(lbu))
                throw py::value_error("lbu must be either a single numpy array or a list.");
            if (!py::isinstance<py::sequence>(ubu))
                throw py::value_error("when lbu is specified as a list, so must be ubu");
            if (!Zbu.is_none() && !py::isinstance<py::sequence>(Zbu))
                throw py::value_error("quadratic slack penalties are specified incorrectly");
            if (!zbu.is_none() && !py::isinstance<py::sequence>(zbu))
                throw py::value_error("linear slack penalties are specified incorrectly");

            // Check consistency of bounds
            py::sequence lbu_list = py::reinterpret_borrow<py::sequence>(lbu);
            py::sequence ubu_list = py::reinterpret_borrow<py::sequence>(ubu);
            if (py::len(lbu_list) != N)
                throw py::value_error("lbu must be a list of N numpy arrays.");
            if (py::len(ubu_list) != N)
                throw py::value_error("ubu must be a list of N numpy arrays.");
            // Check consistency of slack penalty vectors (if provided)
            py::sequence Zbu_list;
            py::sequence zbu_list;
            if (!Zbu.is_none())
                Zbu_list = py::reinterpret_borrow<py::sequence>(Zbu);
            if (!zbu.is_none())
                zbu_list = py::reinterpret_borrow<py::sequence>(zbu);
            if (!Zbu.is_none() && py::len(Zbu_list) != N)
                throw py::value_error("Zbu must be a list of N numpy arrays.");
            if (!zbu.is_none() && py::len(zbu_list) != N)
                throw py::value_error("zbu must be a list of N numpy arrays.");
            // Default values for Zbu and zbu
            Array Zbu_default(nu);
            std::fill(Zbu_default.mutable_data(), Zbu_default.mutable_data()+nu, f64INFINITY);
            Array zbu_default(nu);
            std::fill(zbu_default.mutable_data(), zbu_default.mutable_data()+nu, 0.0);

            for (u32 t=0; t<N; ++t) {
                Array lbu_check = Array::ensure(lbu_list[t]);
                Array ubu_check = Array::ensure(ubu_list[t]);
                if (!lbu_check || !ubu_check)
                    throw py::value_error("lbu and ubu must be a list of numpy arrays.");
                Array Zbu_in = Zbu.is_none() ? Zbu_default : Array::ensure(Zbu_list[t]);
                Array zbu_in = zbu.is_none() ? zbu_default : Array::ensure(zbu_list[t]);
                if ((!Zbu.is_none() && !Zbu_in) || (!zbu.is_none() && !zbu_in))
                    throw py::value_error("Zbu and zbu must be a list a numpy arrays.");

                auto nbne_tuple = validate_and_parse_bounds(
                    lbu_check, ubu_check, Zbu_in, zbu_in,
                    Zbu_parsed[t], zbu_parsed[t], idxbu[t], idxbue[t], nu
                );
                dims.nbu[t] = std::get<0>(nbne_tuple);
                dims.ne[t] += this->nbue[t] = std::get<1>(nbne_tuple);
                lbu_ptr[t] = retain_data(owned_data, lbu_check);
                ubu_ptr[t] = retain_data(owned_data, ubu_check);
            }
        } else {
            if (!ubu.is_none())
                throw py::value_error("If lbu is unspecified, so must be ubu.");
            for (u32 t=0; t<N; ++t) dims.nbu[t] = 0;
        }

        /**** PARSE GENERAL CONSTRAINTS (must be provided as list) ****/
        Array cl_check = Array::ensure(c_l);
        if (!c_l.is_none()) {
            if (!py::isinstance<py::sequence>(c_l))
                throw py::value_error("c_l must be a list of 1D arrays.");
            if (!py::isinstance<py::sequence>(c_u))
                throw py::value_error("c_u must be a list of 1D arrays.");
            if (!py::isinstance<py::sequence>(C))
                throw py::value_error("C must be a list of 2D arrays.");
            if (!Zg.is_none() && !py::isinstance<py::sequence>(Zg))
                throw py::value_error("quadratic slack penalties are specified incorrectly");
            if (!zg.is_none() && !py::isinstance<py::sequence>(zg))
                throw py::value_error("linear slack penalties are specified incorrectly");

            // Check consistency of bounds
            py::sequence cl_list = py::reinterpret_borrow<py::sequence>(c_l);
            py::sequence cu_list = py::reinterpret_borrow<py::sequence>(c_u);
            py::sequence C_list = py::reinterpret_borrow<py::sequence>(C);
            if (py::len(cl_list) != N+1)
                throw py::value_error("c_l must be a list of N+1 numpy arrays.");
            if (py::len(cu_list) != N+1)
                throw py::value_error("c_u must be a list of N+1 numpy arrays.");
            if (py::len(C_list) != N+1)
                throw py::value_error("C must be a list of N+1 numpy arrays.");
            // Check consistency of slack penalty vectors (if provided)
            py::sequence Zg_list;
            py::sequence zg_list;
            if (!Zg.is_none())
                Zg_list = py::reinterpret_borrow<py::sequence>(Zg);
            if (!zg.is_none())
                zg_list = py::reinterpret_borrow<py::sequence>(zg);
            if (!Zg.is_none() && py::len(Zg_list) != N+1)
                throw py::value_error("Zg must be a list of N+1 numpy arrays.");
            if (!zg.is_none() && py::len(zg_list) != N+1)
                throw py::value_error("zg must be a list of N+1 numpy arrays.");
            // Calculate the maximum number of general constraints per stage
            u32 ng_max = 0;
            for (u32 t=0; t<N+1; ++t) {
                Array tmp = Array::ensure(C_list[t]);
                if (!tmp || tmp.ndim() != 2 || tmp.shape(1) != (t!=0 ? nx : 0)+(t!=N ? nu : 0)) 
                    throw py::value_error("C must be a list of 2D arrays where C[0] has nu columns, C[N] has nx columns and the remaining have nx+nu columns");
                if (tmp.shape(0) > ng_max) ng_max = tmp.shape(0);
            }
            // Default values for Zg and zg
            Array Zg_default(ng_max);
            std::fill(Zg_default.mutable_data(), Zg_default.mutable_data()+ng_max, f64INFINITY);
            Array zg_default(ng_max);
            std::fill(zg_default.mutable_data(), zg_default.mutable_data()+ng_max, 0.0);

            for (u32 t=0; t<N+1; ++t) {
                Array cl_check = Array::ensure(cl_list[t]);
                Array cu_check = Array::ensure(cu_list[t]);
                Array C_check = Array::ensure(C_list[t]); // Already checked
                if (!cl_check || !cu_check)
                    throw py::value_error("c_l, c_u and C must be a list of numpy arrays.");
                u32 ng = C_rows[t] = C_check.shape(0);
                
                // If necessary, create a slice from Zg_default, zg_default
                Array Zg_in, zg_in;
                if (!Zg.is_none()) Zg_in = Array::ensure(Zg_list[t]);
                else {
                    auto info = Zg_default.request();
                    Zg_in = Array(
                        {ng},                                      // Shape
                        {info.strides[0]},                         // Strides in bytes
                        static_cast<f64*>(info.ptr),               // Data
                        Zg_default                                 // Base object
                    );
                }
                if (!zg.is_none()) zg_in = Array::ensure(zg_list[t]);
                else {
                    auto info = zg_default.request();
                    zg_in = Array(
                        {ng},                                      // Shape
                        {info.strides[0]},                         // Strides in bytes
                        static_cast<f64*>(info.ptr),               // Data
                        zg_default                                 // Base object
                    );
                }

                // Validation
                if ((!Zg.is_none() && !Zg_in) || (!zg.is_none() && !zg_in))
                    throw py::value_error("Zg and zg must be a list a numpy arrays.");

                auto nbne_tuple = validate_and_parse_bounds(
                    cl_check, cu_check, Zg_in, zg_in,
                    Zg_parsed[t], zg_parsed[t], idxg[t], idxge[t], ng
                );
                dims.ng[t] = std::get<0>(nbne_tuple);
                dims.ne[t] += this->nge[t] = std::get<1>(nbne_tuple);
                C_ptr[t] = retain_data(owned_data, C_check);
                cl_ptr[t] = retain_data(owned_data, cl_check);
                cu_ptr[t] = retain_data(owned_data, cu_check);
            }
        } else {
            if (!c_u.is_none())
                throw py::value_error("If c_l is unspecified, so must be c_u.");
            if (!C.is_none())
                throw py::value_error("C matrices were supplied with no upper-lower bounds.");
            for (u32 t=0; t<N+1; ++t) dims.ng[t] = 0;
        }

        /**** PARSE x0 ****/
        if (x0.is_none()) {
            is_initialized = false;
            x0_ptr = NULL;
        } else {
            is_initialized = true;
            Array x0_input = Array::ensure(x0);
            if (!x0_input || x0_input.ndim() != 1 || x0_input.shape(0) != nx)
                throw py::value_error("x0 must be either None or a (nx,) numpy array.");
            x0_ptr = retain_data(owned_data, x0_input);
        }

        /**** ALLOCATE AND INITIALIZE QP ****/
        qp_mem = malloc(daocp_qp_memsize(&dims));
        daocp_qp_memory_assign(&dims, &qp, qp_mem);
        sol_mem = malloc(daocp_sol_memsize(&dims));
        daocp_sol_memory_assign(&dims, &sol, sol_mem);
        // Obtain C arrays from std::vector storage
        nested_vector2pointer_vector<u32>(idxbx_ptr, idxbx);
        nested_vector2pointer_vector<u32>(idxbxe_ptr, idxbxe);
        nested_vector2pointer_vector<u32>(idxbu_ptr, idxbu);
        nested_vector2pointer_vector<u32>(idxbue_ptr, idxbue);
        nested_vector2pointer_vector<u32>(idxg_ptr, idxg);
        nested_vector2pointer_vector<u32>(idxge_ptr, idxge);
        nested_vector2pointer_vector<const f64, f64>(Zbx_ptr, Zbx_parsed);
        nested_vector2pointer_vector<const f64, f64>(Zbu_ptr, Zbu_parsed);
        nested_vector2pointer_vector<const f64, f64>(Zg_ptr, Zg_parsed);
        nested_vector2pointer_vector<const f64, f64>(zbx_ptr, zbx_parsed);
        nested_vector2pointer_vector<const f64, f64>(zbu_ptr, zbu_parsed);
        nested_vector2pointer_vector<const f64, f64>(zg_ptr, zg_parsed);
        daocp_qp_memory_init(&dims, &qp, x0_ptr, A_ptr.data(), B_ptr.data(), w_ptr.data(),
                R_ptr.data(), S_ptr.data(), Q_ptr.data(), r_ptr.data(), q_ptr.data(),
                lbx_ptr.data(), ubx_ptr.data(), lbu_ptr.data(), ubu_ptr.data(),
                C_ptr.data(), cl_ptr.data(), cu_ptr.data(), Zbx_ptr.data(),
                Zbu_ptr.data(), Zg_ptr.data(), zbx_ptr.data(), zbu_ptr.data(),
                zg_ptr.data(), idxbx_ptr.data(), idxbxe_ptr.data(), idxbu_ptr.data(),
                idxbue_ptr.data(), idxg_ptr.data(), idxge_ptr.data(), nbxe.data(),
                nbue.data(), nge.data() 
        );

        /**** ALLOCATE AND INITIALIZE WORKSPACE ****/
        ws_mem = malloc(daocp_workspace_memsize(&dims));
        daocp_workspace_memory_assign(&dims, &qp, &wrk, ws_mem, (u32) detect_constr_sparsity);
        auto start = std::chrono::high_resolution_clock::now();
        daocp_solve_riccati(&wrk, &qp);
        if (qp.x0 != NULL) daocp_solve_lqr(&wrk, &qp); 
        auto end = std::chrono::high_resolution_clock::now();
        setup_time = std::chrono::duration<f64, std::micro>(end-start).count();
    }

    void update(py::object A, py::object B, py::object w,
              py::object Q, py::object R, py::object S,
              py::object q, py::object r,
              py::object lbx, py::object ubx,
              py::object lbu, py::object ubu,
              py::object C, py::object c_l, py::object c_u,
              py::object x0, bool discard_ws)
    {
        /* 
        Data that might go out of scope but should not 
        be dropped before we return 
        */
        std::vector<Array> owned_data;

        u32 nx = dims.nx[0];
        u32 nu = dims.nu[0];
        u32 N = dims.N;
        /**** UPDATE x0 ****/
        if (x0.is_none() && !is_initialized) 
            throw py::value_error("initialize x0 either upon solver instantiation or on the first update.");
        else if (x0.is_none()) x0_ptr = NULL;
        else {
            is_initialized = true;
            Array x0_input = Array::ensure(x0);
            if (!x0_input || x0_input.ndim() != 1 || x0_input.shape(0) != nx)
                throw py::value_error("x0 must be either None or a (nx,) numpy array.");
            x0_ptr = retain_data(owned_data, x0_input);
        }
        /**** UPDATE DYNAMICS ****/
        update_field(owned_data, A, "A", 2, A_ptr, nx, nx, true, true, 0, N);
        update_field(owned_data, B, "B", 2, B_ptr, nx, nu, true, true, 0, N);
        update_field(owned_data, w, "w", 1, w_ptr, nx, 0, true, false, 0, N);
        /**** UPDATE COST ****/
        update_field(owned_data, R, "R", 2, R_ptr, nu, nu, true, true, 0, N);
        update_field(owned_data, S, "S", 2, S_ptr, nx, nu, true, true, 0, N);
        update_field(owned_data, Q, "Q", 2, Q_ptr, nx, nx, true, true, 0, N+1);
        update_field(owned_data, r, "r", 1, r_ptr, nu, 0, true, false, 0, N);
        update_field(owned_data, q, "q", 1, q_ptr, nx, 0, true, false, 0, N+1);
        /**** UPDATE CONSTRAINTS ****/
        update_field(owned_data, lbx, "lbx", 1, lbx_ptr, nx, 0, true, false, 1, N+1);
        update_field(owned_data, ubx, "ubx", 1, ubx_ptr, nx, 0, true, false, 1, N+1);
        update_field(owned_data, lbu, "lbu", 1, lbu_ptr, nu, 0, true, false, 0, N);
        update_field(owned_data, ubu, "ubu", 1, ubu_ptr, nu, 0, true, false, 0, N);

        /**** C, cl, cu ARE UPDATED SEPARATELY ****/
        // c_l
        if (c_l.is_none()) for (u32 t=0; t<N+1; ++t) cl_ptr[t] = NULL;
        else {
            py::sequence cl_list = py::reinterpret_borrow<py::sequence>(c_l);
            if (!(py::len(cl_list) == N+1)) throw py::value_error("c_l should be a list of length N+1");
            for (u32 t=0; t<N+1; ++t) {
                Array cl_t = Array::ensure(cl_list[t]);
                if (!cl_t || cl_t.ndim() != 1)
                    throw py::value_error("c_l has incorrect dimensions");
                if (cl_t.shape(0) != C_rows[t])
                    throw py::value_error("c_l has an incorrect number of rows. The problem format cannot change when calling update_problem().");
                cl_ptr[t] = retain_data(owned_data, cl_t);
            }
        }
        // c_u
        if (c_u.is_none()) for (u32 t=0; t<N+1; ++t) cu_ptr[t] = NULL;
        else {
            py::sequence cu_list = py::reinterpret_borrow<py::sequence>(c_u);
            if (!(py::len(cu_list) == N+1)) throw py::value_error("c_u should be a list of length N+1");
            for (u32 t=0; t<N+1; ++t) {
                Array cu_t = Array::ensure(cu_list[t]);
                if (!cu_t || cu_t.ndim() != 1)
                    throw py::value_error("c_u has incorrect dimensions");
                if (cu_t.shape(0) != C_rows[t])
                    throw py::value_error("c_u has an incorrect number of rows. The problem format cannot change when calling update_problem().");
                cu_ptr[t] = retain_data(owned_data, cu_t);
            }
        }
        // C
        if (C.is_none()) for (u32 t=0; t<N+1; ++t) C_ptr[t] = NULL;
        else {
            py::sequence C_list = py::reinterpret_borrow<py::sequence>(C);
            if (!(py::len(C_list) == N+1)) throw py::value_error("C should be a list of length N+1");
            for (u32 t=0; t<N+1; ++t) {
                Array Ct = Array::ensure(C_list[t]);
                if (!Ct || Ct.ndim()!=2) throw py::value_error("C has wrong shapes.");
                if (Ct.shape(0)!=C_rows[t])
                    throw py::value_error("C has an incorrect number of rows. The problem format cannot change when calling update_problem().");
                if (t==0 && Ct.shape(1) != nu)
                    throw py::value_error("C[0] should have nu columns.");
                else if (t==N && Ct.shape(1) != nx)
                    throw py::value_error("C[N] should have nx columns.");
                else if (t>0 && t<N && Ct.shape(1) != nx+nu)
                    throw py::value_error("C[t] should have nx+nu columns for t=1,...,N-1.");
                C_ptr[t] = retain_data(owned_data, Ct);
            }
        }

        daocp_update_problem(&wrk, &qp, x0_ptr, A_ptr.data(), B_ptr.data(), w_ptr.data(), R_ptr.data(), 
            S_ptr.data(), Q_ptr.data(), r_ptr.data(), q_ptr.data(), lbx_ptr.data(),
            ubx_ptr.data(), lbu_ptr.data(),  ubu_ptr.data(), C_ptr.data(), 
            cl_ptr.data(), cu_ptr.data(), idxbx_ptr.data(), idxbxe_ptr.data(), 
            idxbu_ptr.data(), idxbue_ptr.data(), idxg_ptr.data(),
            idxge_ptr.data(), nbxe.data(), nbue.data(), nge.data(), discard_ws);
    }

    void update_affine_terms(py::object x0, py::object q, py::object r) {
        /* 
        Data that might go out of scope but should not 
        be dropped before we return 
        */
        std::vector<Array> owned_data;
        
        u32 nx = dims.nx[0];
        u32 nu = dims.nu[0];
        u32 N = dims.N;
        /**** UPDATE x0 ****/
        if (x0.is_none() && !is_initialized) 
            throw py::value_error("initialize x0 either upon solver instantiation or on the first update.");
        else if (x0.is_none()) x0_ptr = NULL;
        else {
            is_initialized = true;
            Array x0_input = Array::ensure(x0);
            if (!x0_input || x0_input.ndim() != 1 || x0_input.shape(0) != nx)
                throw py::value_error("x0 must be either None or a (nx,) numpy array.");
            x0_ptr = retain_data(owned_data, x0_input);
        }
        update_field(owned_data, r, "r", 1, r_ptr, nu, 0, true, false, 0, N);
        update_field(owned_data, q, "q", 1, q_ptr, nx, 0, true, false, 0, N+1);
        daocp_update_affine_terms(&wrk, &qp, x0_ptr, r_ptr.data(), q_ptr.data());
    }

    SolveResult solve() {
        // Run the solver
        const auto start = std::chrono::steady_clock::now();
        {
            py::gil_scoped_release release;
            daocp_solve(&args, &qp, &wrk, &sol);
        }
        const auto end = std::chrono::steady_clock::now();
        const f64 time = std::chrono::duration<f64, std::micro>(end-start).count();
        
        // Extract the result
        u32 nx = dims.nx[0];
        u32 nu = dims.nu[0];
        u32 N = dims.N;
        py::array_t<f64> x({N, nx});
        py::array_t<f64> u({N, nu});
        py::array_t<f64> lam_bx({N, nx});
        py::array_t<f64> lam_bu({N, nu});
        py::list lam_g;
        py::array_t<f64> pi({N, nx});

        // Retrieve x, u
        for (u32 t=0; t<N; ++t)
            std::copy_n(sol.ux[t].pa, nu, u.mutable_data() + t*nu);
        for (u32 t=1; t<=N; ++t)
            std::copy_n(sol.ux[t].pa+(t!=N?nu:0), nx, x.mutable_data() + (t-1)*nx);
        
        // retrieve bounds multipliers
        for (u32 t=0; t<N; ++t) {
            f64* lambx_data = lam_bx.mutable_data()+t*nx;
            f64* lambu_data = lam_bu.mutable_data()+t*nu;
            memset(lambx_data, 0, nx*sizeof(f64));
            memset(lambu_data, 0, nu*sizeof(f64));
            // Inequality bx constraints
            for (u32 i=0; i<idxbx[t+1].size(); ++i)
                lambx_data[idxbx[t+1][i]] = 
                    sol.lam[t+1][(t<N-1?dims.nbu[t+1]:0)+i]; // DAOCP's lam[t] is [lam_bu[t]; lam_bx[t]; lam_g[t]]
            // Equality bx constraints
            for (u32 i=0; i<idxbxe[t+1].size(); ++i)
                lambx_data[idxbxe[t+1][i]] = sol.eta[t+1][i];
            
            // Inequality bu constraints
            for (u32 i=0; i<idxbu[t].size(); ++i)
                lambu_data[idxbu[t][i]] = sol.lam[t][i];
            // Equality bu constraints
            for (u32 i=0; i<idxbue[t].size(); ++i)
                lambu_data[idxbue[t][i]] = 
                    sol.eta[t][(t>0?nbxe[t]:0)+i]; // qp_init stacks equalities in the form [bxe[t]; bue[t]; ge[t]]
        }

        // Retrieve general constraints multipliers
        for (u32 t=0; t<N+1; ++t) {
            py::array_t<f64> lamg_out(C_rows[t]);
            lam_g.append(lamg_out);
            f64* lamg_data = lamg_out.mutable_data();
            memset(lamg_data, 0, C_rows[t]*sizeof(f64));
            u32 lam_offset = (t>0?dims.nbx[t]:0) + (t<N?dims.nbu[t]:0);
            u32 eta_offset = (t>0?nbxe[t]:0) + (t<N?nbue[t]:0);
            // Inequalities
            for (u32 i=0; i<idxg[t].size(); ++i)
                lamg_data[idxg[t][i]] = sol.lam[t][lam_offset+i];
            // Equalities
            for (u32 i=0; i<idxge[t].size(); ++i)
                lamg_data[idxge[t][i]] = sol.eta[t][eta_offset+i];
        }

        // Retrieve dynamics multipliers
        for (u32 t=0; t<N; ++t)
            std::copy_n(sol.pi[t].pa, nx, pi.mutable_data() + t*nx);

        const daocp_status status = wrk.status;
        const u32 iterations = wrk.iters;
        return {std::move(x), std::move(u), std::move(lam_bx), std::move(lam_bu),
            std::move(lam_g), std::move(pi),
            {status_string(status), iterations, time}};
    }

    ~OCPsolver() {
        if (dims_mem) free(dims_mem);
        if (qp_mem) free(qp_mem);
        if (ws_mem) free(ws_mem);
        if (sol_mem) free(sol_mem);
    }
private:
    bool is_initialized; // x0 initialization flag
    // Constraint parsing information
    std::vector<vecu32> idxbx;
    std::vector<vecu32> idxbxe;
    std::vector<vecu32> idxbu;
    std::vector<vecu32> idxbue;
    std::vector<vecu32> idxg;
    std::vector<vecu32> idxge;
    std::vector<u32> nbxe;
    std::vector<u32> nbue;
    std::vector<u32> nge;
    std::vector<u32> C_rows; // Number of rows in C before parsing
    std::vector<u32*> idxbx_ptr;
    std::vector<u32*> idxbxe_ptr;
    std::vector<u32*> idxbu_ptr;
    std::vector<u32*> idxbue_ptr;
    std::vector<u32*> idxg_ptr;
    std::vector<u32*> idxge_ptr;

    // Pointers to numpy dynamics data
    const f64* x0_ptr;
    std::vector<const f64*> A_ptr;
    std::vector<const f64*> B_ptr;
    std::vector<const f64*> w_ptr;

    // Pointers to numpy cost data
    std::vector<const f64*> R_ptr;
    std::vector<const f64*> Q_ptr;
    std::vector<const f64*> S_ptr;
    std::vector<const f64*> r_ptr;
    std::vector<const f64*> q_ptr;

    // Pointers to constraints data
    std::vector<const f64*> lbx_ptr;
    std::vector<const f64*> ubx_ptr;
    std::vector<const f64*> lbu_ptr;
    std::vector<const f64*> ubu_ptr;
    std::vector<const f64*> C_ptr;
    std::vector<const f64*> cl_ptr;
    std::vector<const f64*> cu_ptr;

    // Slack data
    std::vector<vecf64> Zbx_parsed;
    std::vector<vecf64> Zbu_parsed;
    std::vector<vecf64> Zg_parsed;
    std::vector<vecf64> zbx_parsed;
    std::vector<vecf64> zbu_parsed;
    std::vector<vecf64> zg_parsed;
    std::vector<const f64*> Zbx_ptr;
    std::vector<const f64*> Zbu_ptr;
    std::vector<const f64*> Zg_ptr;
    std::vector<const f64*> zbx_ptr;
    std::vector<const f64*> zbu_ptr;
    std::vector<const f64*> zg_ptr;

    u32* dims_mem;
    void* qp_mem;
    void* ws_mem;
    void* sol_mem;
    daocp_args args;
    daocp_dims dims;
    daocp_qp qp;
    daocp_workspace wrk;
    daocp_sol sol;
};


PYBIND11_MODULE(daocp, module) {
    module.doc() = "Python interface for the OCP-structured dual active-set solver";
    module.attr("SOLVED") = py::int_(static_cast<int>(DAOCP_SOLVED));
    module.attr("INFEASIBLE") = py::int_(static_cast<int>(DAOCP_INFEASIBLE));
    module.attr("MAX_ITER") = py::int_(static_cast<int>(DAOCP_MAX_ITER));
    module.attr("ILL_CONDITIONED") = py::int_(static_cast<int>(DAOCP_ILL_CONDITIONED));

    py::class_<SolveInfo>(module, "SolveInfo")
        .def_readonly("status", &SolveInfo::status)
        .def_readonly("iters", &SolveInfo::iters)
        .def_property_readonly("iter", [](const SolveInfo& info) { return info.iters; })
        .def_readonly("solve_time", &SolveInfo::solve_time);
    py::class_<SolveResult>(module, "SolveResult")
        .def_readonly("x", &SolveResult::x)
        .def_readonly("u", &SolveResult::u)
        .def_readonly("lam_bx", &SolveResult::lam_bx)
        .def_readonly("lam_bu", &SolveResult::lam_bu)
        .def_readonly("lam_g", &SolveResult::lam_g)
        .def_readonly("pi", &SolveResult::pi)
        .def_readonly("info", &SolveResult::info);
    py::class_<OCPsolver>(module, "OCPsolver")
        .def(py::init<py::object, py::object, py::object, py::object, py::object,
                      py::object, py::object, py::object, py::object, py::object,
                      py::object, py::object, py::object, py::object, py::object,
                      py::object, u32,
                      py::object, py::object, py::object, py::object,
                      py::object, py::object, py::object,
                      py::object, py::object, py::object, bool, bool>(),
             py::arg("A"), py::arg("B"), py::arg("w") = py::none(),
             py::arg("Q") = py::none(), py::arg("R"),
             py::arg("S") = py::none(), py::arg("q") = py::none(), py::arg("r") = py::none(),
             py::arg("lbx") = py::none(), py::arg("ubx") = py::none(),
             py::arg("lbu") = py::none(), py::arg("ubu") = py::none(),
             py::arg("C") = py::none(), py::arg("c_l") = py::none(),
             py::arg("c_u") = py::none(), py::arg("x0") = py::none(),
             py::arg("N"), py::arg("max_iter") = py::none(),
             py::arg("greedy") = py::none(), py::arg("pr_tol") = py::none(),
             py::arg("du_tol") = py::none(),
             py::arg("Zbx") = py::none(), py::arg("Zbu") = py::none(),
             py::arg("Zg") = py::none(), py::arg("zbx") = py::none(),
             py::arg("zbu") = py::none(), py::arg("zg") = py::none(),
             py::arg("check_cost") = false, py::arg("detect_constr_sparsity") = true)
        .def_readonly("setup_time", &OCPsolver::setup_time)
        .def("solve", &OCPsolver::solve)
        .def("update", &OCPsolver::update_affine_terms,
             py::arg("x0") = py::none(), py::arg("q") = py::none(), py::arg("r") = py::none())
        .def("update", &OCPsolver::update, py::kw_only(),
             py::arg("A"), py::arg("B"), py::arg("w") = py::none(),
             py::arg("Q") = py::none(), py::arg("R"),
             py::arg("S") = py::none(), py::arg("q") = py::none(), py::arg("r") = py::none(),
             py::arg("lbx") = py::none(), py::arg("ubx") = py::none(),
             py::arg("lbu") = py::none(), py::arg("ubu") = py::none(),
             py::arg("C") = py::none(), py::arg("c_l") = py::none(),
             py::arg("c_u") = py::none(), py::arg("x0") = py::none(),
             py::arg("discard_ws") = false,
             "Update full QP data (as in SQP iterations).");
}