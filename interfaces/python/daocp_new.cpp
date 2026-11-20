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
}

namespace py = pybind11;
using Array = py::array_t<f64, py::array::c_style | py::array::forcecast>;
using vecu32 = std::vector<u32>;
using vecf64 = std::vector<f64>;
constexpr f64 f64INFINITY = std::numeric_limits<f64>::infinity();

std::tuple<u32, u32> validate_and_parse_bounds(
    Array &l, Array &u, Array &Z_in, Array &z_in,
    vecf64 &Z_out, vecf64 &z_out, u32 n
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
 
    f64* l_data = l.data();
    f64* u_data = u.data();
    f64* Z_data = Z_in.data();
    f64* z_data = z_in.data();
    u32 nb = 0;
    u32 ne = 0;
    for (u32 i=0; i<nb_tentative; ++i) 
        if (l_data[i] != -f64INFINITY || u_data[i] != f64INFINITY) {
            if (l_data[i] > u_data[i])
                py::value_error("lower bounds must be < than upper bounds.");
            if ((Z_data[i] == f64INFINITY || z_data[i] == f64INFINITY) 
                && u_data[i] - l_data[i] == 0.0) ++ne;
            else {
                if (Z_data[i] == 0.0 && z_data[i] == 0.0)
                    throw py::value_error("slacks must be penalized");
                if (Z_data[i] < 0.0)
                    throw py::value_error("quadratic slack penalties must be non-negative");
                if (z_data[i] < 0.0)
                    throw py::value_error("linear slack penalties must be non-negative");
                Z_out.push_back(Z_data[i]);
                z_out.push_back(z_data[i]);
                ++nb;
            }
        }
    return std::tuple<u32, u32>(nb, ne);
}

// Writes equality bounds in idxe, detecting from data of l and u.
// Assumes that l and u have already been validated.
void detect_equalities(std::vector<vecu32> &idxe, u32 offset, Array &l, Array &u) {
    f64* l_data = l.data();
    f64* u_data = u.data();
    for (u32 i=0; i<l.shape(0); ++i) 
        if (l_data[i] != f64INFINITY || u_data[i] != f64INFINITY) {
            if (u_data[i] - l_data[i] < 1e-4) // Every stage gets this as an equality index
                for (u32 j=offset; j<idxe.size(); ++j) idxe[j].push_back(i);
        }  
}
// Same as above, for the case where l and u are lists of numpy arrays
void detect_equalities(std::vector<vecu32> &idxe, u32 offset, py::sequence &l, py::sequence &u) {
    for (u32 t=0; t<idxe.size()-offset; ++t) {
        f64* l_data = l[t].data();
        f64* u_data = u[t].data();
        for (u32 i=0; i<l[t].shape(0); ++i) 
            if (l_data[i] != f64INFINITY || u_data[i] != f64INFINITY) {
                if (u_data[i] - l_data[i] < 1e-4) idxe[offset+t].push_back(i);
            }   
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
              py::object zbx, py::object zbu, py::object zg)
    {
        daocp_args_set_default(&args);
        if (!max_iter.is_none()) args.max_iter = max_iter.cast<u32>();
        if (!greedy.is_none() && greedy.cast<bool>()) args.selection = DAOCP_SELECT_GREEDY;
        if (!pr_tol.is_none() && pr_tol.cast<f64>()) args.primal_tol = pr_tol;
        if (!du_tol.is_none() && du_tol.cast<f64>()) args.dual_tol = du_tol;
        if (!N || !args.max_iter)
            throw py::value_error("N and max_iter must be positive");
        if (!std::isfinite(args.primal_tol) || !std::isfinite(args.dual_tol) || args.primal_tol <= 0 || args.dual_tol <= 0)
            throw py::value_error("pr_tol and du_tol must be finite and positive");
        
        // Infer fixed state/control dimensions from either stage matrices or
        // horizon arrays (including lists of equally shaped stage matrices).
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
        if (A_input.shape(A_input.ndim() - 2) != state_dim)
            throw py::value_error("A must be square at every stage");
        if (B_input.shape(B_input.ndim() - 2) != state_dim)
            throw py::value_error("B must have the same number of rows as A at every stage");
        const u32 nx = static_cast<u32>(state_dim);
        const u32 nu = static_cast<u32>(input_dim);

        // Allocate memory for dims and initialize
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
        idxbxe.resize(N+1); idxbue.resize(N);
        idxge.resize(N+1); Zx.resize(N+1);
        Zu.resize(N+1); Zg.resize(N+1);
        for (u32 t=0; t<N+1; ++t) dims.nx[t] = nx;
        for (u32 t=0; t<N; ++t) dims.nu[t] = nu;
        
        // Detect state bounds shapes and corresponding equalities
        dims.nbx[0] = dims.ne[0] = 0;
        Array lbx_check = Array::ensure(lbx);
        if (lbx_check) { // lbx is a single array 
            Array ubx_check = Array::ensure(ubx);
            if (!ubx_check)
                throw py::value_error("when lbx is specified as a single numpy array, so must be ubx");
            // Check that slack penalties are valid objects.
            Array Zx_check = Array::ensure(Zbx);
            Array zx_check = Array::ensure(zbx);
            if (!Zx_check && !Zbx.is_none())
                throw py::value_error("Invalid Zbx.");
            if (!zx_check && !zx.is_none());
                throw py::value_error("Invalid zbx.");

            // Default initialization for the slacks
            if (!Zx_check) {
                Zx_check = Array(nx);
                std::fill(Zx_check.mutable_data(), Zx_check.mutable_data()+n, f64INFINITY);
            }
            if (!zx_check) {
                zx_check = Array(nx);
                std::fill(zx_check.mutable_data(), zx_check.mutable_data()+n, 0.0);
            }
            
            auto nbne_tuple = validate_and_parse_bounds(
                lbx_check, ubx_check, Zx_check, zx_check, 
                Zx[1], zx[1], nx
            );
            u32 nbx = std::get<0>(nbne_tuple);
            u32 nbxe = std::get<1>(nbne_tuple);
            
            for (u32 t=1; t<N+1; ++t) dims.nbx[t] = nbx;
            for (u32 t=1; t<N+1; ++t) dims.ne[t] = nbxe;
            for (u32 t=2; t<N+1; ++t) {
                Zx[t] = Zx[1]; zx[t] = zx[1];
            }
            // Populate idxbxe
            detect_equalities(idxbxe, 1, lbx_check, ubx_check);
        } else if (!lbx.is_none()) { // lbx is a list
            if (!py::isinstance<py::sequence>(lbx))
                throw py::value_error("lbx must be either a list of a single numpy array.");
            if (!py::isinstance<py::sequence>(ubx))
                throw py::value_error("when lbx is specified as a list, so must be ubx");
            if (!Zbx.is_none() && !py::isinstance<py::sequence>(Zbx))
                throw py::value_error("quadratic slack penalties are specified incorrectly");
            if (!zbx.is_none() && !py::isinstance<py::sequence>(zbx))
                throw py::value_error("quadratic slack penalties are specified incorrectly");

            // Check consistency of bounds
            py::sequence lbx_list = py::reinterpret_borrow<py::sequence>(lbx);
            py::sequence ubx_list = py::reinterpret_borrow<py::sequence>(ubx);
            if (py::len(lbx_list) != N)
                throw py::value_error("lbx must be a list of N numpy arrays.");
            if (py::len(ubx_list) != N)
                throw py::value_error("ubx must be a list of N numpy arrays.");
            // Check consistency of slack penalty vectors (if provided)
            py::sequence Zbx_list = Zbx.is_none() ? nullptr : py::reinterpret_borrow<py::sequence>(Zbx);
            py::sequence zbx_list = zbx.is_none() ? nullptr : py::reinterpret_borrow<py::sequence>(zbx);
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
                Array &Zbx_in = Zbx.is_none() ? Zbx_default : Array::ensure(Zbx_list[t]);
                Array &zbx_in = zbx.is_none() ? zbx_default : Array::ensure(zbx_list[t]);
                if ((!Zbx.is_none() && !Zbx_in) || (!zbx.is_none() || !zbx_in))
                    throw py::value_error("Zbx and zbx must be a list a numpy arrays.");

                auto nbne_tuple = validate_and_parse_bounds(
                    lbx_check, ubx_check, Zbx_in, zbx_in,
                    Zx[t], zx[t], nx);
                dims.nbx[t+1] = std::get<0>(nbne_tuple);
                dims.ne[t+1] = std::get<1>(nbne_tuple);
            }
            detect_equalities(idxbxe, 1, lbx_list, ubx_list);
        } else {
            if (!ubx.is_none())
                throw py::value_error("If lbx is unspecified, so must be ubx.")
            for (u32 t=1; t<N+1; ++t) {
                dims.nbx[t] = 0;
                dims.ne[t] = 0;
            }
        }

        // Detect input bound shapes and corresponding equalities
        Array lbu_check = Array::ensure(lbu);
        if (lbu_check) { // lbu is a single array 
            Array ubu_check = Array::ensure(ubu);
            if (!ubu_check)
                throw py::value_error("when lbu is specified as a single numpy array, so must be ubx");
            auto nbne_tuple = validate_and_parse_bounds(lbu_check, ubu_check, nu);
            u32 nbu = std::get<0>(nbne_tuple);
            u32 nbue = std::get<1>(nbne_tuple);
            
            for (u32 t=0; t<N; ++t) dims.nbu[t] = nbu;
            for (u32 t=0; t<N; ++t) dims.ne[t] += nbue;
            detect_equalities(idxbue, 0, lbu_check, ubu_check);
        } else if (!lbu.is_none()) { // lbu is a list
            if (!py::isinstance<py::sequence>(lbu))
                throw py::value_error("lbu must be either a list of a single numpy array.");
            if (!py::isinstance<py::sequence>(ubu))
                throw py::value_error("when lbu is specified as a list, so must be ubu")

            py::sequence lbu_list = py::reinterpret_borrow<py::sequence>(lbu);
            py::sequence ubu_list = py::reinterpret_borrow<py::sequence>(ubu);
            if (py::len(lbu_list) != N)
                throw py::value_error("lbu must be a list of N numpy arrays.");
            if (py::len(ubu_list) != N)
                throw py::value_error("ubu must be a list of N numpy arrays.");

            for (u32 t=0; t<N; ++t) {
                Array lbu_check = Array::ensure(lbu_list[t]);
                Array ubu_check = Array::ensure(ubu_list[t]);
                if (!lbu_check || !ubu_check)
                    throw py::value_error("lbu and ubu must be a list of numpy arrays.");
                auto nbne_tuple = validate_and_parse_bounds(lbu_check, ubu_check, nu);
                dims.nbu[t] = std::get<0>(nbne_tuple);
                dims.ne[t] += std::get<1>(nbne_tuple);
            }
            detect_equalities(idxbue, 0, lbu_list, ubu_list);
        } else {
            if (!ubu.is_none())
                throw py::value_error("whenever lbu is unspecified, so must be ubu");
            for (u32 t=0; t<N; ++t) dims.nbu[t] = 0;
        }

        // Detect general constraints shapes and corresponding equalities.
        // For general constraints we make no effort to try and remove
        // constraints of the form -\infty <= c_i,x x_t + c_i,u u_t <= \infty .
        // Trivial constraints are plausible for bounds, as that gives the user
        // a more compact representation, but there is no reason why the user
        // would construct a general constraint that is vacuous.
        Array cl_check = Array::ensure(c_l);
        if (cl_check) { // c_l is a single array 
            Array cu_check = Array::ensure(c_u);
            Array C_check = Array::ensure(C);
            if (!cu_check || !C_check)
                throw py::value_error("when c_l is specified as a single numpy array, so must be C and c_u");
            if (C_check.ndim() != 2)
                throw py::value_error("C must be provided as a matrix or a list of matrices.");

            auto nbne_tuple = validate_and_parse_bounds(cl_check, cu_check, C.shape(0));
            u32 ng = std::get<0>(nbne_tuple);
            u32 nge = std::get<1>(nbne_tuple);
            
            for (u32 t=0; t<N+1; ++t) dims.ng[t] = ng;
            for (u32 t=0; t<N+1; ++t) dims.ne[t] += nge;
            detect_equalities(idxge, 0, cl_check, cu_check);
        } else if (!c_l.is_none()) { // c_l is a list
            if (!py::isinstance<py::sequence>(c_l))
                throw py::value_error("c_l must be either a list of a single numpy array.");
            if (!py::isinstance<py::sequence>(c_u))
                throw py::value_error("when c_l is specified as a list, so must be c_u")

            py::sequence cl_list = py::reinterpret_borrow<py::sequence>(c_l);
            py::sequence cu_list = py::reinterpret_borrow<py::sequence>(c_u);
            py::sequence C_list = py::reinterpret_borrow<py::sequence>(C);
            if (py::len(cl_list) != N+1)
                throw py::value_error("c_l must be a list of N+1 numpy arrays.");
            if (py::len(cu_list) != N+1)
                throw py::value_error("c_u must be a list of N+1 numpy arrays.");
            if (py::len(C_list) != N+1)
                throw py::value_error("C must be a list of N+1 numpy matrices")

            for (u32 t=0; t<N+1; ++t) {
                Array cl_check = Array::ensure(cl_list[t]);
                Array cu_check = Array::ensure(cu_list[t]);
                Array C_check = Array::ensure(C_list[t]);
                if (!cl_check || !cu_check || !C_check || C_check.ndim() != 2)
                    throw py::value_error("C, c_l and c_u must be a list of numpy matrices/arrays.");
                auto nbne_tuple = validate_and_parse_bounds(cl_check, cu_check, C_check.shape(0));
                dims.ng[t] = std::get<0>(nbne_tuple);
                dims.ne[t] += std::get<1>(nbne_tuple);
            }
            detect_equalities(idxge, 0, cl_list, cu_list);
        } else {
            if (!c_u.is_none() || !C.is_none())
                throw py::value_error("whenever c_l is unspecified, so must be c_u and C");
            for (u32 t=0; t<N+1; ++t) dims.ng[t] = 0;
        }
    }
    ~OCPsolver() {
        if (dims_mem) free(dims_mem);
    }
private:
    // hpipm-like information not contained in DAOCP's qp.
    std::vector<vecu32> idxbxe;
    std::vector<vecu32> idxbue;
    std::vector<vecu32> idxge;

    std::vector<vecf64> Zx_parsed;
    std::vector<vecf64> Zu_parsed;
    std::vector<vecf64> Zg_parsed;
    std::vector<vecf64> zx_parsed;
    std::vector<vecf64> zu_parsed;
    std::vector<vecf64> zg_parsed;

    u32* dims_mem;
    void* qp_mem;
    void* ws_mem;
    daocp_args args;
    daocp_dims dims;
    daocp_qp qp;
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
        .def_readonly("info", &SolveResult::info);
    py::class_<OCPsolver>(module, "OCPsolver")
        .def(py::init<py::object, py::object, py::object, py::object, py::object,
                      py::object, py::object, py::object, py::object, py::object,
                      py::object, py::object, py::object, py::object, py::object,
                      py::object, u32,
                      py::object, py::object, py::object, py::object,
                      py::object, py::object, py::object,
                      py::object, py::object, py::object>(),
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
             py::arg("zbu") = py::none(), py::arg("zg") = py::none())
        .def_readonly("setup_time", &OCPsolver::setup_time)
        .def("solve", &OCPsolver::solve)
        .def("update", &OCPsolver::update,
             py::arg("x0"), py::arg("q") = py::none(), py::arg("r") = py::none())
        .def("update", &OCPsolver::update_full, py::kw_only(),
             py::arg("A"), py::arg("B"), py::arg("w") = py::none(),
             py::arg("Q") = py::none(), py::arg("R"),
             py::arg("S") = py::none(), py::arg("q") = py::none(), py::arg("r") = py::none(),
             py::arg("lbx") = py::none(), py::arg("ubx") = py::none(),
             py::arg("lbu") = py::none(), py::arg("ubu") = py::none(),
             py::arg("C") = py::none(), py::arg("c_l") = py::none(),
             py::arg("c_u") = py::none(), py::arg("x0") = py::none(),
             py::arg("discard_ws") = false,
             "Replace the full QP using constructor defaults and the original constraint structure.");
}