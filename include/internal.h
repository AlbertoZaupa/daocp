/*
 * Copyright (c) 2026 Alberto Zaupa
 * SPDX-License-Identifier: MIT
 * See LICENSE in the project root for license information.
 */

#ifndef INTERNAL_H
#define INTERNAL_H

#include <daocp.h>
#include <string.h>

#define DAOCP_ABS(x) ((x) > 0 ? (x) : -(x))
#define DAOCP_MAX(x, y) ((x) > (y) ? (x) : (y))
#define DAOCP_MIN(x, y) ((x) < (y) ? (x) : (y))
#define DAOCP_PW2(x) (x)*(x)
#define DAOCP_ZERO_TOL 1e-12

// Solver logic
u32 daocp_check_x0_feasibility(daocp_workspace* wrk, daocp_qp* qp, daocp_args* args);
void daocp_solve_dual_eqcon_qp(daocp_workspace* wrk, daocp_qp* qp);
u32 daocp_is_step_dual_feasible(daocp_workspace* wrk, daocp_args* args);
u32 daocp_take_step(daocp_workspace* wrk);
u32 daocp_selection_greedy(daocp_workspace* wrk, daocp_qp* qp, daocp_args* args, daocp_constraint* violated);
u32 daocp_selection_most_violated(daocp_workspace* wrk, daocp_qp* qp, daocp_args* args, daocp_constraint* violated);
void daocp_add_to_working_set(daocp_workspace* wrk, daocp_qp* qp, daocp_constraint* violated, u32 is_slack);
void daocp_remove_from_working_set(daocp_workspace* wrk, daocp_qp* qp, u32 xi_idx);
u32 daocp_get_descent_dir(daocp_workspace* wrk, daocp_qp* qp);
u32 daocp_check_infeasibility_from_descent_dir(daocp_workspace* wrk);
void daocp_retrieve_sol(daocp_qp* qp, daocp_workspace* wrk, daocp_sol* sol);
u32 daocp_constraint_idx(daocp_workspace* wrk, u32 t, u32 idx, daocp_constraint_type type);
u32 daocp_get_xi_idx(daocp_workspace* wrk, daocp_constraint* constr);
u32 daocp_is_active(daocp_workspace* wrk, u32 t, u32 idx, daocp_constraint_type type);
u32 daocp_is_soft(daocp_workspace* wrk, u32 t, u32 idx, daocp_constraint_type type);
u32 daocp_is_softened(daocp_workspace* wrk, u32 t, u32 idx, daocp_constraint_type type);
void daocp_change_status(daocp_workspace* wrk, u32 t, u32 idx, daocp_constraint_type type, u32 status);
void daocp_change_softening(daocp_workspace* wrk, u32 t, u32 idx, daocp_constraint_type type, u32 soft_status);

// Solver update logic
u32 daocp_compute_chol_from_scratch(daocp_workspace* wrk, daocp_qp* qp);
void daocp_compute_dual_linear_term(daocp_workspace* wrk, daocp_qp* qp);
void daocp_reset_working_set(daocp_workspace* wrk);

// Riccati and lqr routines
void daocp_solve_riccati(daocp_workspace* wrk, daocp_qp* qp);
void daocp_solve_lqr(daocp_workspace* wrk, daocp_qp* qp);
void daocp_reconstruct_eqcon_dual(daocp_workspace* wrk, daocp_sol* sol);
void daocp_retrieve_dynamics_multipliers(daocp_qp* qp, daocp_workspace* wrk, daocp_sol* sol);

// Linear algebra and various utils
#define DAOCP_TRSVLQR(vu, ve, Luu, Lue, Lee, nu, rho) { \
    blasfeo_dtrsv_lnn(nu, Luu, 0, 0, &vu, 0, &vu, 0); \
    if ((rho) > 0) { \
        blasfeo_dgemv_n(rho, nu, -1.0, Lue, 0, 0, &vu, 0, 1.0, &ve, 0, &ve, 0); \
        blasfeo_dtrsv_lnn(rho, Lee, 0, 0, &ve, 0, &ve, 0); \
    } \
}
#define DAOCP_TRSVLQR_T(vu, ve, Luu, Lue, Lee, nu, rho) { \
    if ((rho) > 0) { \
        blasfeo_dtrsv_ltn(rho, Lee, 0, 0, &ve, 0, &ve, 0); \
        blasfeo_dgemv_t(rho, nu, -1.0, Lue, 0, 0, &ve, 0, 1.0, &vu, 0, &vu, 0); \
    } \
    blasfeo_dtrsv_ltn(nu, Luu, 0, 0, &vu, 0, &vu, 0); \
}
#define DAOCP_CONSTRAINT_SUPPORT(c, N, tot, dim, cdim) \
    ((c)->t == N ? tot : cdim[(c)->t] + (((c)->type != DAOCP_BOUND_X && (c)->type != DAOCP_ONLY_X) ? dim[(c)->t] : 0))
void daocp_trsv(f64* x, f64* L, u32 n, u32 stride);
void daocp_trsv_t(f64* x, f64* L, u32 n, u32 stride);
void daocp_fma_mv(f64* y, const f64* A, const f64* x, f64 alpha, u32 ny, u32 nx, u32 stride);
void daocp_fma_mv_temporal_support(f64* y, const f64* A, const f64* x, f64 alpha, u32 ny, u32 nx, u32 stride, const daocp_workspace* wrk, u32 equality);
void daocp_fma_mv_t(f64* y, const f64* A, const f64* x, u32 ny, u32 nx, u32 stride);
void daocp_fma_mm_nt(f64* C, f64* A, f64* B, u32 nr, u32 nc, u32 k, u32 ostride);
void daocp_fms_mm_nt(f64* C, f64* A, f64* B, u32 nr, u32 nc, u32 k, u32 ostride);
u32 daocp_gaussian_elimination(f64* A, f64* J, f64* tmp, u32 nr, u32 nc, u32 nctot, u32 R);
void daocp_GE_transpose(f64* J, f64* mu, u32 m, u32 rho);
void daocp_daxpy(const f64* x, f64* y, f64 a, u32 n);
void daocp_negate(f64* v, u32 n);
f64 daocp_dot(const f64* v, const f64* w, u32 n);
void daocp_pointer_swap(unsigned char** p1, unsigned char** p2);
void daocp_compute_prefix_sum(u32* ca, u32* a, u32 n);

#endif
