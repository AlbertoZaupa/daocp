/*
 * Copyright (c) 2026 Alberto Zaupa
 * SPDX-License-Identifier: MIT
 * See LICENSE in the project root for license information.
 */

#ifndef DAOCP_H
#define DAOCP_H

#include <defs.h>
#include <blasfeo.h>

// Dimensions of a OCP-structured QP.
// State and control dims can be time-varying.
// Same for constraints dimensions.
typedef struct {
    u32 N;
    u32* nx;
    u32* nu;
    u32* nbu;
    u32* nbx;
    u32* ng;
    u32* ne;
    u32 nc_tot;
} daocp_dims;

// QP data in the format accepted by the solver.
typedef struct {
    daocp_dims dims;
    f64* x0;
    struct blasfeo_dmat* BAwt;
    struct blasfeo_dmat* RSQrq;
    f64** Zbx;
    f64** Zbu;
    f64** Zg;
    f64** zbx;
    f64** zbu;
    f64** zg;
    f64** Cx;
    f64** Cu;
    f64** Dx;
    f64** Du;
    f64** cl;
    f64** cu;
    f64** d;
    f64** lbu;
    f64** ubu;
    f64** lbx;
    f64** ubx;
    u32** idxbu;
    u32** idxbx;
} daocp_qp;

// Solution data
typedef struct {
    struct blasfeo_dvec* ux;
    f64** eta;
    f64** lam;
    struct blasfeo_dvec* pi;
} daocp_sol;

// Constraint selection heuristic
typedef enum {
    DAOCP_SELECT_GREEDY = 0,
    DAOCP_SELECT_MOST_VIOLATED = 1
} daocp_selection;

// DAOCP arguments
typedef struct {
    u32 max_iter;
    daocp_selection selection;
    f64 primal_tol;
    f64 dual_tol;
} daocp_args;

// DAOCP EXIT STATUS
typedef enum {
    DAOCP_SOLVED = 0,
    DAOCP_INFEASIBLE = 1,
    DAOCP_MAX_ITER = 2,
    DAOCP_ILL_CONDITIONED = 3
} daocp_status;

typedef enum {
    DAOCP_BOUND_X = 0,
    DAOCP_BOUND_U = 1,
    DAOCP_ONLY_X = 2,
    DAOCP_ONLY_U = 3,
    DAOCP_MIXED = 4
} daocp_constraint_type;

typedef struct {
    u32 t;
    u32 idx;
    daocp_constraint_type type;
    u32 is_upper;
    u32 is_soft;
} daocp_constraint;

typedef struct {
    daocp_constraint* xi2con;
    u32** constraint_status;
    u32 n_active;
    u32 max_t;
    u32 n_valid_intermediate;
} daocp_active_set;

typedef struct {
    daocp_dims* dims;
    daocp_status status;
    daocp_active_set as;
    u32 iters;

    struct blasfeo_dmat* P;
    struct blasfeo_dmat* Luu;
    struct blasfeo_dmat* Lue;
    struct blasfeo_dmat* Lee;
    struct blasfeo_dmat* Ku;
    struct blasfeo_dmat* Ke;
    struct blasfeo_dvec* ux_lqr;
    struct blasfeo_dvec* eta_lqr;
    struct blasfeo_dvec* b;
    f64** u;
    f64** x;
    f64** eta;

    f64** lbx_wrk;
    f64** ubx_wrk;
    f64** lbu_wrk;
    f64** ubu_wrk;
    f64** lg_wrk;
    f64** ug_wrk;
    
    daocp_constraint_type** contypes; 
    u32* cnu;
    u32* rho;
    u32* crho;
    u32* m;
    u32 nx_tot;
    u32 nu_tot;
    u32 nb_tot;
    u32 ng_tot;
    u32 neta;

    f64* xi;
    f64* xis;
    f64* p;
    f64* ps;
    f64* dual_linear;
    f64* dual_intermediate;
    f64* Ld;
    f64* Mu;
    f64* Me;
    u32* xi_sign;
    u32 W_stride;
    u32 nH0;
    u32 singular;
    u32 singular_idx;

    f64** J;
    f64* H;
    f64* h;
    f64* tmp1;
    f64* GEtmp;
    f64* ABtmp;
    struct blasfeo_dmat tmp2;
    struct blasfeo_dvec costate0;
    struct blasfeo_dvec costate1;
} daocp_workspace;

void daocp_args_set_default(daocp_args* args);
u32 daocp_qp_memsize(daocp_dims* dims);
void daocp_qp_memory_assign(daocp_dims* dims, daocp_qp* qp, void* memory);
void daocp_qp_memory_init(daocp_dims* dims, daocp_qp* qp, const f64* x0, const f64** A,
    const f64** B, const f64** w, const f64** R, const f64** S, const f64** Q, const f64** r,
    const f64** q, const f64** lbx, const f64** ubx, const f64** lbu, const f64** ubu,
    const f64** C, const f64** cl, const f64** cu, const f64** Zbx, const f64** Zbu,
    const f64** Zg, const f64** zbx, const f64** zbu, const f64** zg, u32** idxbx,
    u32** idxbxe, u32** idxbu, u32** idxbue, u32** idxg, u32** idxge, u32* nbxe,
    u32* nbue, u32* nge 
);
u32 daocp_workspace_memsize(daocp_dims* dims);
void daocp_workspace_memory_assign(daocp_dims* dims, daocp_qp* qp, daocp_workspace* wrk, void* memory, u32 detect_constr_sparsity);
u32 daocp_sol_memsize(daocp_dims* dims);
void daocp_sol_memory_assign(daocp_dims* dims, daocp_sol* sol, void* memory);

void daocp_solve(daocp_args* args, daocp_qp* qp, daocp_workspace* ws, daocp_sol* sol);
void daocp_update_affine_terms(daocp_workspace* wrk, daocp_qp* qp, 
    const f64* x0, const f64** r, const f64** q);
void daocp_update_problem(daocp_workspace* wrk, daocp_qp* qp,
    const f64* x0, const f64** A, const f64** B, const f64** w, 
    const f64** R, const f64** S, const f64** Q, const f64** r, 
    const f64** q, const f64** lbx, const f64** ubx, const f64** lbu,
    const f64** ubu, const f64** C, const f64** cl, const f64** cu, 
    u32** idxbx, u32** idxbxe, u32** idxbu, u32** idxbue, u32** idxg,
    u32** idxge, u32* nbxe, u32* nbue, u32* nge, u32 discard_ws);
daocp_status daocp_workspace_status(daocp_workspace* ws);
u32 daocp_workspace_iterations(daocp_workspace* ws);


#endif
