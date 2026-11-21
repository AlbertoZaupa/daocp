/*
 * Copyright (c) 2026 Alberto Zaupa
 * SPDX-License-Identifier: MIT
 * See LICENSE in the project root for license information.
 */

#include <internal.h>

void daocp_update_affine_terms(daocp_workspace* wrk, daocp_qp* qp, 
    f64* x0, struct blasfeo_dvec* rq, f64** lbx, 
    f64** ubx, f64** lbu, f64** ubu, f64** cl, f64** cu)
{   
    /*
    This routine allows only to update the affine terms describing the problem.
    (As in linear MPC)
    By convention, data that is not supposed to change must be associated
    to null pointers.
    */
    u32 N = qp->dims.N;
    u32* nx = qp->dims.nx;
    u32* nu = qp->dims.nu;
    // Update x0
    if (x0) memcpy(qp->x0, x0, nx[0]*sizeof(f64));
    // Update cost
    if (rq) for (u32 t=0; t<=N; ++t)
        blasfeo_drowin(nx[t]+nu[t], 1.0, rq+t, 0, qp->RSQrq+t, nx[t]+nu[t], 0);
    // Update bounds
    u32* nbu = qp->dims.nbu;
    u32* nbx = qp->dims.nbx;
    u32* ng = qp->dims.ng;
    for (u32 t=0; t<=N; ++t) {
        if (t>0 && lbx) memcpy(qp->lbx[t], lbx[t], nbx[t]*sizeof(f64));
        if (t>0 && ubx) memcpy(qp->ubx[t], ubx[t], nbx[t]*sizeof(f64));
        if (t<N && lbu) memcpy(qp->lbu[t], lbu[t], nbu[t]*sizeof(f64));
        if (t<N && ubu) memcpy(qp->ubu[t], ubu[t], nbu[t]*sizeof(f64));
        if (cl) memcpy(qp->cl[t], cl[t], ng[t]*sizeof(f64));
        if (cu) memcpy(qp->cu[t], cu[t], ng[t]*sizeof(f64));
    }

    if (wrk->singular) daocp_reset_working_set(wrk);

    // Solve LQR
    daocp_solve_lqr(wrk, qp);
    daocp_compute_dual_linear_term(wrk, qp);
    wrk->as.n_valid_intermediate = 0;
}

void daocp_update_problem(daocp_workspace* wrk, daocp_qp* qp,
    const f64* x0, const f64** A, const f64** B, const f64** w, 
    const f64** R, const f64** S, const f64** Q, const f64** r, 
    const f64** q, const f64** lbx, const f64** ubx, const f64** lbu,
    const f64** ubu, const f64** C, const f64** cl, const f64** cu, 
    u32** idxbx, u32** idxbxe, u32** idxbu, u32** idxbue, u32** idxg,
    u32** idxge, u32* nbxe, u32* nbue, u32* nge, u32 discard_ws)
{
    /*
    This routine allows the user to provide an entirely new QP
    (also dynamics, constraints and quadratic terms in the cost
    can change), that follows the a fixed template, meaning
    that the dimensions of the problem (number of state/control
    variables, horizon, number of equality inequality constraints)
    cannot change. Also slack penalties cannot change.
    Data that is not supposed to change must be associated with
    null pointers.
    The routine assumes that nx and nu are fixed across the horizon.
    */
    daocp_dims* dims = &qp->dims;
    u32 N = dims->N;
    u32 nx = dims->nx[0];
    u32 nu = dims->nu[0];

    if (x0) memcpy(qp->x0, x0, nx*sizeof(f64));
    // Pack A, B, w
    for (u32 t=0; t<dims->N; ++t) {
        if (B[t]) blasfeo_pack_dmat(nu, nx, B[t], nu, qp->BAwt+t, 0, 0);
        if (A[t]) blasfeo_pack_dmat(nx, nx, A[t], nx, qp->BAwt+t, nu, 0);
        if (w[t]) blasfeo_pack_dmat(1, nx, w[t], 1, qp->BAwt+t, nx+nu, 0);
    }
    // Pack R, S, Q, r, q
    for (u32 t=0; t<dims->N; ++t) {
        if (R[t]) blasfeo_pack_dmat(nu, nu, R[t], nu, qp->RSQrq+t, 0, 0);
        if (S[t]) blasfeo_pack_tran_dmat(nu, nx, S[t], nu, qp->RSQrq+t, nu, 0);
        if (Q[t]) blasfeo_pack_dmat(nx, nx, Q[t], nx, qp->RSQrq+t, nu, nu);
        if (r[t]) blasfeo_pack_dmat(1, nu, r[t], 1, qp->RSQrq+t, nx+nu, 0);
        if (q[t]) blasfeo_pack_dmat(1, nx, q[t], 1, qp->RSQrq+t, nx+nu, nu);
    }
    // Last stage
    if (Q[N]) blasfeo_pack_dmat(nx, nx, Q[N], nx, qp->RSQrq+N, 0, 0);
    if (q[N]) blasfeo_pack_dmat(1, nx, q[N], 1, qp->RSQrq+N, nx, 0);

    // Pack state bounds and corresponding equalities
    for (u32 t=1; t<N+1; ++t) {
        if (lbx[t]) for (u32 i=0; i<dims->nbx[t]; ++i) qp->lbx[t][i] = lbx[t][idxbx[t][i]];
        if (ubx[t]) for (u32 i=0; i<dims->nbx[t]; ++i) qp->ubx[t][i] = ubx[t][idxbx[t][i]];

        if (lbx[t]) for (u32 i=0; i<nbxe[t]; ++i) qp->d[t][i] = lbx[t][idxbxe[t][i]];
    }
    // Pack input bounds
    for (u32 t=0; t<N; ++t) {
        if (lbu[t]) for (u32 i=0; i<dims->nbu[t]; ++i) qp->lbu[t][i] = lbu[t][idxbu[t][i]];
        if (ubu[t]) for (u32 i=0; i<dims->nbu[t]; ++i) qp->ubu[t][i] = ubu[t][idxbu[t][i]];

        if (lbu[t]) for (u32 i=0; i<nbue[t]; ++i)
            qp->d[t][(t!=0?nbxe[t]:0)+i] = lbu[t][idxbue[t][i]];
    }
    // Pack general constraints
    for (u32 t=0; t<N+1; ++t) {
        if (cl[t]) for (u32 i=0; i<dims->ng[t]; ++i) qp->cl[t][i] = cl[t][idxg[t][i]];
        if (cu[t]) for (u32 i=0; i<dims->ng[t]; ++i) qp->cu[t][i] = cu[t][idxg[t][i]];
        
        // State constraint row
        if (t!=0 && C[t]) 
            for (u32 i=0; i<dims->ng[t]; ++i) 
                memcpy(qp->Cx[t]+i*nx, C[t]+idxg[t][i]*(nx+(t!=N?nu:0)) + (t!=N?nu:0), nx*sizeof(f64));
        
        // Input constraint row
        if (t!=N && C[t])
            for (u32 i=0; i<dims->ng[t]; ++i)
                memcpy(qp->Cu[t]+i*nu, C[t]+idxg[t][i]*(nu+(t!=0?nx:0)), nu*sizeof(f64));

        // Equality constraints from C
        if (cl[t]) for (u32 i=0; i<nge[t]; ++i)
            qp->d[t][(t!=0?nbxe[t]:0)+(t!=N?nbue[t]:0)+i] = cl[t][idxge[t][i]];
        if (C[t]) for (u32 i=0; i<nge[t]; ++i) {
            if (t!=0) memcpy(qp->Dx[t]+(i+nbxe[t]+(t!=N?nbue[t]:0))*nx, C[t]+idxge[t][i]*(nx+(t!=N?nu:0)) + (t!=N?nu:0), nx*sizeof(f64));
            if (t!=N) memcpy(qp->Du[t]+(i+nbue[t]+(t!=0?nbxe[t]:0))*nu, C[t]+idxge[t][i]*(nu+(t!=0?nx:0)), nu*sizeof(f64));
        } 
    }
    
    // Compute primal factorizations.
    daocp_solve_riccati(wrk, qp);
    daocp_solve_lqr(wrk, qp);

    // We reset the working set if prompted to do so, if the cached
    // ws is singular, or if we detect singularity
    // while rebuilding the dual hessian.
    if (discard_ws || wrk->singular || daocp_compute_chol_from_scratch(wrk, qp))
        daocp_reset_working_set(wrk);
    daocp_compute_dual_linear_term(wrk, qp);
    wrk->as.n_valid_intermediate = 0;
}