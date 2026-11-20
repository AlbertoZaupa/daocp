/*
 * Copyright (c) 2026 Alberto Zaupa
 * SPDX-License-Identifier: MIT
 * See LICENSE in the project root for license information.
 */

#include <internal.h>

void daocp_internal_update_affine_terms(daocp_workspace* wrk, daocp_qp* qp, 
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

void daocp_internal_update_problem(daocp_workspace* wrk, daocp_qp* qp,
    f64* x0, struct blasfeo_dmat* BAwt, struct blasfeo_dmat* RSQrq,
    f64** Cx, f64** Cu, f64** Dx, f64** Du, f64** cl, f64** cu,
    f64** d, f64** lbx, f64** ubx, f64** lbu, f64** ubu,
    u32 discard_ws)
{
    /*
    This routine allows the user to provide an entirely new QP
    (also dynamics, constraints and quadratic terms in the cost
    can change), that follows the same fixed template, meaning
    that the dimensions of the problem (number of state/control
    variables, horizon, number of equality inequality constraints)
    cannot change. Also slack penalties cannot change.
    Data that is not supposed to change must be associated with
    null pointers.
    */
    u32 N = qp->dims.N;
    u32* nx = qp->dims.nx;
    u32* nu = qp->dims.nu;
    u32* ng = qp->dims.ng;
    u32* ne = qp->dims.ne;
    u32* nbx = qp->dims.nbx;
    u32* nbu = qp->dims.nbu;
    // Update x0
    if (x0) memcpy(qp->x0, x0, nx[0]*sizeof(f64));
    // Update dynamics
    if (BAwt) for (u32 t=0; t<N; ++t) 
        blasfeo_dgecp(nx[t]+nu[t]+1, nx[t+1], BAwt+t, 0, 0, qp->BAwt+t, 0, 0);
    // Update cost
    if (RSQrq) for (u32 t=0; t<=N; ++t)
        blasfeo_dgecp(nx[t]+nu[t]+1, nx[t]+nu[t], RSQrq+t, 0, 0, qp->RSQrq+t, 0, 0);
    // Update inequality constraints
    for (u32 t=0; t<=N; ++t) {
        if (t>0 && Cx) memcpy(qp->Cx[t], Cx[t], ng[t]*nx[t]*sizeof(f64));
        if (t<N && Cu) memcpy(qp->Cu[t], Cu[t], ng[t]*nu[t]*sizeof(f64));
        if (cl) memcpy(qp->cl[t], cl[t], ng[t]*sizeof(f64));
        if (cu) memcpy(qp->cu[t], cu[t], ng[t]*sizeof(f64));
    }
    // Update equality constraints
    for (u32 t=0; t<=N; ++t) {
        if (Dx) memcpy(qp->Dx[t], Dx[t], ne[t]*nx[t]*sizeof(f64));
        if (t<N && Du) memcpy(qp->Du[t], Du[t], ne[t]*nu[t]*sizeof(f64));
        if (d) memcpy(qp->d[t], d[t], ne[t]*sizeof(f64));
    }
    // Update bounds
    for (u32 t=0; t<=N; ++t) {
        if (t>0 && lbx) memcpy(qp->lbx[t], lbx[t], nbx[t]*sizeof(f64));
        if (t>0 && ubx) memcpy(qp->ubx[t], ubx[t], nbx[t]*sizeof(f64));
        if (t<N && lbu) memcpy(qp->lbu[t], lbu[t], nbu[t]*sizeof(f64));
        if (t<N && ubu) memcpy(qp->ubu[t], ubu[t], nbu[t]*sizeof(f64));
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