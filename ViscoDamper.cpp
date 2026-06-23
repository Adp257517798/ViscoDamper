/* ****************************************************************** **
**    OpenSees - Open System for Earthquake Engineering Simulation    **
**          Pacific Earthquake Engineering Research Center            **
**                                                                    **
**                                                                    **
** (C) Copyright 1999, The Regents of the University of California    **
** All Rights Reserved.                                               **
**                                                                    **
** Commercial use of this program without express permission of the   **
** University of California, Berkeley, is strictly prohibited.  See   **
** file 'COPYRIGHT'  in main directory for information on usage and   **
** redistribution,  and for a DISCLAIMER OF ALL WARRANTIES.           **
**                                                                    **
** Developed by:                                                      **
**   Frank McKenna (fmckenna@ce.berkeley.edu)                         **
**   Gregory L. Fenves (fenves@ce.berkeley.edu)                       **
**   Filip C. Filippou (filippou@ce.berkeley.edu)                     **
**                                                                    **
** ****************************************************************** */

// Written by: Ajaykumar D. Patel, University at Buffalo, NY
// Created: March 16, 2026
// Updated: June  23, 2026
//
// Description: Numerical model for a 3D viscoelastic damper exhibiting
//              frequency-dependent viscoelastic behavior.
//
// Reference:
// Makris, N., and Constantinou, M. C. (1990). "Viscous dampers: Testing,
// modeling, and application in vibration and seismic isolation."
// Technical Report NCEER-90-0028, University at Buffalo.
//
// =========================================================================
// COMMAND
// =========================================================================
//  element ViscoDamper $tag $iNode $jNode
//      $lambda_h $Co_h $r_h $q_h
//      $lambda_v $Co_v $r_v $q_v
//      <$K $D1 $D2 $N>
//      <$mem>
//      <$x1 $x2 $x3  $y1 $y2 $y3>      <- orientation
//      <$Tol $N_iter>                  <- convergence parameters
//
// Inputs:
// $lambda_h(v)  : Relaxation time in the horizontal (vertical) direction
// $Co_h(v)      : Damping coefficient at zero frequency in the horizontal (vertical) direction
// $r_h(v)       : Order of the fractional derivative of stress in the horizontal (vertical) direction
// $q_h(v)       : Order of the fractional derivative of strain in the horizontal (vertical) direction
// $K            : Pseudo-unloading stiffness for viscoelastic behavior (default = 1.0)
// $D1           : Limit for viscoelastic behavior in the horizontal direction (default = 1e20)
// $D2           : Limit for viscoelastic–plastic behavior in the horizontal direction (default = 2e20)
// $N            : Exponent for the viscoplastic model (default = 1.0)
// $mem          : Memory size for the fractional derivative (default = 500)
// <$x1 $x2 $x3> : Vector components in the local x-direction
// <$y1 $y2 $y3> : Vector components in the local y-direction (default = -1 0 0)
// $Tol          : Tolerance for solving the nonlinear equation for viscoplastic behavior (default = 1e-8)
// $N_iter       : Maximum number of iterations for solving the nonlinear equation (default = 200)

#include "ViscoDamper.h"

#include <Domain.h>
#include <Node.h>
#include <Channel.h>
#include <FEM_ObjectBroker.h>
#include <Renderer.h>
#include <Information.h>
#include <ElementResponse.h>
#include <elementAPI.h>
#include <G3Globals.h>
#include <Message.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>

using namespace std;
#include <iostream>

// -----------------------------------------------------------------------
// static class members
// -----------------------------------------------------------------------
Matrix ViscoDamper::theMatrix(12, 12);
Vector ViscoDamper::theVector(12);

static int numViscoDamper = 0;

// -----------------------------------------------------------------------
// OPS_ViscoDamper
//
// Arg count table:
//   11 = tag i j  lam_h Co_h r_h q_h  lam_v Co_v r_v q_v
//   15 = 11 + K D1 D2 N
//   16 = 15 + mem
//   22 = 16 + x1 x2 x3  y1 y2 y3      
//   24 = 22 + Tol N_iter              
// -----------------------------------------------------------------------
void* OPS_ViscoDamper()
{
    if (numViscoDamper == 0) {
        opserr << "ViscoDamper element - Written by Ajaykumar Patel, University at Buffalo, 2026\n";
        numViscoDamper++;
    }

    Element* theEle = 0;
    int numArgs = OPS_GetNumRemainingInputArgs();

    if (numArgs == 0) {
        theEle = new ViscoDamper();
        return theEle;
    }

    if (numArgs != 11 && numArgs != 15 && numArgs != 16 &&
        numArgs != 22 && numArgs != 24) {
        opserr << "ERROR ViscoDamper: incorrect #args (" << numArgs << ").\n"
            << "  element ViscoDamper $tag $iNode $jNode\n"
            << "      $lambda_h $Co_h $r_h $q_h\n"
            << "      $lambda_v $Co_v $r_v $q_v\n"
            << "      <$K $D1 $D2 $N>\n"
            << "      <$mem>\n"
            << "      <$x1 $x2 $x3>  <$y1 $y2 $y3>\n"
            << "      <$Tol $N_iter>\n";
        return theEle;
    }

    // --- ints: tag iNode jNode ---
    int iData[3];
    int numData = 3;
    if (OPS_GetIntInput(&numData, iData) != 0) {
        opserr << "WARNING ViscoDamper: invalid tags.\n";
        return 0;
    }
    int eleTag = iData[0];

    // --- 8 mandatory doubles ---
    double dData[8];
    numData = 8;
    if (OPS_GetDoubleInput(&numData, dData) != 0) {
        opserr << "WARNING ViscoDamper: error reading material params, element "
            << eleTag << endln;
        return 0;
    }
    double lam_h = dData[0], Co_h = dData[1], r_h = dData[2], q_h = dData[3];
    double lam_v = dData[4], Co_v = dData[5], r_v = dData[6], q_v = dData[7];

    // --- optional VP params ---
    double K = 1.0, D1 = 1.0e20, D2 = 2.0e20, N_vp = 1.0;
    if (numArgs >= 15) {
        double vpData[4];
        numData = 4;
        if (OPS_GetDoubleInput(&numData, vpData) != 0) {
            opserr << "WARNING ViscoDamper: error reading VP params, element "
                << eleTag << endln;
            return 0;
        }
        K = vpData[0]; D1 = vpData[1]; D2 = vpData[2]; N_vp = vpData[3];
    }

    // --- optional mem ---
    int mem = 500;
    if (numArgs >= 16) {                           // BUG 1 FIX: was "if (numArgs >= 16{"
        numData = 1;
        if (OPS_GetIntInput(&numData, &mem) != 0) {
            opserr << "WARNING ViscoDamper: error reading mem, element "
                << eleTag << endln;
            return 0;
        }
    }

    // --- optional orientation vectors ---
    // Default y = (-1,0,0) — for vertical damper
    // Default x = empty (size 0) — computed from node geometry in setUp.
    Vector x(0);
    Vector y(3); y(0) = -1.0; y(1) = 0.0; y(2) = 0.0;

    if (numArgs >= 22) {
        x.resize(3);
        double val;
        numData = 1;
        for (int i = 0; i < 3; i++) {
            if (OPS_GetDoubleInput(&numData, &val) != 0) {
                opserr << "WARNING ViscoDamper: error reading x orientation, element "
                    << eleTag << endln;
                return 0;
            }
            x(i) = val;
        }
        for (int i = 0; i < 3; i++) {
            if (OPS_GetDoubleInput(&numData, &val) != 0) {
                opserr << "WARNING ViscoDamper: error reading y orientation, element "
                    << eleTag << endln;
                return 0;
            }
            y(i) = val;
        }
    }

    // --- optional Tol and N_iter ---
    double Tol = 1.0e-8;
    int    N_iter = 200;
    if (numArgs == 24) {
        numData = 1;
        if (OPS_GetDoubleInput(&numData, &Tol) != 0) {
            opserr << "WARNING ViscoDamper: error reading Tol, element "
                << eleTag << endln;
            return 0;
        }
        numData = 1;
        if (OPS_GetIntInput(&numData, &N_iter) != 0) {
            opserr << "WARNING ViscoDamper: error reading N_iter, element "
                << eleTag << endln;
            return 0;
        }
    }

    // ---------------------------------------------------------------
    // INPUT VALIDATION
    // ---------------------------------------------------------------

    // r and q must be positive (non-zero, non-negative)
    if (r_h <= 0.0) {
        opserr << "ERROR ViscoDamper: r_h must be > 0, got "
            << r_h << ", element " << eleTag << endln;
        return 0;
    }
    if (q_h <= 0.0) {
        opserr << "ERROR ViscoDamper: q_h must be > 0, got "
            << q_h << ", element " << eleTag << endln;
        return 0;
    }
    if (r_v <= 0.0) {
        opserr << "ERROR ViscoDamper: r_v must be > 0, got "
            << r_v << ", element " << eleTag << endln;
        return 0;
    }
    if (q_v <= 0.0) {
        opserr << "ERROR ViscoDamper: q_v must be > 0, got "
            << q_v << ", element " << eleTag << endln;
        return 0;
    }

    // D2 (u_end) must be greater than D1 (u_start) for blending to work
    // Convention: D1 = u_start (smaller threshold), D2 = u_end (larger)
    if (numArgs >= 15 && D2 <= D1) {
        opserr << "ERROR ViscoDamper: D2 (u_end=" << D2
            << ") must be > D1 (u_start=" << D1
            << ") for element " << eleTag << endln;
        return 0;
    }

    int ndm = OPS_GetNDM();
    int ndf = OPS_GetNDF();
    if (ndm == 3) {
        if (ndf != 6)
            opserr << "WARNING ViscoDamper: need ndf=6, element "
            << eleTag << endln;
        theEle = new ViscoDamper(eleTag, iData[1], iData[2],
            lam_h, Co_h, r_h, q_h,
            lam_v, Co_v, r_v, q_v,
            K, D1, D2, N_vp, mem,
            Tol, N_iter,
            y, x);
    }

    if (theEle == 0)
        opserr << "WARNING ViscoDamper: out of memory, element "
        << eleTag << endln;

    return theEle;
}

// -----------------------------------------------------------------------
// Full constructor
// -----------------------------------------------------------------------
ViscoDamper::ViscoDamper(
    int eleTag, int Nd1, int Nd2,
    double l_h, double c_h, double rH, double qH,
    double l_v, double c_v, double rV, double qV,
    double k, double d1, double d2, double nExp,
    int m, double tlr, int nmax,
    const Vector& _y, const Vector& _x)
    : Element(eleTag, ELE_TAG_ViscoDamper),
    connectedExternalNodes(2),
    x(_x), y(_y),
    Tol(tlr), N_iter(nmax),
    lambda_h(l_h), Co_h(c_h), r_h(rH), q_h(qH),
    lambdas_h(c_h / k),
    lambda_v(l_v), Co_v(c_v), r_v(rV), q_v(qV),
    K(k), D1(d1), D2(d2), N(nExp),
    mem(m),
    L(0.0), dt(0.0), tCurrent(0.0), tCommit(0.0),
    fy_1(1.0e-6), fy_2(1.0e-6),
    fy_1C(1.0e-6), fy_2C(1.0e-6),
    qb(6), qbC(6), kb(6, 6), kbInit(6, 6),
    Tgl(12, 12), Tlb(6, 12), ul(12), theLoad(12)
{
    connectedExternalNodes(0) = Nd1;
    connectedExternalNodes(1) = Nd2;
    theNodes[0] = theNodes[1] = 0;

    computeWeights();
    buildKbInit();
    this->revertToStart();
}

// -----------------------------------------------------------------------
// Default constructor
// -----------------------------------------------------------------------
ViscoDamper::ViscoDamper()
    : Element(0, ELE_TAG_ViscoDamper),
    connectedExternalNodes(2),
    x(0), y(3),
    Tol(1.0e-8), N_iter(200),
    lambda_h(0.0), Co_h(0.0), r_h(0.5), q_h(0.5),
    lambdas_h(0.0),
    lambda_v(0.0), Co_v(0.0), r_v(0.5), q_v(0.5),
    K(1.0), D1(1.0e20), D2(2.0e20), N(1.0),
    mem(1000),
    L(0.0), dt(0.0), tCurrent(0.0), tCommit(0.0),
    fy_1(1.0e-6), fy_2(1.0e-6),
    fy_1C(1.0e-6), fy_2C(1.0e-6),
    qb(6), qbC(6), kb(6, 6), kbInit(6, 6),
    Tgl(12, 12), Tlb(6, 12), ul(12), theLoad(12)
{
    theNodes[0] = theNodes[1] = 0;
    y(0) = -1.0; y(1) = 0.0; y(2) = 0.0;
}

ViscoDamper::~ViscoDamper() {}

// -----------------------------------------------------------------------
// buildKbInit
// kbInit is ZERO — damper contributes no stiffness to eigenvalue analysis.
// Both getInitialStiff() and getMass() return zero matrices, so the damper
// is invisible to modal/eigenvalue analysis, as physically intended for a
// purely rate-dependent device.
// -----------------------------------------------------------------------
void ViscoDamper::buildKbInit()
{
    kbInit.Zero();
}

// -----------------------------------------------------------------------
// Node / DOF accessors
// -----------------------------------------------------------------------
int ViscoDamper::getNumExternalNodes() const { return 2; }
const ID& ViscoDamper::getExternalNodes() { return connectedExternalNodes; }
Node** ViscoDamper::getNodePtrs() { return theNodes; }
int ViscoDamper::getNumDOF() { return 12; }

// -----------------------------------------------------------------------
// setDomain
// -----------------------------------------------------------------------
void ViscoDamper::setDomain(Domain* theDomain)
{
    if (!theDomain) { theNodes[0] = theNodes[1] = 0; return; }

    theNodes[0] = theDomain->getNode(connectedExternalNodes(0));
    theNodes[1] = theDomain->getNode(connectedExternalNodes(1));

    if (!theNodes[0]) {
        opserr << "WARNING ViscoDamper::setDomain - Nd1 "
            << connectedExternalNodes(0) << " missing, element "
            << this->getTag() << endln;
        return;
    }
    if (!theNodes[1]) {
        opserr << "WARNING ViscoDamper::setDomain - Nd2 "
            << connectedExternalNodes(1) << " missing, element "
            << this->getTag() << endln;
        return;
    }
    if (theNodes[0]->getNumberDOF() != 6 || theNodes[1]->getNumberDOF() != 6) {
        opserr << "ViscoDamper::setDomain - nodes need 6 DOF, element "
            << this->getTag() << endln;
        return;
    }

    this->DomainComponent::setDomain(theDomain);
    this->setUp();
}

// -----------------------------------------------------------------------
// commitState
// -----------------------------------------------------------------------
int ViscoDamper::commitState()
{
    int errCode = 0;
    qbC = qb;
    u0_histC = u0_hist; u1_histC = u1_hist; u2_histC = u2_hist;
    F0_histC = F0_hist; F1_histC = F1_hist; F2_histC = F2_hist;
    fy_1C = fy_1; fy_2C = fy_2;
    tCommit = tCurrent;
    errCode += this->Element::commitState();
    return errCode;
}

// -----------------------------------------------------------------------
// revertToLastCommit
// -----------------------------------------------------------------------
int ViscoDamper::revertToLastCommit()
{
    qb = qbC;
    u0_hist = u0_histC; u1_hist = u1_histC; u2_hist = u2_histC;
    F0_hist = F0_histC; F1_hist = F1_histC; F2_hist = F2_histC;
    fy_1 = fy_1C; fy_2 = fy_2C;
    return 0;
}

// -----------------------------------------------------------------------
// revertToStart
// -----------------------------------------------------------------------
int ViscoDamper::revertToStart()
{
    qb.Zero(); qbC.Zero();

    // kb is initialised
    kb.Zero();

    u0_hist.clear(); u1_hist.clear(); u2_hist.clear();
    F0_hist.clear(); F1_hist.clear(); F2_hist.clear();
    u0_histC.clear(); u1_histC.clear(); u2_histC.clear();
    F0_histC.clear(); F1_histC.clear(); F2_histC.clear();
    fy_1 = fy_2 = 1.0e-6;
    fy_1C = fy_2C = 1.0e-6;
    tCurrent = tCommit = 0.0; dt = 0.0;
    return 0;
}

// -----------------------------------------------------------------------
// computeWeights
// -----------------------------------------------------------------------
void ViscoDamper::computeWeights()
{
    fact_r_h.assign(mem + 1, 0.0); fact_q_h.assign(mem + 1, 0.0);
    fact_r_v.assign(mem + 1, 0.0); fact_q_v.assign(mem + 1, 0.0);
    fact_r_h[0] = fact_q_h[0] = 1.0;
    fact_r_v[0] = fact_q_v[0] = 1.0;
    for (int k = 1; k <= mem; k++) {
        double inv = 1.0 / (double)k;
        fact_r_h[k] = fact_r_h[k - 1] * (1.0 - (r_h + 1.0) * inv);
        fact_q_h[k] = fact_q_h[k - 1] * (1.0 - (q_h + 1.0) * inv);
        fact_r_v[k] = fact_r_v[k - 1] * (1.0 - (r_v + 1.0) * inv);
        fact_q_v[k] = fact_q_v[k - 1] * (1.0 - (q_v + 1.0) * inv);
    }
}

// -----------------------------------------------------------------------
// computeSigmas
// -----------------------------------------------------------------------
static void computeSigmas(
    const std::vector<double>& u_hist,
    const std::vector<double>& F_hist,
    const std::vector<double>& fact_r,
    const std::vector<double>& fact_q,
    int mem,
    double& sigma_u, double& sigma_P)
{
    int nU = (int)u_hist.size(), nF = (int)F_hist.size();
    sigma_u = 0.0; sigma_P = 0.0;
    int lMax = (nU - 1 < mem) ? nU - 1 : mem;
    for (int l = 0; l <= lMax; l++)
        sigma_u += fact_q[l] * u_hist[nU - 1 - l];
    int mMax = (nF < mem) ? nF : mem;
    for (int m = 1; m <= mMax; m++)
        sigma_P += fact_r[m] * F_hist[nF - m];
}

// -----------------------------------------------------------------------
// computeForce_VE
// -----------------------------------------------------------------------
double ViscoDamper::computeForce_VE(
    double u,
    const std::vector<double>& u_hist,
    const std::vector<double>& F_hist,
    const std::vector<double>& fact_r,
    const std::vector<double>& fact_q,
    double lambda, double Co, double r, double q)
{
    if (u_hist.empty()) return 0.0;
    double h_r = pow(dt, r), h_q = pow(dt, q);
    double denom = h_r * h_q + lambda * h_q;
    if (fabs(denom) < DBL_EPSILON) return 0.0;
    double su, sP;
    computeSigmas(u_hist, F_hist, fact_r, fact_q, mem, su, sP);
    return (Co * h_r * su - lambda * h_q * sP) / denom;
}

// -----------------------------------------------------------------------
// evalVP — evaluate f(x) and f'(x) for the VP residual equation
//
//   f(x)  = sgn(x)*|x/fy|^N  +  B*x  -  C  =  0
//   f'(x) = N*|x/fy|^(N-1)/fy  +  B
//
// f'(x) > 0 always (B > 0, N > 0) so f is STRICTLY MONOTONE INCREASING.
// This guarantees a unique root and a valid bracket can always be found.
// -----------------------------------------------------------------------
static void evalVP(double x, double fy, double N, double B, double C,
    double& fx, double& dfx)
{
    double absx = fabs(x);
    double signx = (x > 0.0) ? 1.0 : (x < 0.0) ? -1.0 : 0.0;

    double absxN, dabsxN;
    if (absx < DBL_EPSILON) {
        absxN = 0.0;
        dabsxN = (N >= 1.0) ? 0.0 : 1.0e30;
    }
    else {
        double ratio = absx / fy;
        absxN = pow(ratio, N);
        dabsxN = N * pow(ratio, N - 1.0) / fy;
    }

    fx = signx * absxN + B * x - C;
    dfx = dabsxN + B;
}

// -----------------------------------------------------------------------
// computeForce_VP — VP force with hybrid bracketed Newton-Raphson solver
//
// Algorithm (guaranteed convergence for any N > 0, B > 0):
//
//  STEP 1 — Establish bracket [xlo, xhi] such that f(xlo)<0 < f(xhi).
//    Because f is strictly monotone, exactly one root exists.
//    Start from the best initial guess (last committed force or Fve),
//    then expand the bracket exponentially until it straddles zero.
//
//  STEP 2 — Hybrid iteration (Brent-style):
//    At each step:
//      a) Try a Newton-Raphson step:  x_new = x - f(x)/f'(x)
//      b) Accept it IF it stays inside [xlo, xhi]
//      c) Otherwise fall back to BISECTION: x_new = (xlo + xhi) / 2
//    Update the bracket after each step.
//
//  Properties:
//    - Globally convergent (bisection fallback guarantees progress)
//    - Quadratic convergence near root (Newton steps dominate once close)
//    - Safe for all N including N < 1 (no blow-up near x=0)
//    - Works even with poor initial guess
// -----------------------------------------------------------------------
double ViscoDamper::computeForce_VP(
    double u,
    const std::vector<double>& u_hist,
    const std::vector<double>& F_hist,
    const std::vector<double>& fact_r,
    const std::vector<double>& fact_q,
    double lambda, double Co, double r, double q,
    double lambdas, double& fy)
{
    if (u_hist.empty()) return 0.0;

    double h_r = pow(dt, r), h_q = pow(dt, q);
    double denom = h_r * h_q + lambda * h_q;
    if (fabs(denom) < DBL_EPSILON) return 0.0;

    double su, sP;
    computeSigmas(u_hist, F_hist, fact_r, fact_q, mem, su, sP);

    double Fve = (Co * h_r * su - lambda * h_q * sP) / denom;

    // ---- VE region ----
    if (fabs(u) <= D1) {
        fy = std::max(fabs(Fve), 1.0e-6);
        return Fve;
    }

    // ---- VP region — fy NOT updated here ----
    int nF = (int)F_hist.size();
    double B = lambdas / (h_r * fy);
    double C = (Co * su) / (h_q * fy) - (lambdas * sP) / (h_r * fy);

    // --- STEP 1: bracket ---
    double x0 = (nF > 0) ? F_hist[nF - 1] : Fve;
    double fx0, dfdum;
    evalVP(x0, fy, N, B, C, fx0, dfdum);

    double xlo, xhi, flo, fhi;
    if (fx0 < 0.0) {
        xlo = x0; flo = fx0;
        double step = std::max(fabs(x0), 1.0) * 0.1 + 1.0;
        xhi = x0 + step;
        evalVP(xhi, fy, N, B, C, fhi, dfdum);
        for (int k = 0; k < 64 && fhi <= 0.0; k++) {
            step *= 2.0; xhi = x0 + step;
            evalVP(xhi, fy, N, B, C, fhi, dfdum);
        }
    }
    else {
        xhi = x0; fhi = fx0;
        double step = std::max(fabs(x0), 1.0) * 0.1 + 1.0;
        xlo = x0 - step;
        evalVP(xlo, fy, N, B, C, flo, dfdum);
        for (int k = 0; k < 64 && flo >= 0.0; k++) {
            step *= 2.0; xlo = x0 - step;
            evalVP(xlo, fy, N, B, C, flo, dfdum);
        }
    }

    if (flo * fhi > 0.0) {
        opserr << "WARNING ViscoDamper::computeForce_VP - "
            << "bracket not found, returning VE force, element "
            << this->getTag() << endln;
        return Fve;
    }

    // --- STEP 2: hybrid bracketed Newton-Raphson ---
    double x_sol = x0;
    double fx_sol, dfx_sol;
    evalVP(x_sol, fy, N, B, C, fx_sol, dfx_sol);

    for (int iter = 0; iter < N_iter; iter++) {
        if (fabs(fx_sol) < Tol && fabs(xhi - xlo) < Tol) break;

        double x_nr = x_sol;
        if (fabs(dfx_sol) > DBL_EPSILON)
            x_nr = x_sol - fx_sol / dfx_sol;

        double x_new;
        if (x_nr > xlo && x_nr < xhi)
            x_new = x_nr;
        else
            x_new = 0.5 * (xlo + xhi);

        double fx_new, dfx_new;
        evalVP(x_new, fy, N, B, C, fx_new, dfx_new);

        if (fx_new < 0.0) { xlo = x_new; flo = fx_new; }
        else { xhi = x_new; fhi = fx_new; }

        x_sol = x_new; fx_sol = fx_new; dfx_sol = dfx_new;
    }

    double Fvp = x_sol;

    // ---- blending ----
    double span = D1 - D2;
    if (fabs(span) < DBL_EPSILON) return Fvp;
    double w1 = (fabs(u) - D2) / span;
    w1 = std::max(0.0, std::min(1.0, w1));
    return w1 * Fve + (1.0 - w1) * Fvp;
}

// -----------------------------------------------------------------------
// update
// -----------------------------------------------------------------------
int ViscoDamper::update()
{
    const Vector& dsp1 = theNodes[0]->getTrialDisp();
    const Vector& dsp2 = theNodes[1]->getTrialDisp();
    const Vector& vel1 = theNodes[0]->getTrialVel();
    const Vector& vel2 = theNodes[1]->getTrialVel();

    static Vector ug(12), ugdot(12);
    for (int i = 0; i < 6; i++) {
        ug(i) = dsp1(i);    ugdot(i) = vel1(i);
        ug(i + 6) = dsp2(i);  ugdot(i + 6) = vel2(i);
    }

    ul.addMatrixVector(0.0, Tgl, ug, 1.0);
    static Vector ub(6);
    ub.addMatrixVector(0.0, Tlb, ul, 1.0);

    tCurrent = (this->getDomain())->getCurrentTime();
    dt = tCurrent - tCommit;
    if (dt < DBL_EPSILON) dt = 1.0e-8;

    double u0 = ub(0), u1 = ub(1), u2 = ub(2);

    // build trial histories
    std::vector<double> u0_t = u0_histC; u0_t.push_back(u0);
    std::vector<double> u1_t = u1_histC; u1_t.push_back(u1);
    std::vector<double> u2_t = u2_histC; u2_t.push_back(u2);
    while ((int)u0_t.size() > mem + 1) u0_t.erase(u0_t.begin());
    while ((int)u1_t.size() > mem + 1) u1_t.erase(u1_t.begin());
    while ((int)u2_t.size() > mem + 1) u2_t.erase(u2_t.begin());

    std::vector<double> F0_t = F0_histC;
    std::vector<double> F1_t = F1_histC;
    std::vector<double> F2_t = F2_histC;
    while ((int)F0_t.size() > mem) F0_t.erase(F0_t.begin());
    while ((int)F1_t.size() > mem) F1_t.erase(F1_t.begin());
    while ((int)F2_t.size() > mem) F2_t.erase(F2_t.begin());

    fy_1 = fy_1C; fy_2 = fy_2C;

    // DOF 0: axial — purely VE
    double F0 = computeForce_VE(u0, u0_t, F0_t, fact_r_v, fact_q_v, lambda_v, Co_v, r_v, q_v);
    // DOF 1,2: shear — VE + VP
    double F1 = computeForce_VP(u1, u1_t, F1_t, fact_r_h, fact_q_h, lambda_h, Co_h, r_h, q_h, lambdas_h, fy_1);
    double F2 = computeForce_VP(u2, u2_t, F2_t, fact_r_h, fact_q_h, lambda_h, Co_h, r_h, q_h, lambdas_h, fy_2);

    u0_hist = u0_t; u1_hist = u1_t; u2_hist = u2_t;
    F0_hist = F0_t; F0_hist.push_back(F0);
    F1_hist = F1_t; F1_hist.push_back(F1);
    F2_hist = F2_t; F2_hist.push_back(F2);
    while ((int)F0_hist.size() > mem + 1) F0_hist.erase(F0_hist.begin());
    while ((int)F1_hist.size() > mem + 1) F1_hist.erase(F1_hist.begin());
    while ((int)F2_hist.size() > mem + 1) F2_hist.erase(F2_hist.begin());

    qb.Zero();
    qb(0) = F0; qb(1) = F1; qb(2) = F2;

    // Secant stiffness.
    // When u==0 uses small number.
    kb.Zero();
    kb(0, 0) = (fabs(u0) > DBL_EPSILON) ? F0 / u0 : DBL_EPSILON;
    kb(1, 1) = (fabs(u1) > DBL_EPSILON) ? F1 / u1 : DBL_EPSILON;
    kb(2, 2) = (fabs(u2) > DBL_EPSILON) ? F2 / u2 : DBL_EPSILON;

    return 0;
}

// -----------------------------------------------------------------------
// getTangentStiff / getInitialStiff / getDamp / getMass
// -----------------------------------------------------------------------
const Matrix& ViscoDamper::getTangentStiff()
{
    theMatrix.Zero();
    static Matrix kl(12, 12);
    kl.addMatrixTripleProduct(0.0, Tlb, kb, 1.0);
    theMatrix.addMatrixTripleProduct(0.0, Tgl, kl, 1.0);
    return theMatrix;
}

const Matrix& ViscoDamper::getInitialStiff()
{
    theMatrix.Zero();
    static Matrix kl(12, 12);
    kl.addMatrixTripleProduct(0.0, Tlb, kbInit, 1.0);
    theMatrix.addMatrixTripleProduct(0.0, Tgl, kl, 1.0);
    return theMatrix;
}

const Matrix& ViscoDamper::getDamp() { theMatrix.Zero(); return theMatrix; }
const Matrix& ViscoDamper::getMass() { theMatrix.Zero(); return theMatrix; }

// -----------------------------------------------------------------------
// load handling
// -----------------------------------------------------------------------
void ViscoDamper::zeroLoad() { theLoad.Zero(); }

int ViscoDamper::addLoad(ElementalLoad* theELoad, double loadFactor)
{
    opserr << "ViscoDamper::addLoad() - unknown load type, element "
        << this->getTag() << endln;
    return -1;
}

int ViscoDamper::addInertiaLoadToUnbalance(const Vector& accel)
{
    return 0;
}

// -----------------------------------------------------------------------
// getResistingForce
// -----------------------------------------------------------------------
const Vector& ViscoDamper::getResistingForce()
{
    theVector.Zero();
    static Vector ql(12);
    ql.addMatrixTransposeVector(0.0, Tlb, qb, 1.0);
    theVector.addMatrixTransposeVector(0.0, Tgl, ql, 1.0);
    return theVector;
}

const Vector& ViscoDamper::getResistingForceIncInertia()
{
    this->getResistingForce();
    theVector.addVector(1.0, theLoad, -1.0);
    return theVector;
}

// -----------------------------------------------------------------------
// sendSelf / recvSelf
// -----------------------------------------------------------------------
int ViscoDamper::sendSelf(int commitTag, Channel& sChannel)
{
    static Vector data(19);
    data(0) = this->getTag();
    data(1) = lambda_h; data(2) = Co_h;  data(3) = r_h;  data(4) = q_h;
    data(5) = lambda_v; data(6) = Co_v;  data(7) = r_v;  data(8) = q_v;
    data(9) = K; data(10) = D1; data(11) = D2; data(12) = N;
    data(13) = (double)mem;
    data(14) = Tol;
    data(15) = (double)N_iter;
    data(16) = (double)x.Size();
    data(17) = (double)y.Size();
    data(18) = 0.0;
    sChannel.sendVector(0, commitTag, data);
    sChannel.sendID(0, commitTag, connectedExternalNodes);
    if (x.Size() == 3) sChannel.sendVector(0, commitTag, x);
    if (y.Size() == 3) sChannel.sendVector(0, commitTag, y);
    return 0;
}

int ViscoDamper::recvSelf(int commitTag, Channel& rChannel,
    FEM_ObjectBroker& theBroker)
{
    static Vector data(19);
    rChannel.recvVector(0, commitTag, data);
    this->setTag((int)data(0));
    lambda_h = data(1); Co_h = data(2); r_h = data(3); q_h = data(4);
    lambda_v = data(5); Co_v = data(6); r_v = data(7); q_v = data(8);
    K = data(9); D1 = data(10); D2 = data(11); N = data(12);
    mem = (int)data(13);
    Tol = data(14);
    N_iter = (int)data(15);
    rChannel.recvID(0, commitTag, connectedExternalNodes);
    if ((int)data(16) == 3) { x.resize(3); rChannel.recvVector(0, commitTag, x); }
    if ((int)data(17) == 3) { y.resize(3); rChannel.recvVector(0, commitTag, y); }
    lambdas_h = Co_h / K;
    computeWeights();
    buildKbInit();
    this->revertToStart();
    return 0;
}

// -----------------------------------------------------------------------
// displaySelf
// -----------------------------------------------------------------------
int ViscoDamper::displaySelf(Renderer& theViewer,
    int displayMode, float fact, const char** modes, int numMode)
{
    static Vector v1(3), v2(3);
    theNodes[0]->getDisplayCrds(v1, fact, displayMode);
    theNodes[1]->getDisplayCrds(v2, fact, displayMode);
    return theViewer.drawLine(v1, v2, 1.0, 1.0, this->getTag());
}

// -----------------------------------------------------------------------
// Print
// -----------------------------------------------------------------------
void ViscoDamper::Print(OPS_Stream& s, int flag)
{
    if (flag == OPS_PRINT_CURRENTSTATE) {
        s << "************************************************************" << endln;
        s << "Element: " << this->getTag() << "  type: ViscoDamper"
            << "  iNode: " << connectedExternalNodes(0)
            << "  jNode: " << connectedExternalNodes(1) << endln;
        s << "AXIAL  (ub0,purely VE): lambda_v=" << lambda_v << " Co_v=" << Co_v
            << " r_v=" << r_v << " q_v=" << q_v << endln;
        s << "SHEAR  (ub1,ub2,VE+VP): lambda_h=" << lambda_h << " Co_h=" << Co_h
            << " r_h=" << r_h << " q_h=" << q_h << endln;
        s << "VP:  K=" << K << " D1=" << D1 << " D2=" << D2 << " N=" << N
            << " lambdas_h=" << lambdas_h << endln;
        s << "mem=" << mem << "  Tol=" << Tol << "  N_iter=" << N_iter << "  dt=" << dt << endln;
        s << "Orient y: (" << y(0) << "," << y(1) << "," << y(2) << ")";
        if (x.Size() == 3) s << "  x: (" << x(0) << "," << x(1) << "," << x(2) << ")";
        s << endln;
        s << "BASIC FORCES: F_axial=" << qb(0)
            << " F_shY=" << qb(1) << " F_shZ=" << qb(2) << endln;
        s << "resisting force: " << this->getResistingForce() << endln;
        s << "************************************************************" << endln;
    }
    if (flag == OPS_PRINT_PRINTMODEL_JSON) {
        s << "\t\t\t{";
        s << "\"name\": " << this->getTag() << ", ";
        s << "\"type\": \"ViscoDamper\", ";
        s << "\"nodes\": [" << connectedExternalNodes(0) << ", "
            << connectedExternalNodes(1) << "], ";
        s << "\"lambda_h\": " << lambda_h << ", \"Co_h\": " << Co_h
            << ", \"r_h\": " << r_h << ", \"q_h\": " << q_h << ", ";
        s << "\"lambda_v\": " << lambda_v << ", \"Co_v\": " << Co_v
            << ", \"r_v\": " << r_v << ", \"q_v\": " << q_v << ", ";
        s << "\"K\": " << K << ", \"D1\": " << D1 << ", \"D2\": " << D2
            << ", \"N\": " << N << ", \"mem\": " << mem << "}";
    }
}

// -----------------------------------------------------------------------
// setResponse / getResponse
// -----------------------------------------------------------------------
Response* ViscoDamper::setResponse(const char** argv, int argc,
    OPS_Stream& output)
{
    Response* theResponse = 0;
    output.tag("ElementOutput");
    output.attr("eleType", "ViscoDamper");
    output.attr("eleTag", this->getTag());
    output.attr("node1", connectedExternalNodes[0]);
    output.attr("node2", connectedExternalNodes[1]);

    if (strcmp(argv[0], "force") == 0 || strcmp(argv[0], "forces") == 0 ||
        strcmp(argv[0], "globalForce") == 0 || strcmp(argv[0], "globalForces") == 0)
        theResponse = new ElementResponse(this, 1, theVector);
    else if (strcmp(argv[0], "localForce") == 0 || strcmp(argv[0], "localForces") == 0)
        theResponse = new ElementResponse(this, 2, theVector);
    else if (strcmp(argv[0], "basicForce") == 0 || strcmp(argv[0], "basicForces") == 0)
        theResponse = new ElementResponse(this, 3, Vector(6));
    else if (strcmp(argv[0], "localDisplacement") == 0 || strcmp(argv[0], "localDisplacements") == 0)
        theResponse = new ElementResponse(this, 4, theVector);
    else if (strcmp(argv[0], "deformation") == 0 || strcmp(argv[0], "deformations") == 0 ||
        strcmp(argv[0], "basicDeformation") == 0 || strcmp(argv[0], "basicDeformations") == 0)
        theResponse = new ElementResponse(this, 5, Vector(6));
    else if (strcmp(argv[0], "param") == 0 || strcmp(argv[0], "parameters") == 0)
        theResponse = new ElementResponse(this, 6, Vector(6));

    output.endTag();
    return theResponse;
}

int ViscoDamper::getResponse(int responseID, Information& eleInfo)
{
    switch (responseID) {
    case 1: return eleInfo.setVector(this->getResistingForce());
    case 2: {
        theVector.Zero();
        theVector.addMatrixTransposeVector(0.0, Tlb, qb, 1.0);
        return eleInfo.setVector(theVector);
    }
    case 3: return eleInfo.setVector(qb);
    case 4: return eleInfo.setVector(ul);
    case 5: {
        static Vector ub(6);
        ub.addMatrixVector(0.0, Tlb, ul, 1.0);
        return eleInfo.setVector(ub);
    }
    case 6: {
        Vector P(6);
        P(0) = qb(0); P(1) = qb(1); P(2) = qb(2);
        P(3) = dt;    P(4) = fy_1;  P(5) = fy_2;
        return eleInfo.setVector(P);
    }
    default: return -1;
    }
}

// -----------------------------------------------------------------------
// setUp
// -----------------------------------------------------------------------
void ViscoDamper::setUp()
{
    const Vector& end1Crd = theNodes[0]->getCrds();
    const Vector& end2Crd = theNodes[1]->getCrds();
    Vector xp = end2Crd - end1Crd;
    L = xp.Norm();

    // Step 1: use element axis if x not supplied
    if (L > DBL_EPSILON) {
        if (x.Size() == 0) {
            x.resize(3);
            x = xp;
        }
    }

    if (x.Size() != 3 || y.Size() != 3) {
        opserr << "ViscoDamper::setUp() - element: " << this->getTag()
            << " incorrect dimension of orientation vectors.\n";
        exit(-1);
    }

    // Step 2: auto-fix y if parallel to x
    {
        double xnorm = x.Norm();
        if (xnorm < DBL_EPSILON) {
            opserr << "ViscoDamper::setUp() - element: " << this->getTag()
                << " zero-length element.\n";
            exit(-1);
        }
        Vector ztry(3);
        ztry(0) = x(1) * y(2) - x(2) * y(1);
        ztry(1) = x(2) * y(0) - x(0) * y(2);
        ztry(2) = x(0) * y(1) - x(1) * y(0);

        if (ztry.Norm() < 1.0e-8) {
            double nx = x(0) / xnorm, ny = x(1) / xnorm, nz = x(2) / xnorm;
            if (fabs(ny) < 0.95) { y(0) = 0.0; y(1) = 1.0; y(2) = 0.0; }
            else if (fabs(nx) < 0.95) { y(0) = 1.0; y(1) = 0.0; y(2) = 0.0; }
            else { y(0) = 0.0; y(1) = 0.0; y(2) = 1.0; }
        }
    }

    // Step 3-4: build right-handed orthogonal triad
    Vector z(3);
    z(0) = x(1) * y(2) - x(2) * y(1);
    z(1) = x(2) * y(0) - x(0) * y(2);
    z(2) = x(0) * y(1) - x(1) * y(0);

    y(0) = z(1) * x(2) - z(2) * x(1);
    y(1) = z(2) * x(0) - z(0) * x(2);
    y(2) = z(0) * x(1) - z(1) * x(0);

    // Step 5: normalise and check
    double xn = x.Norm(), yn = y.Norm(), zn = z.Norm();
    if (xn == 0 || yn == 0 || zn == 0) {
        opserr << "ViscoDamper::setUp() - element: " << this->getTag()
            << " invalid orientation vectors (parallel or zero length).\n";
        exit(-1);
    }

    // Tgl — identical index pattern to ElastomericZ
    Tgl.Zero();
    Tgl(0, 0) = Tgl(3, 3) = Tgl(6, 6) = Tgl(9, 9) = x(0) / xn;
    Tgl(0, 1) = Tgl(3, 4) = Tgl(6, 7) = Tgl(9, 10) = x(1) / xn;
    Tgl(0, 2) = Tgl(3, 5) = Tgl(6, 8) = Tgl(9, 11) = x(2) / xn;
    Tgl(1, 0) = Tgl(4, 3) = Tgl(7, 6) = Tgl(10, 9) = y(0) / yn;
    Tgl(1, 1) = Tgl(4, 4) = Tgl(7, 7) = Tgl(10, 10) = y(1) / yn;
    Tgl(1, 2) = Tgl(4, 5) = Tgl(7, 8) = Tgl(10, 11) = y(2) / yn;
    Tgl(2, 0) = Tgl(5, 3) = Tgl(8, 6) = Tgl(11, 9) = z(0) / zn;
    Tgl(2, 1) = Tgl(5, 4) = Tgl(8, 7) = Tgl(11, 10) = z(1) / zn;
    Tgl(2, 2) = Tgl(5, 5) = Tgl(8, 8) = Tgl(11, 11) = z(2) / zn;

    // Tlb
    Tlb.Zero();
    for (int i = 0; i < 6; i++) {
        Tlb(i, i) = -1.0;
        Tlb(i, i + 6) = 1.0;
    }
}

double ViscoDamper::sgn(double x_)
{
    if (x_ > 0.0) return  1.0;
    if (x_ < 0.0) return -1.0;
    return 0.0;
}