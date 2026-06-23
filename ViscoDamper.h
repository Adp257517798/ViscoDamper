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
// Updated: March 23, 2026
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
// $mem          : Memory size for the fractional derivative (default = 1000)
// <$x1 $x2 $x3> : Vector components in the local x-direction
// <$y1 $y2 $y3> : Vector components in the local y-direction (default = -1 0 0)
// $Tol          : Tolerance for solving the nonlinear equation for viscoplastic behavior (default = 1e-8)
// $N_iter       : Maximum number of iterations for solving the nonlinear equation (default = 200)

#ifndef ViscoDamper_h
#define ViscoDamper_h

#include <Element.h>
#include <Node.h>
#include <Matrix.h>
#include <Vector.h>
#include <ID.h>
#include <Domain.h>
#include <vector>

class Channel;
class FEM_ObjectBroker;
class Renderer;
class Information;
class Response;

class ViscoDamper : public Element
{
public:
    // full constructor
    ViscoDamper(int eleTag, int Nd1, int Nd2,
        double lambda_h, double Co_h, double r_h, double q_h,
        double lambda_v, double Co_v, double r_v, double q_v,
        double K, double D1, double D2, double N, int mem,
        double Tol, int N_iter,
        const Vector& y, const Vector& x);

    ViscoDamper();   // default (parallel processing)
    ~ViscoDamper();

    // --- node / DOF ---
    int getNumExternalNodes() const;
    const ID& getExternalNodes();
    Node** getNodePtrs();
    int getNumDOF();
    void setDomain(Domain* theDomain);

    // --- state ---
    int commitState();
    int revertToLastCommit();
    int revertToStart();
    int update();

    // --- matrices ---
    const Matrix& getTangentStiff();
    const Matrix& getInitialStiff();
    const Matrix& getDamp();
    const Matrix& getMass();

    void zeroLoad();
    int addLoad(ElementalLoad* theLoad, double loadFactor);
    int addInertiaLoadToUnbalance(const Vector& accel);

    const Vector& getResistingForce();
    const Vector& getResistingForceIncInertia();

    // --- output ---
    int sendSelf(int commitTag, Channel& sChannel);
    int recvSelf(int commitTag, Channel& rChannel, FEM_ObjectBroker& theBroker);
    int displaySelf(Renderer& theViewer, int displayMode,
        float fact, const char** modes, int numMode);
    void Print(OPS_Stream& s, int flag = 0);
    Response* setResponse(const char** argv, int argc, OPS_Stream& output);
    int getResponse(int responseID, Information& eleInfo);

private:
    void   setUp();
    void   computeWeights();
    void   buildKbInit();

    double computeForce_VE(double u,
        const std::vector<double>& u_hist,
        const std::vector<double>& F_hist,
        const std::vector<double>& fact_r,
        const std::vector<double>& fact_q,
        double lambda, double Co, double r, double q);

    // Tol and N_iter are member variables — no need to pass as params
    double computeForce_VP(double u,
        const std::vector<double>& u_hist,
        const std::vector<double>& F_hist,
        const std::vector<double>& fact_r,
        const std::vector<double>& fact_q,
        double lambda, double Co, double r, double q,
        double lambdas, double& fy);

    double sgn(double x);

    // --- connectivity ---
    ID    connectedExternalNodes;
    Node* theNodes[2];
    double L;

    // --- orientation vectors (ElastomericZ convention) ---
    Vector x;   // local x-axis (size 0 = use element axis)
    Vector y;   // vector in local x-y plane; default (-1,0,0)

    // --- NR solver settings ---
    double Tol;
    int    N_iter;

    // --- horizontal parameters ---
    double lambda_h, Co_h, r_h, q_h;
    double lambdas_h;   // = Co_h / K

    // --- vertical / axial parameters ---
    double lambda_v, Co_v, r_v, q_v;

    // --- VP parameters ---
    double K, D1, D2, N;

    // --- memory ---
    int mem;

    // --- time ---
    double dt, tCurrent, tCommit;

    // --- GL weight arrays ---
    std::vector<double> fact_r_h, fact_q_h;
    std::vector<double> fact_r_v, fact_q_v;

    // --- displacement histories ---
    std::vector<double> u0_hist, u1_hist, u2_hist;
    std::vector<double> u0_histC, u1_histC, u2_histC;

    // --- force histories (past committed only) ---
    std::vector<double> F0_hist, F1_hist, F2_hist;
    std::vector<double> F0_histC, F1_histC, F2_histC;

    // --- persistent fy for shear DOFs ---
    double fy_1, fy_2;
    double fy_1C, fy_2C;

    // --- basic-system quantities ---
    Vector qb, qbC;
    Matrix kb, kbInit;

    // --- transformation matrices ---
    Matrix Tgl;    // 12x12
    Matrix Tlb;    // 6x12
    Vector ul;     // 12
    Vector theLoad;

    static Matrix theMatrix;
    static Vector theVector;
};

#endif