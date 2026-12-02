// Diffusion in a tube (r, z) with finite volumes on square cells, and the solvers used by sweep.cpp.
#pragma once

#include <Eigen/IterativeLinearSolvers>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#define AMGCL_NO_BOOST
#include <amgcl/adapter/eigen.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/ruge_stuben.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/relaxation/gauss_seidel.hpp>
#include <amgcl/solver/richardson.hpp>
AMGCL_USE_EIGEN_VECTORS_WITH_BUILTIN_BACKEND()

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace std;
using SpMat = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using Vec = Eigen::VectorXd;

const double R = 0.0475;         // tube radius [m]; the length is 4.25 R, so use NZ = 4.25 NR
const double D = 3.561;          // diffusion coefficient [m^2/s]
const double S = 6.0e21;         // source [m^-3 s^-1]
const double N_START = 1.0e15;   // starting density [m^-3]
const double PI = 3.14159265358979323846;

// K = the diffusion matrix, V = the cell volumes. Cell (i, k) is unknown p = k * NR + i.
// Each cell is an annulus from r_in = i h to r_out = (i + 1) h, of height h.
// The flux through a face is D * area * (difference in n) / distance.
// n = 0 on the walls (r = R and both ends, half a cell away), no flux through the axis.
void build(int NR, int NZ, SpMat& K, Vec& V) {
    int N = NR * NZ;
    double h = R / NR;
    vector<Eigen::Triplet<double>> entries;
    V.resize(N);

    for (int k = 0; k < NZ; k++) {
        for (int i = 0; i < NR; i++) {
            int p = k * NR + i;
            double r_in = i * h, r_out = (i + 1) * h;
            double inner = 2 * PI * r_in * h;                  // area of the inner cylinder face
            double outer = 2 * PI * r_out * h;                 // area of the outer cylinder face
            double end = PI * (r_out * r_out - r_in * r_in);   // area of the top and bottom annulus faces
            V[p] = end * h;
            double diag = 0;

            if (i > 0) { entries.push_back({p, p - 1, -D * inner / h}); diag += D * inner / h; }
            if (i < NR - 1) { entries.push_back({p, p + 1, -D * outer / h}); diag += D * outer / h; }
            else diag += D * outer / (h / 2);
            if (k > 0) { entries.push_back({p, p - NR, -D * end / h}); diag += D * end / h; }
            else diag += D * end / (h / 2);
            if (k < NZ - 1) { entries.push_back({p, p + NR, -D * end / h}); diag += D * end / h; }
            else diag += D * end / (h / 2);

            entries.push_back({p, p, diag});
        }
    }
    K.resize(N, N);
    K.setFromTriplets(entries.begin(), entries.end());
}

// Gauss-Seidel sweeps until ||b - A x|| / ||b|| < tol. Returns the number of sweeps.
long gauss_seidel(const SpMat& A, const Vec& b, Vec& x, double tol) {
    long sweeps = 0;
    while ((b - A * x).norm() > tol * b.norm()) {
        for (int p = 0; p < A.rows(); p++) {
            double sum = b[p], diag = 0;
            for (SpMat::InnerIterator a(A, p); a; ++a) {
                if (a.col() == p) diag = a.value();
                else sum -= a.value() * x[a.col()];
            }
            x[p] = sum / diag;
        }
        sweeps++;
    }
    return sweeps;
}

// Conjugate gradient from Eigen, with preconditioner P. Returns the number of iterations.
template <class P>
long conjugate_gradient(const SpMat& A, const Vec& b, Vec& x, double tol) {
    Eigen::ConjugateGradient<SpMat, Eigen::Lower | Eigen::Upper, P> cg(A);
    cg.setTolerance(tol);
    cg.setMaxIterations(1000000);
    x = cg.solveWithGuess(b, x);
    return cg.iterations();
}

// Algebraic multigrid from AMGCL: Ruge-Stuben coarsening, Gauss-Seidel smoothing, V-cycles until
// ||b - A x|| / ||b|| < tol.
using Backend = amgcl::backend::builtin<double>;
using AMG = amgcl::make_solver<
    amgcl::amg<Backend, amgcl::coarsening::ruge_stuben, amgcl::relaxation::gauss_seidel>,
    amgcl::solver::richardson<Backend>>;

AMG::params amg_settings(double tol) {
    AMG::params prm;
    prm.solver.tol = tol;
    prm.solver.maxiter = 1000;
    prm.precond.relax.serial = true;
    return prm;
}

long amg_solve(const AMG& amg, const Vec& b, Vec& x) {
    auto [cycles, error] = amg(b, x);
    return cycles;
}

double seconds_since(chrono::steady_clock::time_point start) {
    return chrono::duration<double>(chrono::steady_clock::now() - start).count();
}
