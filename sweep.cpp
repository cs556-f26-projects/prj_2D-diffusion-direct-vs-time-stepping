// Backward Euler from n = 1e15 to steady state, for diffusion numbers d = D dt / h^2 from 1e17 down to 0.1.
// Each time step tau solves (K + V/dt) n^(tau+1) = V/dt n^tau + S V with one method.
// d = inf is the steady problem K n = S V, solved directly in one step.
//     ./sweep METHOD NR NZ       METHOD: gs cg amg cholesky
// Writes results/sweep_<METHOD>_<NR>x<NZ>.csv

#include "problem.h"

const double TOL = 1e-11;        // each solve: ||b - A n|| / ||b|| < TOL
const double RATE_TOL = 0.1;     // steady state: ||n^(tau+1) - n^tau|| / (dt ||n^(tau+1)||) < RATE_TOL [1/s]

int main(int argc, char* argv[]) {
    string method = argv[1];
    int NR = atoi(argv[2]), NZ = atoi(argv[3]);

    SpMat K;
    Vec V;
    build(NR, NZ, K, V);
    int N = K.rows();
    double h = R / NR;

    filesystem::create_directories("results");
    string name = "results/sweep_" + method + "_" + to_string(NR) + "x" + to_string(NZ) + ".csv";
    FILE* csv = fopen(name.c_str(), "w");
    fprintf(csv, "d,steps,iterations,seconds\n");
    printf("%s on %d x %d\n%10s %10s %12s %10s\n", method.c_str(), NR, NZ, "d", "steps", "iterations", "seconds");

    for (double d : {HUGE_VAL, 1e17, 1e13, 1e9, 1e5, 1e4, 1e3, 1e2, 1e1, 1.0, 0.1}) {
        double dt = d * h * h / D;
        SpMat A = K;
        for (int p = 0; p < N; p++) A.coeffRef(p, p) += V[p] / dt;

        auto start = chrono::steady_clock::now();
        Eigen::SimplicialLLT<SpMat> cholesky;
        unique_ptr<AMG> amg;
        if (method == "cholesky") cholesky.compute(A);
        if (method == "amg") amg = make_unique<AMG>(A, amg_settings(TOL));

        Vec n = Vec::Constant(N, N_START);
        long steps = 0, iterations = 0;
        double rate = 1e300;
        while (rate > RATE_TOL) {
            Vec old = n;
            Vec b = (V / dt).cwiseProduct(n) + S * V;

            if (method == "gs") iterations += gauss_seidel(A, b, n, TOL);
            if (method == "cg") iterations += conjugate_gradient<Eigen::IdentityPreconditioner>(A, b, n, TOL);
            if (method == "amg") iterations += amg_solve(*amg, b, n);
            if (method == "cholesky") n = cholesky.solve(b);

            steps++;
            rate = (n - old).norm() / (dt * n.norm());
        }

        double seconds = seconds_since(start);
        printf("%10g %10ld %12ld %10.3f\n", d, steps, iterations, seconds);
        fprintf(csv, "%g,%ld,%ld,%g\n", d, steps, iterations, seconds);
        fflush(csv);
    }
    fclose(csv);
    return 0;
}
