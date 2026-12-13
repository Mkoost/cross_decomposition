#include <iostream>
#include <iomanip>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <mkl.h>
#include "cross_decomposition.h"

static double f1(size_t i, size_t j) { return 1.0 / double(i + j + 1); }
static double f2(size_t i, size_t j) { return 1.0 / double(i + 1) + 1.0 / double(j + 1); }

static inline double dot(const double *a, const double *b, size_t r) {
    double s = 0; for (size_t k = 0; k < r; ++k) s += a[k] * b[k]; return s;
}

static void fro_norms(double (*F)(size_t, size_t), const double *U, const double *V,
                      size_t n, size_t m, size_t r, size_t block,
                      double *err_norm, double *a_norm) {
    double ne = 0, na = 0;
    std::vector<double> Ab(block * m);
    for (size_t s = 0; s < n; s += block) {
        size_t b = std::min(block, n - s);
        for (size_t i = 0; i < b; ++i)
            for (size_t j = 0; j < m; ++j)
                Ab[i * m + j] = F(s + i, j);
        for (size_t i = 0; i < b; ++i) {
            const double *ui = U + (s + i) * r;
            for (size_t j = 0; j < m; ++j) {
                double a = Ab[i * m + j];
                double d = a - dot(ui, V + j * r, r);
                ne += d * d; na += a * a;
            }
        }
    }
    *err_norm = std::sqrt(ne);
    *a_norm = std::sqrt(na);
}

static bool svd_rank_error(double *A, size_t n, size_t m, size_t rank,
                           double *err_norm, double *a_norm) {
    size_t k = std::min(n, m);
    std::vector<double> s(k), superb(k - 1);
    lapack_int info = LAPACKE_dgesvd(LAPACK_ROW_MAJOR, 'N', 'N',
                                     (lapack_int)n, (lapack_int)m, A, (lapack_int)m,
                                     s.data(), nullptr, 1, nullptr, 1, superb.data());
    if (info != 0) { std::cout << "dgesvd info=" << info << "\n"; return false; }
    double total = 0, tail = 0;
    for (size_t i = 0; i < k; ++i) {
        double v = s[i] * s[i];
        total += v;
        if (i >= rank) tail += v;
    }
    *err_norm = std::sqrt(tail);
    *a_norm = std::sqrt(total);

    std::cout << "      [svd] tail = " << std::scientific << std::setprecision(6) << tail << "\n";
    return true;
}
static void print_res(const char *tag, size_t r, double err, double t) {
    std::cout << tag << ": r=" << r
              << ", time=" << std::fixed << std::setprecision(2) << t << "s, est=";
    if (err < 0) std::cout << "n/a";
    else         std::cout << std::scientific << std::setprecision(2) << err;
    std::cout << "\n";
}

static void print_norms(const char *tag, double ne, double na) {
    std::cout << tag << " ||A-UV||_F=" << std::scientific << std::setprecision(2) << ne
              << ", rel=" << ne / na << "\n";
}

int main() {
    const size_t max_rank = 120;
    const int tries = 2;
    double *U, *V; size_t r;

    const size_t N = 1000000;
    const double eps_list[] = {1e-3, 1e-4, 1e-5, 1e-6, 1e-9, 1e-12};
    const char *labels[]   = {"1e-3", "1e-4", "1e-5", "1e-6", "1e-9", "1e-12"};
    double (*fs[2])(size_t, size_t) = {f1, f2};
    const char *ns[2] = {"    1/(i+j+1)       ", "    1/(i+1)+1/(j+1) "};
    for (int k = 0; k < 6; ++k) {
        std::cout << "===== EPS: " << labels[k] << " =====\n";
        double eps = eps_list[k];
        for (int c = 0; c < 2; ++c) {
            std::srand(0);
            auto t0 = std::chrono::steady_clock::now();
            double e = fcross_decomposition(fs[c], N, N, &U, &V, &r, eps, 0, max_rank, nullptr, 0, tries);
            double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            print_res(ns[c], r, e, t);
            cd_free(U, V);
        }
    }

    const size_t M = 5000;
    const double eps = 1e-6;
    double *A = new double[M * M];
    const char *names[2] = {"1/(i+j+1)", "1/(i+1)+1/(j+1)"};
    for (int c = 0; c < 2; ++c) {
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < M; ++j)
                A[i * M + j] = fs[c](i, j);
        std::cout << "===== 5000x5000 " << names[c] << ", eps="
                  << std::scientific << std::setprecision(0) << eps << " =====\n";

        std::srand(0);
        auto t0 = std::chrono::steady_clock::now();
        double ea = cross_decomposition(A, M, M, &U, &V, &r, eps, 0, max_rank, nullptr, 0, tries);
        print_res("    cross matrix", r, ea,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        size_t r_c = r;
        double ne_c = 0, na_c = 1;
        if (r > 0) { fro_norms(fs[c], U, V, M, M, r, 256, &ne_c, &na_c); print_norms("      ", ne_c, na_c); }
        cd_free(U, V);

        std::srand(0);
        t0 = std::chrono::steady_clock::now();
        double ef = fcross_decomposition(fs[c], M, M, &U, &V, &r, eps, 0, max_rank, nullptr, 0, tries);
        print_res("    cross func  ", r, ef,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (r > 0) { double ne, na; fro_norms(fs[c], U, V, M, M, r, 256, &ne, &na); print_norms("      ", ne, na); }
        cd_free(U, V);

        double ns = 0, nas = 1;
        t0 = std::chrono::steady_clock::now();
        if (r_c > 0 && svd_rank_error(A, M, M, r_c, &ns, &nas)) {
            std::cout << "    svd r=" << r_c << " (ранг от cross): time="
                      << std::fixed << std::setprecision(2)
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";
            print_norms("      ", ns, nas);
            double rel_c = ne_c / na_c, rel_s = ns / nas;
            if (rel_s > 0)
                std::cout << "      cross/svd rel ratio = " << std::fixed << std::setprecision(2)
                          << rel_c / rel_s << "\n";
            else
                std::cout << "      svd rel ~ 0 (точный ранг <= r)\n";
        }
    }
    delete[] A;
    return 0;
}