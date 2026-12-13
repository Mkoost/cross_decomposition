#ifndef CROSS_DECOMPOSITION_H
#define CROSS_DECOMPOSITION_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

double cross_decomposition(const double *A, size_t n, size_t m,
    double **U, double **V, size_t *r,
    double epsilon, size_t rank_prediction, size_t max_rank,
    size_t (*malloc_strategy)(size_t), int search_depth, int search_tries);

double fcross_decomposition(double (*F)(size_t, size_t), size_t n, size_t m,
    double **U, double **V, size_t *r,
    double epsilon, size_t rank_prediction, size_t max_rank,
    size_t (*malloc_strategy)(size_t), int search_depth, int search_tries);

void cd_free(double *U, double *V);

#ifdef __cplusplus
}
#endif
#endif