#include <stdlib.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include "cross_decomposition.h"

typedef struct
{
    ptrdiff_t row;
    ptrdiff_t column;
    double value;
} matrix_element;

typedef struct
{
    const double *A;                   
    const double (*F)(size_t, size_t);
    double *U;
    double *V;
    size_t n;
    size_t m;
    size_t r;
    size_t r_max;
} cd_context;

static size_t rand_index(size_t n)
{
    if (n == 0)
        return 0;
    const size_t range = (size_t)RAND_MAX + 1;
    if (n > range)
        return (size_t)((double)rand() / (double)range * (double)n);
    const size_t limit = range - (range % n);
    size_t r;
    do
    {
        r = (size_t)rand();
    } while (r >= limit);
    return r % n;
}

static double calculate_element(cd_context *ctx, size_t i, size_t j)
{
    double sum = 0.0;
    for (size_t k = 0; k < ctx->r; k++)
        sum += ctx->U[i * ctx->r_max + k] * ctx->V[j * ctx->r_max + k];
    double a = ctx->A ? ctx->A[i * ctx->m + j] : ctx->F(i, j);
    return a - sum;
}

static ptrdiff_t max_in_column(cd_context *ctx, size_t column_index,
                               ptrdiff_t exclude_index)
{
    double max_val = -1.0;
    ptrdiff_t max_row = -1;
    for (size_t i = 0; i < ctx->n; i++)
    {
        if (exclude_index >= 0 && (size_t)exclude_index == i)
            continue;
        double val = fabs(calculate_element(ctx, i, column_index));
        if (val > max_val)
        {
            max_val = val;
            max_row = (ptrdiff_t)i;
        }
    }
    return max_row;
}

static ptrdiff_t max_in_row(cd_context *ctx, size_t row_index,
                            ptrdiff_t exclude_index)
{
    double max_val = -1.0;
    ptrdiff_t max_col = -1;
    for (size_t j = 0; j < ctx->m; j++)
    {
        if (exclude_index >= 0 && (size_t)exclude_index == j)
            continue;
        double val = fabs(calculate_element(ctx, row_index, j));
        if (val > max_val)
        {
            max_val = val;
            max_col = (ptrdiff_t)j;
        }
    }
    return max_col;
}

static matrix_element rooks_pivoting(cd_context *ctx, size_t start_row,
                                     size_t search_depth)
{
    matrix_element best = {-1, -1, -1.0};

    size_t current_row = start_row;
    ptrdiff_t current_col = max_in_row(ctx, current_row, -1);
    if (current_col < 0)
        return best;

    best.row = (ptrdiff_t)current_row;
    best.column = current_col;
    best.value = fabs(calculate_element(ctx, current_row, (size_t)current_col));

    size_t max_iters = (ctx->n + ctx->m) * 2;
    size_t depth = 0;

    while (search_depth == 0 || depth < search_depth)
    {
        if (depth >= max_iters)
            break;

        ptrdiff_t new_row = max_in_column(ctx, (size_t)current_col, -1);
        if (new_row < 0)
            break;
        if (new_row == (ptrdiff_t)current_row)
            break;

        current_row = (size_t)new_row;
        double new_val =
            fabs(calculate_element(ctx, current_row, (size_t)current_col));
        if (new_val <= best.value)
            break;
        best.row = (ptrdiff_t)current_row;
        best.column = current_col;
        best.value = new_val;

        ptrdiff_t new_col = max_in_row(ctx, current_row, -1);
        if (new_col < 0)
            break;
        if (new_col == current_col)
            break;

        current_col = new_col;
        new_val = fabs(calculate_element(ctx, current_row, (size_t)current_col));
        if (new_val <= best.value)
            break;
        best.row = (ptrdiff_t)current_row;
        best.column = current_col;
        best.value = new_val;

        depth++;
    }

    return best;
}

static size_t default_malloc_strategy(size_t old_rank) { return old_rank + 32; }

void cd_free(double *U, double *V)
{
    free(U);
    free(V);
}

static double cross_core(
    cd_context *ctx,
    double **U, double **V, size_t *r,
    double epsilon, size_t rank_prediction, size_t max_rank,
    size_t (*malloc_strategy)(size_t),
    int search_depth,
    int search_tries)
{
    if (malloc_strategy == NULL)
        malloc_strategy = default_malloc_strategy;
    if (search_tries < 1)
        search_tries = 1;
    size_t depth = (search_depth > 0) ? (size_t)search_depth : 0;

    const double eps = (epsilon > 0.0) ? epsilon : 0.0;

    size_t initial_cap = (rank_prediction == 0) ? malloc_strategy(0)
                                                : rank_prediction;
    if (initial_cap == 0)
        initial_cap = 10;
    if (max_rank > 0 && initial_cap > max_rank)
        initial_cap = max_rank;
    ctx->r_max = initial_cap;

    ctx->U = malloc(ctx->n * ctx->r_max * sizeof(double));
    ctx->V = malloc(ctx->m * ctx->r_max * sizeof(double));
    double *gu = malloc(ctx->r_max * sizeof(double)); 
    double *gv = malloc(ctx->r_max * sizeof(double));
    if (!ctx->U || !ctx->V || !gu || !gv)
    {
        cd_free(ctx->U, ctx->V);
        free(gu);
        free(gv);
        return -1.;
    }

    double uv_fro_sq = 0.0; 
    double pogreshnost = 0.0;

    while (1)
    {
        if (max_rank > 0 && ctx->r >= max_rank)
            break;
        if (ctx->r >= ctx->n || ctx->r >= ctx->m)
            break; /* крест ранга min(n,m) точен */

        matrix_element best = {-1, -1, -1.0};
        for (int attempt = 0; attempt < search_tries; ++attempt)
        {
            size_t rand_row = rand_index(ctx->n);
            matrix_element p = rooks_pivoting(ctx, rand_row, depth);
            if (p.value > best.value)
                best = p;
        }

        if (best.value <= 0.0 || best.row < 0 || best.column < 0)
            break;

        size_t i = (size_t)best.row;
        size_t j = (size_t)best.column;
        double pivot = calculate_element(ctx, i, j);

        if (!isfinite(pivot) || pivot == 0.0)
            break;

        double area = (double)(ctx->n - ctx->r) * (double)(ctx->m - ctx->r);
        if (best.value * sqrt(area) < eps * sqrt(uv_fro_sq)){
            pogreshnost = best.value * sqrt(area) / sqrt(uv_fro_sq);
            break;
        }

        double sqrt_abs_pivot = sqrt(fabs(pivot));
        double coef_u = 1.0 / sqrt_abs_pivot;
        double coef_v = sqrt_abs_pivot / pivot;

        if (ctx->r >= ctx->r_max)
        {
            size_t new_cap = malloc_strategy(ctx->r_max);
            if (new_cap <= ctx->r_max)
                new_cap = ctx->r_max + 1;
            if (max_rank > 0 && new_cap > max_rank)
                new_cap = max_rank;
            if (new_cap <= ctx->r_max)
                break;

            double *new_U = malloc(new_cap * ctx->n * sizeof(double));
            double *new_V = malloc(new_cap * ctx->m * sizeof(double));
            double *new_gu = malloc(new_cap * sizeof(double));
            double *new_gv = malloc(new_cap * sizeof(double));
            if (!new_U || !new_V || !new_gu || !new_gv)
            {
                free(new_U);
                free(new_V);
                free(new_gu);
                free(new_gv);
                break;
            }

            for (size_t ii = 0; ii < ctx->n; ii++)
                memcpy(&new_U[ii * new_cap], &ctx->U[ii * ctx->r_max],
                       ctx->r * sizeof(double));
            for (size_t jj = 0; jj < ctx->m; jj++)
                memcpy(&new_V[jj * new_cap], &ctx->V[jj * ctx->r_max],
                       ctx->r * sizeof(double));

            free(ctx->U);
            free(ctx->V);
            free(gu);
            free(gv);
            ctx->U = new_U;
            ctx->V = new_V;
            gu = new_gu;
            gv = new_gv;
            ctx->r_max = new_cap;
        }

        memset(gu, 0, ctx->r * sizeof(double));
        memset(gv, 0, ctx->r * sizeof(double));

        double u_norm_sq = 0.0;
        for (size_t ii = 0; ii < ctx->n; ii++)
        {
            double val = calculate_element(ctx, ii, j) * coef_u;
            ctx->U[ii * ctx->r_max + ctx->r] = val;
            u_norm_sq += val * val;
            const double *row = &ctx->U[ii * ctx->r_max];
            for (size_t k = 0; k < ctx->r; k++)
                gu[k] += row[k] * val;
        }

        double v_norm_sq = 0.0;
        for (size_t jj = 0; jj < ctx->m; jj++)
        {
            double val = calculate_element(ctx, i, jj) * coef_v;
            ctx->V[jj * ctx->r_max + ctx->r] = val;
            v_norm_sq += val * val;
            const double *row = &ctx->V[jj * ctx->r_max];
            for (size_t k = 0; k < ctx->r; k++)
                gv[k] += row[k] * val;
        }

        
        double cross = 0.0;
        for (size_t k = 0; k < ctx->r; k++)
            cross += gu[k] * gv[k];
        uv_fro_sq += 2.0 * cross + u_norm_sq * v_norm_sq;
        if (uv_fro_sq < 0.0) 
            uv_fro_sq = 0.0;

        ctx->r++;
    }

    free(gu);
    free(gv);

    if (ctx->r == 0)
    {
        cd_free(ctx->U, ctx->V);
        return -1.;
    }

    if (ctx->r < ctx->r_max)
    {
        for (size_t ii = 0; ii < ctx->n; ii++)
            memmove(&ctx->U[ii * ctx->r], &ctx->U[ii * ctx->r_max],
                    ctx->r * sizeof(double));
        for (size_t jj = 0; jj < ctx->m; jj++)
            memmove(&ctx->V[jj * ctx->r], &ctx->V[jj * ctx->r_max],
                    ctx->r * sizeof(double));
        ctx->r_max = ctx->r;
    }

    if (U)
        *U = ctx->U;
    if (V)
        *V = ctx->V;
    if (r)
        *r = ctx->r;

    return pogreshnost;
}

double cross_decomposition(const double *A, size_t n, size_t m,
    double **U, double **V, size_t *r,
    double epsilon, size_t rank_prediction, size_t max_rank,
    size_t (*malloc_strategy)(size_t), int search_depth, int search_tries)
{
    if (U) *U = NULL;
    if (V) *V = NULL;
    if (r) *r = 0;
    if (!A || n == 0 || m == 0)
        return -1.0;
    cd_context ctx = {0};
    ctx.A = A; ctx.n = n; ctx.m = m;
    return cross_core(&ctx, U, V, r, epsilon, rank_prediction, max_rank,
                      malloc_strategy, search_depth, search_tries);
}

double fcross_decomposition(double (*F)(size_t, size_t), size_t n, size_t m,
    double **U, double **V, size_t *r,
    double epsilon, size_t rank_prediction, size_t max_rank,
    size_t (*malloc_strategy)(size_t), int search_depth, int search_tries)
{
    if (U) *U = NULL;
    if (V) *V = NULL;
    if (r) *r = 0;
    if (!F || n == 0 || m == 0)
        return -1.0;
    cd_context ctx = {0};
    ctx.F = F; ctx.n = n; ctx.m = m;
    return cross_core(&ctx, U, V, r, epsilon, rank_prediction, max_rank,
                      malloc_strategy, search_depth, search_tries);
}