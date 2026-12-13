// BAANDI P1 FP64 CUDA kernels (independently written, GPL-3.0-or-later).
// Strictly binary64 (`double` / interleaved `double2`, 16 bytes, 8-byte aligned).
// Compiled ahead-of-time with `-cubin -arch=sm_90 -O2 --fmad=true` (NO fast-math,
// NO relaxed precision, NO FTZ, NO uncontrolled floating-point atomics).

#include <math.h>
#include <stdint.h>

static constexpr unsigned int REDUCE_BLOCK = 256u;

// ---------------------------------------------------------------------------
// 1. Layout permutation (plane_offsets bijection for first_axis = 0 or 1)
// ---------------------------------------------------------------------------

extern "C" __global__ void k_permute_f64_scatter(
    const double* __restrict__ src_plane,
    double* __restrict__ dst_dense,
    const unsigned int* __restrict__ plane_offsets,
    unsigned long long n)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst_dense[plane_offsets[i]] = src_plane[i];
    }
}

extern "C" __global__ void k_permute_f64_gather(
    const double* __restrict__ src_dense,
    double* __restrict__ dst_plane,
    const unsigned int* __restrict__ plane_offsets,
    unsigned long long n)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst_plane[i] = src_dense[plane_offsets[i]];
    }
}

// ---------------------------------------------------------------------------
// 2. PW Hamiltonian apply (scatter, V_eff multiply, gather+kinetic/axpy, D)
// ---------------------------------------------------------------------------

// Caller zeros the full `n_grid * cols` box via cuMemsetD8Async before launch.
extern "C" __global__ void k_scatter_pw_to_fft_batch(
    const double2* __restrict__ x,
    unsigned long long x_ld,
    unsigned long long g_rows,
    unsigned long long cols,
    const unsigned int* __restrict__ g_to_fft_linear,
    double2* __restrict__ fft_box,
    unsigned long long n_grid)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = g_rows * cols;
    if (idx < total) {
        unsigned long long col = idx / g_rows;
        unsigned long long row = idx - col * g_rows;
        unsigned int fft_idx = g_to_fft_linear[row];
        fft_box[col * n_grid + (unsigned long long)fft_idx] = x[col * x_ld + row];
    }
}

extern "C" __global__ void k_mul_real_potential_batch(
    double2* __restrict__ fft_box,
    unsigned long long n_grid,
    unsigned long long cols,
    const double* __restrict__ v_eff_dense)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n_grid * cols;
    if (idx < total) {
        unsigned long long r = idx % n_grid;
        double v = v_eff_dense[r];
        double2 u = fft_box[idx];
        fft_box[idx] = make_double2(u.x * v, u.y * v);
    }
}

// Complete overwrite: out[row, col] = inv_n * fft_box[g_to_fft[row], col] + kinetic[row] * x[row, col]
extern "C" __global__ void k_gather_fft_scale_add_kinetic_batch(
    const double2* __restrict__ fft_box,
    unsigned long long n_grid,
    const unsigned int* __restrict__ g_to_fft_linear,
    double inv_n,
    const double* __restrict__ kinetic,
    const double2* __restrict__ x,
    unsigned long long x_ld,
    double2* __restrict__ out,
    unsigned long long out_ld,
    unsigned long long g_rows,
    unsigned long long cols)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = g_rows * cols;
    if (idx < total) {
        unsigned long long col = idx / g_rows;
        unsigned long long row = idx - col * g_rows;
        unsigned int fft_idx = g_to_fft_linear[row];
        double2 f = fft_box[col * n_grid + (unsigned long long)fft_idx];
        double t = kinetic[row];
        double2 xv = x[col * x_ld + row];
        out[col * out_ld + row] = make_double2(
            inv_n * f.x + t * xv.x,
            inv_n * f.y + t * xv.y);
    }
}

// In-place update for k_kept delta-V: hx[row, col] += inv_n * fft_box[g_to_fft[row], col]
extern "C" __global__ void k_gather_fft_scale_axpy_batch(
    const double2* __restrict__ fft_box,
    unsigned long long n_grid,
    const unsigned int* __restrict__ g_to_fft_linear,
    double inv_n,
    double2* __restrict__ hx,
    unsigned long long hx_ld,
    unsigned long long g_rows,
    unsigned long long cols)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = g_rows * cols;
    if (idx < total) {
        unsigned long long col = idx / g_rows;
        unsigned long long row = idx - col * g_rows;
        unsigned int fft_idx = g_to_fft_linear[row];
        double2 f = fft_box[col * n_grid + (unsigned long long)fft_idx];
        double2 h = hx[col * hx_ld + row];
        hx[col * hx_ld + row] = make_double2(h.x + inv_n * f.x, h.y + inv_n * f.y);
    }
}

// Block-diagonal NC coupling per atom:
// W[atom_off + i, col] = sum_{j=0..count} d_values[d_off + i*count + j] * U[atom_off + j, col]
// Launched with grid = (num_atoms, cols), block = (64, 1).
extern "C" __global__ void k_apply_block_diagonal_coupling(
    const double2* __restrict__ u,
    unsigned long long u_ld,
    double2* __restrict__ w,
    unsigned long long w_ld,
    unsigned long long cols,
    const unsigned int* __restrict__ atom_offsets,
    const unsigned int* __restrict__ atom_counts,
    const unsigned int* __restrict__ d_offsets,
    const double* __restrict__ d_values,
    unsigned long long num_atoms)
{
    unsigned long long atom = (unsigned long long)blockIdx.x;
    unsigned long long col = (unsigned long long)blockIdx.y;
    if (atom >= num_atoms || col >= cols) {
        return;
    }
    unsigned int off = atom_offsets[atom];
    unsigned int count = atom_counts[atom];
    unsigned int d_off = d_offsets[atom];
    const double2* u_col = u + col * u_ld + off;
    double2* w_col = w + col * w_ld + off;

    for (unsigned int i = threadIdx.x; i < count; i += blockDim.x) {
        double sum_re = 0.0;
        double sum_im = 0.0;
        const double* d_row = d_values + d_off + (unsigned long long)i * count;
        for (unsigned int j = 0; j < count; ++j) {
            double dij = d_row[j];
            double2 uj = u_col[j];
            sum_re += dij * uj.x;
            sum_im += dij * uj.y;
        }
        w_col[i] = make_double2(sum_re, sum_im);
    }
}

// ---------------------------------------------------------------------------
// 3. Band density accumulation (zero atomics, fixed ascending column order)
// ---------------------------------------------------------------------------

extern "C" __global__ void k_accumulate_density_tile(
    const double2* __restrict__ fft_box,
    unsigned long long n_grid,
    const double* __restrict__ weights,
    unsigned long long tile_cols,
    double volume,
    double* __restrict__ rho_dense)
{
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n_grid) {
        double acc = rho_dense[r];
        for (unsigned long long c = 0; c < tile_cols; ++c) {
            double2 u = fft_box[c * n_grid + r];
            double sq = u.x * u.x + u.y * u.y;
            acc += (weights[c] * sq) / volume;
        }
        rho_dense[r] = acc;
    }
}

// ---------------------------------------------------------------------------
// 4. Column copies, gathers, scaling, and Davidson preconditioning
// ---------------------------------------------------------------------------

extern "C" __global__ void k_copy_columns_c64(
    const double2* __restrict__ src,
    unsigned long long src_ld,
    double2* __restrict__ dst,
    unsigned long long dst_ld,
    unsigned long long rows,
    unsigned long long cols)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = rows * cols;
    if (idx < total) {
        unsigned long long col = idx / rows;
        unsigned long long row = idx - col * rows;
        dst[col * dst_ld + row] = src[col * src_ld + row];
    }
}

extern "C" __global__ void k_gather_columns_c64(
    const double2* __restrict__ src,
    unsigned long long src_ld,
    const unsigned int* __restrict__ indices,
    double2* __restrict__ dst,
    unsigned long long dst_ld,
    unsigned long long rows,
    unsigned long long cols)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = rows * cols;
    if (idx < total) {
        unsigned long long col = idx / rows;
        unsigned long long row = idx - col * rows;
        unsigned int src_col = indices[col];
        dst[col * dst_ld + row] = src[(unsigned long long)src_col * src_ld + row];
    }
}

extern "C" __global__ void k_compact_scale_columns_c64(
    const double2* __restrict__ src,
    unsigned long long src_ld,
    double2* __restrict__ dst,
    unsigned long long dst_ld,
    const unsigned int* __restrict__ src_cols,
    const double* __restrict__ norms,
    unsigned long long rows,
    unsigned long long kept_cols)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = rows * kept_cols;
    if (idx < total) {
        unsigned long long col = idx / rows;
        unsigned long long row = idx - col * rows;
        unsigned int sc = src_cols[col];
        double nrm = norms[col];
        double2 v = src[(unsigned long long)sc * src_ld + row];
        dst[col * dst_ld + row] = make_double2(v.x / nrm, v.y / nrm);
    }
}

// Exact match to CPU ref_davidson::preconditioner_denominator & stream::sqrt_denominator.
extern "C" __global__ void k_davidson_precondition(
    const double2* __restrict__ x,
    unsigned long long x_ld,
    const double2* __restrict__ hx,
    unsigned long long hx_ld,
    const double* __restrict__ diag,
    const double* __restrict__ eigenvalues,
    const unsigned int* __restrict__ safe_flags,
    double2* __restrict__ e_out,
    unsigned long long e_ld,
    unsigned long long rows,
    unsigned long long cols)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = rows * cols;
    if (idx < total) {
        unsigned long long col = idx / rows;
        unsigned long long row = idx - col * rows;
        double ev = eigenvalues[col];
        double h = diag[row];
        double xv = 2.0 * (h - ev);
        double z = fabs(xv - 1.0);
        double denom;
        if (safe_flags[col] != 0u) {
            denom = 0.25 * (2.0 * fmax(xv, 1.0) + 1.0 / (sqrt(1.0 + z * z) + z));
        } else {
            double lead = (xv >= 1.0) ? (2.0 * xv) : 2.0;
            denom = 0.25 * (lead + 1.0 / (hypot(z, 1.0) + z));
        }
        double2 xc = x[col * x_ld + row];
        double2 hxc = hx[col * hx_ld + row];
        e_out[col * e_ld + row] = make_double2(
            (hxc.x - ev * xc.x) / denom,
            (hxc.y - ev * xc.y) / denom);
    }
}

extern "C" __global__ void k_col_axpy_c64(
    double2* __restrict__ y,
    const double2* __restrict__ x,
    double alpha_re,
    double alpha_im,
    unsigned long long rows)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        double2 xi = x[i];
        double2 yi = y[i];
        double ar = alpha_re * xi.x - alpha_im * xi.y;
        double ai = alpha_re * xi.y + alpha_im * xi.x;
        y[i] = make_double2(yi.x + ar, yi.y + ai);
    }
}

// ---------------------------------------------------------------------------
// 5. Deterministic fixed-tree two-stage reductions (BLOCK_SIZE = 256)
// ---------------------------------------------------------------------------

__device__ __forceinline__ double block_reduce_sum_f64(double val, double* smem)
{
    unsigned int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (unsigned int s = REDUCE_BLOCK >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    return smem[0];
}

__device__ __forceinline__ double2 block_reduce_sum_c64(double2 val, double2* smem)
{
    unsigned int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (unsigned int s = REDUCE_BLOCK >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            smem[tid].x += smem[tid + s].x;
            smem[tid].y += smem[tid + s].y;
        }
        __syncthreads();
    }
    return smem[0];
}

// Stage 1: grid = (blocks_per_col, cols), block = (256, 1)
extern "C" __global__ void k_col_norm_sqr_stage1(
    const double2* __restrict__ mat,
    unsigned long long ld,
    unsigned long long rows,
    unsigned long long cols,
    double* __restrict__ partials,
    unsigned int blocks_per_col)
{
    __shared__ double smem[REDUCE_BLOCK];
    unsigned int bid = blockIdx.x;
    unsigned long long col = (unsigned long long)blockIdx.y;
    if (col >= cols) return;
    const double2* cptr = mat + col * ld;
    unsigned long long stride = (unsigned long long)blocks_per_col * REDUCE_BLOCK;
    double acc = 0.0;
    for (unsigned long long i = (unsigned long long)bid * REDUCE_BLOCK + threadIdx.x;
         i < rows;
         i += stride) {
        double2 z = cptr[i];
        acc += z.x * z.x + z.y * z.y;
    }
    double sum = block_reduce_sum_f64(acc, smem);
    if (threadIdx.x == 0u) {
        partials[col * (unsigned long long)blocks_per_col + bid] = sum;
    }
}

extern "C" __global__ void k_residual_norm_sqr_stage1(
    const double2* __restrict__ x,
    unsigned long long x_ld,
    const double2* __restrict__ hx,
    unsigned long long hx_ld,
    const double* __restrict__ evals,
    unsigned long long rows,
    unsigned long long cols,
    double* __restrict__ partials,
    unsigned int blocks_per_col)
{
    __shared__ double smem[REDUCE_BLOCK];
    unsigned int bid = blockIdx.x;
    unsigned long long col = (unsigned long long)blockIdx.y;
    if (col >= cols) return;
    const double2* xptr = x + col * x_ld;
    const double2* hptr = hx + col * hx_ld;
    double ev = evals[col];
    unsigned long long stride = (unsigned long long)blocks_per_col * REDUCE_BLOCK;
    double acc = 0.0;
    for (unsigned long long i = (unsigned long long)bid * REDUCE_BLOCK + threadIdx.x;
         i < rows;
         i += stride) {
        double2 xc = xptr[i];
        double2 hc = hptr[i];
        double rx = hc.x - ev * xc.x;
        double ry = hc.y - ev * xc.y;
        acc += rx * rx + ry * ry;
    }
    double sum = block_reduce_sum_f64(acc, smem);
    if (threadIdx.x == 0u) {
        partials[col * (unsigned long long)blocks_per_col + bid] = sum;
    }
}

extern "C" __global__ void k_weighted_diag_expectation_stage1(
    const double2* __restrict__ x,
    unsigned long long x_ld,
    const double* __restrict__ diag,
    unsigned long long rows,
    unsigned long long cols,
    double* __restrict__ partials,
    unsigned int blocks_per_col)
{
    __shared__ double smem[REDUCE_BLOCK];
    unsigned int bid = blockIdx.x;
    unsigned long long col = (unsigned long long)blockIdx.y;
    if (col >= cols) return;
    const double2* xptr = x + col * x_ld;
    unsigned long long stride = (unsigned long long)blocks_per_col * REDUCE_BLOCK;
    double acc = 0.0;
    for (unsigned long long i = (unsigned long long)bid * REDUCE_BLOCK + threadIdx.x;
         i < rows;
         i += stride) {
        double2 z = xptr[i];
        acc += diag[i] * (z.x * z.x + z.y * z.y);
    }
    double sum = block_reduce_sum_f64(acc, smem);
    if (threadIdx.x == 0u) {
        partials[col * (unsigned long long)blocks_per_col + bid] = sum;
    }
}

extern "C" __global__ void k_col_real_inner_product_stage1(
    const double2* __restrict__ a,
    unsigned long long a_ld,
    const double2* __restrict__ b,
    unsigned long long b_ld,
    unsigned long long rows,
    unsigned long long cols,
    double* __restrict__ partials,
    unsigned int blocks_per_col)
{
    __shared__ double smem[REDUCE_BLOCK];
    unsigned int bid = blockIdx.x;
    unsigned long long col = (unsigned long long)blockIdx.y;
    if (col >= cols) return;
    const double2* aptr = a + col * a_ld;
    const double2* bptr = b + col * b_ld;
    unsigned long long stride = (unsigned long long)blocks_per_col * REDUCE_BLOCK;
    double acc = 0.0;
    for (unsigned long long i = (unsigned long long)bid * REDUCE_BLOCK + threadIdx.x;
         i < rows;
         i += stride) {
        double2 av = aptr[i];
        double2 bv = bptr[i];
        acc += av.x * bv.x + av.y * bv.y;
    }
    double sum = block_reduce_sum_f64(acc, smem);
    if (threadIdx.x == 0u) {
        partials[col * (unsigned long long)blocks_per_col + bid] = sum;
    }
}

// Stage 2: grid = (cols, 1), block = (256, 1)
extern "C" __global__ void k_reduce_cols_finalize_f64(
    const double* __restrict__ partials,
    unsigned int blocks_per_col,
    unsigned long long cols,
    double* __restrict__ out)
{
    __shared__ double smem[REDUCE_BLOCK];
    unsigned long long col = (unsigned long long)blockIdx.x;
    if (col >= cols) return;
    const double* pptr = partials + col * (unsigned long long)blocks_per_col;
    double acc = 0.0;
    for (unsigned int i = threadIdx.x; i < blocks_per_col; i += REDUCE_BLOCK) {
        acc += pptr[i];
    }
    double sum = block_reduce_sum_f64(acc, smem);
    if (threadIdx.x == 0u) {
        out[col] = sum;
    }
}

// Single-column complex inner product <a | b> = sum_i conj(a[i]) * b[i]
extern "C" __global__ void k_col_dot_c64_stage1(
    const double2* __restrict__ a,
    const double2* __restrict__ b,
    unsigned long long rows,
    double2* __restrict__ partials)
{
    __shared__ double2 smem[REDUCE_BLOCK];
    unsigned long long stride = (unsigned long long)gridDim.x * REDUCE_BLOCK;
    double re = 0.0;
    double im = 0.0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * REDUCE_BLOCK + threadIdx.x;
         i < rows;
         i += stride) {
        double2 av = a[i];
        double2 bv = b[i];
        re += av.x * bv.x + av.y * bv.y;
        im += av.x * bv.y - av.y * bv.x;
    }
    double2 sum = block_reduce_sum_c64(make_double2(re, im), smem);
    if (threadIdx.x == 0u) {
        partials[blockIdx.x] = sum;
    }
}

extern "C" __global__ void k_reduce_finalize_c64(
    const double2* __restrict__ partials,
    unsigned int blocks,
    double2* __restrict__ out)
{
    __shared__ double2 smem[REDUCE_BLOCK];
    double re = 0.0;
    double im = 0.0;
    for (unsigned int i = threadIdx.x; i < blocks; i += REDUCE_BLOCK) {
        re += partials[i].x;
        im += partials[i].y;
    }
    double2 sum = block_reduce_sum_c64(make_double2(re, im), smem);
    if (threadIdx.x == 0u) {
        out[0] = sum;
    }
}

extern "C" __global__ void k_sum_f64_stage1(
    const double* __restrict__ a,
    unsigned long long n,
    double* __restrict__ partials)
{
    __shared__ double smem[REDUCE_BLOCK];
    unsigned long long stride = (unsigned long long)gridDim.x * REDUCE_BLOCK;
    double acc = 0.0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * REDUCE_BLOCK + threadIdx.x;
         i < n;
         i += stride) {
        acc += a[i];
    }
    double sum = block_reduce_sum_f64(acc, smem);
    if (threadIdx.x == 0u) {
        partials[blockIdx.x] = sum;
    }
}

extern "C" __global__ void k_dot_f64_stage1(
    const double* __restrict__ a,
    const double* __restrict__ b,
    unsigned long long n,
    double* __restrict__ partials)
{
    __shared__ double smem[REDUCE_BLOCK];
    unsigned long long stride = (unsigned long long)gridDim.x * REDUCE_BLOCK;
    double acc = 0.0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * REDUCE_BLOCK + threadIdx.x;
         i < n;
         i += stride) {
        acc += a[i] * b[i];
    }
    double sum = block_reduce_sum_f64(acc, smem);
    if (threadIdx.x == 0u) {
        partials[blockIdx.x] = sum;
    }
}

extern "C" __global__ void k_weighted_norm_sqr_c64_stage1(
    const double2* __restrict__ a,
    const double* __restrict__ w,
    unsigned long long n,
    double* __restrict__ partials)
{
    __shared__ double smem[REDUCE_BLOCK];
    unsigned long long stride = (unsigned long long)gridDim.x * REDUCE_BLOCK;
    double acc = 0.0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * REDUCE_BLOCK + threadIdx.x;
         i < n;
         i += stride) {
        double2 z = a[i];
        acc += w[i] * (z.x * z.x + z.y * z.y);
    }
    double sum = block_reduce_sum_f64(acc, smem);
    if (threadIdx.x == 0u) {
        partials[blockIdx.x] = sum;
    }
}

// ---------------------------------------------------------------------------
// 6. Finiteness checks
// ---------------------------------------------------------------------------

extern "C" __global__ void k_check_finite_c64(
    const double2* __restrict__ mat,
    unsigned long long ld,
    unsigned long long rows,
    unsigned long long cols,
    unsigned int* __restrict__ nonfinite_flag)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = rows * cols;
    if (idx < total) {
        unsigned long long col = idx / rows;
        unsigned long long row = idx - col * rows;
        double2 z = mat[col * ld + row];
        if (!isfinite(z.x) || !isfinite(z.y)) {
            *nonfinite_flag = 1u;
        }
    }
}

extern "C" __global__ void k_check_finite_f64(
    const double* __restrict__ buf,
    unsigned long long n,
    unsigned int* __restrict__ nonfinite_flag)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (!isfinite(buf[i])) {
            *nonfinite_flag = 1u;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Spectral Hartree & PBE GGA field kernels
// ---------------------------------------------------------------------------

extern "C" __global__ void k_real_to_complex(
    const double* __restrict__ src,
    double2* __restrict__ dst,
    unsigned long long n)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = make_double2(src[i], 0.0);
    }
}

extern "C" __global__ void k_scale_c64(
    double2* __restrict__ buf,
    unsigned long long n,
    double scale)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double2 z = buf[i];
        buf[i] = make_double2(z.x * scale, z.y * scale);
    }
}

// Explicitly zero G=0 mode; apply coulomb[i] (= 4*pi/|G|^2) on nonzero modes.
extern "C" __global__ void k_apply_coulomb_g(
    const double2* __restrict__ rho_g,
    const double* __restrict__ coulomb,
    double2* __restrict__ vh_g,
    unsigned long long n)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (i == 0ull) {
            vh_g[0] = make_double2(0.0, 0.0);
        } else {
            double k = coulomb[i];
            double2 z = rho_g[i];
            vh_g[i] = make_double2(z.x * k, z.y * k);
        }
    }
}

extern "C" __global__ void k_complex_to_real_f64_stage1(
    const double2* __restrict__ src,
    double* __restrict__ dst,
    unsigned long long n,
    double* __restrict__ max_im_partials)
{
    __shared__ double smem[REDUCE_BLOCK];
    unsigned long long stride = (unsigned long long)gridDim.x * REDUCE_BLOCK;
    double local_max = 0.0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * REDUCE_BLOCK + threadIdx.x;
         i < n;
         i += stride) {
        double2 z = src[i];
        dst[i] = z.x;
        double aim = fabs(z.y);
        if (isnan(aim) || aim > local_max) {
            local_max = aim;
        }
    }
    unsigned int tid = threadIdx.x;
    smem[tid] = local_max;
    __syncthreads();
    for (unsigned int s = REDUCE_BLOCK >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            double other = smem[tid + s];
            if (isnan(other) || other > smem[tid]) {
                smem[tid] = other;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        max_im_partials[blockIdx.x] = smem[0];
    }
}

extern "C" __global__ void k_reduce_max_finalize_f64(
    const double* __restrict__ partials,
    unsigned int blocks,
    double* __restrict__ out)
{
    __shared__ double smem[REDUCE_BLOCK];
    double local_max = 0.0;
    for (unsigned int i = threadIdx.x; i < blocks; i += REDUCE_BLOCK) {
        double v = partials[i];
        if (isnan(v) || v > local_max) {
            local_max = v;
        }
    }
    unsigned int tid = threadIdx.x;
    smem[tid] = local_max;
    __syncthreads();
    for (unsigned int s = REDUCE_BLOCK >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            double other = smem[tid + s];
            if (isnan(other) || other > smem[tid]) {
                smem[tid] = other;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out[0] = smem[0];
    }
}

extern "C" __global__ void k_add_f64(
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ out,
    unsigned long long n)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

extern "C" __global__ void k_sub_f64(
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ out,
    unsigned long long n)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] - b[i];
    }
}

extern "C" __global__ void k_add_c64(
    const double2* __restrict__ a,
    const double2* __restrict__ b,
    double2* __restrict__ out,
    unsigned long long n)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double2 av = a[i];
        double2 bv = b[i];
        out[i] = make_double2(av.x + bv.x, av.y + bv.y);
    }
}

extern "C" __global__ void k_screen_density_r_stage1(
    const double* __restrict__ total,
    double threshold,
    double2* __restrict__ out,
    unsigned long long n,
    unsigned long long* __restrict__ count_partials)
{
    __shared__ unsigned long long smem[REDUCE_BLOCK];
    unsigned long long stride = (unsigned long long)gridDim.x * REDUCE_BLOCK;
    unsigned long long local_cnt = 0ull;
    for (unsigned long long i = (unsigned long long)blockIdx.x * REDUCE_BLOCK + threadIdx.x;
         i < n;
         i += stride) {
        double v = total[i];
        if (v <= threshold) {
            out[i] = make_double2(0.0, 0.0);
            local_cnt += 1ull;
        } else {
            out[i] = make_double2(v, 0.0);
        }
    }
    unsigned int tid = threadIdx.x;
    smem[tid] = local_cnt;
    __syncthreads();
    for (unsigned int s = REDUCE_BLOCK >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        count_partials[blockIdx.x] = smem[0];
    }
}

extern "C" __global__ void k_reduce_sum_u64_finalize(
    const unsigned long long* __restrict__ partials,
    unsigned int blocks,
    unsigned long long* __restrict__ out)
{
    __shared__ unsigned long long smem[REDUCE_BLOCK];
    unsigned long long acc = 0ull;
    for (unsigned int i = threadIdx.x; i < blocks; i += REDUCE_BLOCK) {
        acc += partials[i];
    }
    unsigned int tid = threadIdx.x;
    smem[tid] = acc;
    __syncthreads();
    for (unsigned int s = REDUCE_BLOCK >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out[0] = smem[0];
    }
}

// Multiply rho_g[g] by i * grad_mult[axis * n + g] for axis = 0, 1, 2.
// (re + i im) * (i m) = (-im * m) + i (re * m).
extern "C" __global__ void k_apply_grad_multipliers_batch3(
    const double2* __restrict__ rho_g,
    const double* __restrict__ grad_mult,
    double2* __restrict__ grad_g,
    unsigned long long n)
{
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g < n) {
        double2 z = rho_g[g];
        for (unsigned long long axis = 0ull; axis < 3ull; ++axis) {
            double m = grad_mult[axis * n + g];
            grad_g[axis * n + g] = make_double2(-z.y * m, z.x * m);
        }
    }
}

// rho_eff = (total <= threshold ? 0 : total);
// sigma = (rho_eff == 0 ? 0 : sum_axis (grad_r[axis].re)^2)
extern "C" __global__ void k_form_rho_sigma(
    const double* __restrict__ total,
    const double2* __restrict__ grad_r,
    unsigned long long n,
    double threshold,
    double* __restrict__ rho_eff,
    double* __restrict__ sigma)
{
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n) {
        double v = total[r];
        double reff = (v <= threshold) ? 0.0 : v;
        rho_eff[r] = reff;
        if (reff == 0.0) {
            sigma[r] = 0.0;
        } else {
            double gx = grad_r[r].x;
            double gy = grad_r[n + r].x;
            double gz = grad_r[2ull * n + r].x;
            sigma[r] = gx * gx + gy * gy + gz * gz;
        }
    }
}

extern "C" __global__ void k_form_fluxes_batch3(
    const double2* __restrict__ grad_r,
    const double* __restrict__ factor,
    double2* __restrict__ flux_c64,
    unsigned long long n)
{
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n) {
        double f = factor[r];
        for (unsigned long long axis = 0ull; axis < 3ull; ++axis) {
            double g = grad_r[axis * n + r].x;
            flux_c64[axis * n + r] = make_double2(g * f, 0.0);
        }
    }
}

// Fixed ascending axis order 0, 1, 2:
// div_g[g] = sum_axis (flux_g[axis*n + g] * inv_n) * (i * grad_mult[axis*n + g])
extern "C" __global__ void k_accumulate_divergence_g(
    const double2* __restrict__ flux_g,
    const double* __restrict__ grad_mult,
    double inv_n,
    double2* __restrict__ div_g,
    unsigned long long n)
{
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g < n) {
        double sum_re = 0.0;
        double sum_im = 0.0;
        for (unsigned long long axis = 0ull; axis < 3ull; ++axis) {
            double2 z = flux_g[axis * n + g];
            double m = grad_mult[axis * n + g];
            double zx = z.x * inv_n;
            double zy = z.y * inv_n;
            sum_re += -zy * m;
            sum_im +=  zx * m;
        }
        div_g[g] = make_double2(sum_re, sum_im);
    }
}

extern "C" __global__ void k_finalize_pbe_potentials(
    const double* __restrict__ vrho,
    const double2* __restrict__ div_c64,
    const double* __restrict__ vh,
    const double* __restrict__ v_ion,
    const double* __restrict__ total,
    double threshold,
    unsigned int screening,
    double* __restrict__ vxc_out,
    double* __restrict__ hxc_out,
    double* __restrict__ v_eff_out,
    unsigned long long n)
{
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n) {
        double vxc = (screening != 0u && total[r] <= threshold)
            ? 0.0
            : (vrho[r] - div_c64[r].x);
        double hxc = vh[r] + vxc;
        double veff = v_ion[r] + hxc;
        vxc_out[r] = vxc;
        hxc_out[r] = hxc;
        v_eff_out[r] = veff;
    }
}
