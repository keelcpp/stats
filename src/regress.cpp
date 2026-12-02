#include "stem/stats.h"

#include "keel/arena.h"
#include "keel/math.h"

using namespace keel;

namespace stem::stats {

namespace {

inline bool mul_overflows(usize a, usize b) noexcept {
    return a != 0u && b > Limits<usize>::kMax / a;
}

// Column-major Cholesky factorization M = L * L^T (lower-triangular L).
bool cholesky_col(const f64* M, f64* L, usize d) noexcept {
    for (usize i = 0; i < d * d; ++i) L[i] = 0.0;
    for (usize j = 0; j < d; ++j) {
        f64 s = M[j + j * d];
        for (usize k = 0; k < j; ++k) s -= L[j + k * d] * L[j + k * d];
        if (!(s > 0.0) || !is_finite(s)) return false;
        const f64 ljj = keel::sqrt(s);
        L[j + j * d] = ljj;
        for (usize i = j + 1; i < d; ++i) {
            f64 t = M[i + j * d];
            for (usize k = 0; k < j; ++k) t -= L[i + k * d] * L[j + k * d];
            L[i + j * d] = t / ljj;
        }
    }
    return true;
}

void fwd_solve_col(const f64* L, f64* z, const f64* b, usize d) noexcept {
    for (usize i = 0; i < d; ++i) {
        f64 s = b[i];
        for (usize k = 0; k < i; ++k) s -= L[i + k * d] * z[k];
        z[i] = s / L[i + i * d];
    }
}

void back_solve_col(const f64* L, f64* x, const f64* z, usize d) noexcept {
    for (usize i = d; i-- > 0;) {
        f64 s = z[i];
        for (usize k = i + 1; k < d; ++k) s -= L[k + i * d] * x[k];
        x[i] = s / L[i + i * d];
    }
}

// In-place Gaussian elimination with partial pivoting on row-major p x p M, length-p b.
bool gauss_solve_row(f64* M, f64* b, usize p) noexcept {
    for (usize k = 0; k < p; ++k) {
        usize piv = k;
        f64 pmax = keel::abs(M[k * p + k]);
        for (usize rr = k + 1; rr < p; ++rr) {
            const f64 v = keel::abs(M[rr * p + k]);
            if (v > pmax) {
                pmax = v;
                piv = rr;
            }
        }
        if (!(pmax > 0.0) || !is_finite(pmax)) return false;
        if (piv != k) {
            for (usize j = 0; j < p; ++j) keel::swap(M[k * p + j], M[piv * p + j]);
            keel::swap(b[k], b[piv]);
        }
        const f64 pv = M[k * p + k];
        for (usize rr = k + 1; rr < p; ++rr) {
            const f64 f = M[rr * p + k] / pv;
            for (usize j = k; j < p; ++j) M[rr * p + j] -= f * M[k * p + j];
            b[rr] -= f * b[k];
        }
    }
    for (usize k = p; k-- > 0;) {
        f64 s = b[k];
        for (usize j = k + 1; j < p; ++j) s -= M[k * p + j] * b[j];
        b[k] = s / M[k * p + k];
    }
    return true;
}

inline f64 sigmoid(f64 x) noexcept {
    if (x > 0.0) return 1.0 / (1.0 + keel::exp(-x));
    const f64 e = keel::exp(x);
    return e / (1.0 + e);
}

inline f64 inv_link(f64 e, GlmLink link) noexcept {
    switch (link) {
        case GlmLink::Identity:
            return e;
        case GlmLink::Logit:
            return sigmoid(e);
        case GlmLink::Log:
            return keel::exp(clamp(e, -500.0, 500.0));
        case GlmLink::Reciprocal: {
            const f64 r = (keel::abs(e) > 1e-300) ? e : ((e < 0.0) ? -1e-300 : 1e-300);
            return 1.0 / r;
        }
        case GlmLink::Probit:
            return norm_cdf(e, 0.0, 1.0);
    }
    return e;
}

inline f64 deta_dmu(f64 mu, GlmLink link) noexcept {
    switch (link) {
        case GlmLink::Identity:
            return 1.0;
        case GlmLink::Logit: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            return 1.0 / (m * (1.0 - m));
        }
        case GlmLink::Log:
            return 1.0 / max(mu, 1e-12);
        case GlmLink::Reciprocal: {
            const f64 m = (keel::abs(mu) > 1e-300) ? mu : 1e-300;
            return -1.0 / (m * m);
        }
        case GlmLink::Probit: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            const f64 z = norm_inv(m, 0.0, 1.0);
            const f64 phi = norm_pdf(z, 0.0, 1.0);
            return (phi > 1e-300) ? (1.0 / phi) : 1e300;
        }
    }
    return 1.0;
}

inline f64 variance_fn(f64 mu, GlmDist d) noexcept {
    switch (d) {
        case GlmDist::Normal:
            return 1.0;
        case GlmDist::Binomial: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            return m * (1.0 - m);
        }
        case GlmDist::Poisson:
            return max(mu, 1e-12);
        case GlmDist::Gamma: {
            const f64 m = max(mu, 1e-12);
            return m * m;
        }
        case GlmDist::InverseGaussian: {
            const f64 m = max(mu, 1e-12);
            return m * m * m;
        }
    }
    return 1.0;
}

inline f64 initial_mu(f64 yi, GlmDist d) noexcept {
    switch (d) {
        case GlmDist::Normal:
            return yi;
        case GlmDist::Binomial:
            return (clamp(yi, 0.0, 1.0) + 0.5) / 2.0;
        case GlmDist::Poisson:
            return max(yi + 0.1, 0.1);
        case GlmDist::Gamma:
        case GlmDist::InverseGaussian:
            return max(yi, 0.1);
    }
    return yi;
}

inline f64 dev_term(f64 y, f64 mu, GlmDist d) noexcept {
    switch (d) {
        case GlmDist::Normal: {
            const f64 r = y - mu;
            return r * r;
        }
        case GlmDist::Binomial: {
            const f64 m = clamp(mu, 1e-12, 1.0 - 1e-12);
            const f64 yy = clamp(y, 0.0, 1.0);
            f64 t = 0.0;
            if (yy > 0.0) t += yy * keel::log(yy / m);
            if (yy < 1.0) t += (1.0 - yy) * keel::log((1.0 - yy) / (1.0 - m));
            return 2.0 * t;
        }
        case GlmDist::Poisson: {
            const f64 m = max(mu, 1e-12);
            const f64 yy = max(y, 0.0);
            const f64 term_y = (yy > 0.0) ? (yy * keel::log(yy / m)) : 0.0;
            return 2.0 * (term_y - (yy - m));
        }
        case GlmDist::Gamma: {
            const f64 m = max(mu, 1e-12);
            const f64 yy = max(y, 1e-12);
            return 2.0 * (-keel::log(yy / m) + (yy - m) / m);
        }
        case GlmDist::InverseGaussian: {
            const f64 m = max(mu, 1e-12);
            const f64 yy = max(y, 1e-12);
            const f64 r = yy - m;
            return r * r / (yy * m * m);
        }
    }
    return 0.0;
}

inline GlmLink canonical_link(GlmDist d) noexcept {
    switch (d) {
        case GlmDist::Normal:
            return GlmLink::Identity;
        case GlmDist::Binomial:
            return GlmLink::Logit;
        case GlmDist::Poisson:
            return GlmLink::Log;
        case GlmDist::Gamma:
        case GlmDist::InverseGaussian:
            return GlmLink::Reciprocal;
    }
    return GlmLink::Identity;
}

Result<f64> lscov_impl(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> diag_weights,
                       MatRef<f64> full_cov_v, MutArrayRef<f64> out_x, MutArrayRef<f64> out_stdx,
                       MutMatRef<f64> out_s, Allocator* alloc) {
    const usize n = a.rows();
    const usize p = a.cols();
    if (n == 0 || p == 0 || mul_overflows(p, p) || b.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (out_x.size() != p || out_stdx.size() != p || out_s.rows() != p || out_s.cols() != p) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool full_cov = !full_cov_v.empty();
    const bool weighted = !diag_weights.empty();
    if (full_cov && (full_cov_v.rows() != n || full_cov_v.cols() != n)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (weighted && diag_weights.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (weighted) {
        for (usize i = 0; i < n; ++i) {
            if (!(diag_weights[i] >= 0.0) || !is_finite(diag_weights[i])) {
                return Error{ErrorCode::InvalidArgument};
            }
        }
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> xtwx(p * p, 0.0, sa);
    Array<f64> xtwy(p, 0.0, sa);
    Array<f64> a_tilde(sa);
    Array<f64> b_tilde(sa);

    if (full_cov) {
        if (mul_overflows(n, n)) return Error{ErrorCode::InvalidArgument};
        Array<f64> V(n * n, 0.0, sa);
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                const f64 vij = full_cov_v(i, j);
                const f64 vji = full_cov_v(j, i);
                if (!is_finite(vij) || keel::abs(vij - vji) > 1e-10 * (1.0 + keel::abs(vij))) {
                    return Error{ErrorCode::InvalidArgument};
                }
                V[i + j * n] = 0.5 * (vij + vji);
            }
        }
        Array<f64> lv(n * n, 0.0, sa);
        if (!cholesky_col(V.data(), lv.data(), n)) return Error{ErrorCode::InvalidArgument};

        a_tilde.resize(n * p, 0.0);
        b_tilde.resize(n, 0.0);
        Array<f64> col_in(n, 0.0, sa);
        for (usize j = 0; j < p; ++j) {
            for (usize i = 0; i < n; ++i) col_in[i] = a(i, j);
            fwd_solve_col(lv.data(), a_tilde.data() + j * n, col_in.data(), n);
        }
        for (usize i = 0; i < n; ++i) col_in[i] = b[i];
        fwd_solve_col(lv.data(), b_tilde.data(), col_in.data(), n);

        for (usize i = 0; i < n; ++i) {
            const f64 bi = b_tilde[i];
            for (usize j = 0; j < p; ++j) {
                const f64 xij = a_tilde[i + j * n];
                xtwy[j] += xij * bi;
                for (usize k = j; k < p; ++k) xtwx[k + j * p] += xij * a_tilde[i + k * n];
            }
        }
    } else {
        for (usize i = 0; i < n; ++i) {
            const f64 wii = weighted ? diag_weights[i] : 1.0;
            const f64 bi = b[i];
            for (usize j = 0; j < p; ++j) {
                const f64 xij = a(i, j);
                xtwy[j] += wii * xij * bi;
                for (usize k = j; k < p; ++k) xtwx[k + j * p] += wii * xij * a(i, k);
            }
        }
    }
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < j; ++k) xtwx[k + j * p] = xtwx[j + k * p];
    }

    Array<f64> L(p * p, 0.0, sa);
    if (!cholesky_col(xtwx.data(), L.data(), p)) return Error{ErrorCode::Singular};

    Array<f64> z(p, 0.0, sa);
    fwd_solve_col(L.data(), z.data(), xtwy.data(), p);
    back_solve_col(L.data(), out_x.data(), z.data(), p);

    f64 ssr_w = 0.0;
    if (full_cov) {
        for (usize i = 0; i < n; ++i) {
            f64 pred = 0.0;
            for (usize j = 0; j < p; ++j) pred += a_tilde[i + j * n] * out_x[j];
            const f64 ri = b_tilde[i] - pred;
            ssr_w += ri * ri;
        }
    } else {
        for (usize i = 0; i < n; ++i) {
            f64 pred = 0.0;
            for (usize j = 0; j < p; ++j) pred += a(i, j) * out_x[j];
            const f64 ri = b[i] - pred;
            const f64 wii = weighted ? diag_weights[i] : 1.0;
            ssr_w += wii * ri * ri;
        }
    }

    const f64 df_err = as<f64>(n) - as<f64>(p);
    const f64 out_mse = (df_err > 0.0) ? (ssr_w / df_err) : Limits<f64>::quiet_nan();

    Array<f64> ej(p, 0.0, sa);
    Array<f64> zj(p, 0.0, sa);
    Array<f64> mj(p, 0.0, sa);
    for (usize j = 0; j < p; ++j) {
        for (usize i = 0; i < p; ++i) ej[i] = 0.0;
        ej[j] = 1.0;
        fwd_solve_col(L.data(), zj.data(), ej.data(), p);
        back_solve_col(L.data(), mj.data(), zj.data(), p);
        for (usize i = 0; i < p; ++i) out_s(i, j) = out_mse * mj[i];
    }
    for (usize j = 0; j < p; ++j) {
        const f64 v = out_s(j, j);
        out_stdx[j] = is_nan(v) ? v : keel::sqrt(max(v, 0.0));
    }
    return out_mse;
}

} // namespace

Result<RegressStats> regress(MatRef<f64> x, ArrayRef<f64> y, f64 alpha, MutArrayRef<f64> out_beta,
                             MutMatRef<f64> out_bint, MutArrayRef<f64> out_r,
                             MutMatRef<f64> out_rint, Allocator* alloc) {
    const usize n = x.rows();
    const usize p = x.cols();
    if (n == 0 || p == 0 || !(alpha > 0.0 && alpha < 1.0) || mul_overflows(p, p) || y.size() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (out_beta.size() != p || out_bint.rows() != p || out_bint.cols() != 2 || out_r.size() != n ||
        out_rint.rows() != n || out_rint.cols() != 2) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> xtx(p * p, 0.0, sa);
    Array<f64> xty(p, 0.0, sa);
    for (usize j = 0; j < p; ++j) {
        for (usize i = 0; i < n; ++i) {
            const f64 xij = x(i, j);
            xty[j] += xij * y[i];
            for (usize k = j; k < p; ++k) {
                xtx[k + j * p] += xij * x(i, k);
            }
        }
    }
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < j; ++k) xtx[k + j * p] = xtx[j + k * p];
    }

    Array<f64> L(p * p, 0.0, sa);
    if (!cholesky_col(xtx.data(), L.data(), p)) return Error{ErrorCode::Singular};

    Array<f64> z(p, 0.0, sa);
    fwd_solve_col(L.data(), z.data(), xty.data(), p);
    back_solve_col(L.data(), out_beta.data(), z.data(), p);

    f64 ssr = 0.0;
    for (usize i = 0; i < n; ++i) {
        f64 pred = 0.0;
        for (usize j = 0; j < p; ++j) pred += x(i, j) * out_beta[j];
        const f64 ri = y[i] - pred;
        out_r[i] = ri;
        ssr += ri * ri;
    }

    const f64 nan_v = Limits<f64>::quiet_nan();
    const f64 df_err = as<f64>(n) - as<f64>(p);
    const f64 sigma2 = (df_err > 0.0) ? (ssr / df_err) : nan_v;

    Array<f64> inv_mat(p * p, 0.0, sa);
    Array<f64> inv_diag(p, 0.0, sa);
    {
        Array<f64> ej(p, 0.0, sa);
        Array<f64> zj(p, 0.0, sa);
        Array<f64> mj(p, 0.0, sa);
        for (usize j = 0; j < p; ++j) {
            for (usize i = 0; i < p; ++i) ej[i] = 0.0;
            ej[j] = 1.0;
            fwd_solve_col(L.data(), zj.data(), ej.data(), p);
            back_solve_col(L.data(), mj.data(), zj.data(), p);
            for (usize i = 0; i < p; ++i) inv_mat[i + j * p] = mj[i];
            inv_diag[j] = mj[j];
        }
    }

    const f64 tcrit = (df_err > 0.0) ? t_inv(1.0 - alpha / 2.0, df_err) : 0.0;
    for (usize j = 0; j < p; ++j) {
        const f64 se = (!is_nan(sigma2) && inv_diag[j] > 0.0) ? keel::sqrt(sigma2 * inv_diag[j]) : nan_v;
        out_bint(j, 0) = out_beta[j] - tcrit * se;
        out_bint(j, 1) = out_beta[j] + tcrit * se;
    }

    f64 y_mean = 0.0;
    for (usize i = 0; i < n; ++i) y_mean += y[i];
    y_mean /= as<f64>(n);
    f64 ss_tot = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 d = y[i] - y_mean;
        ss_tot += d * d;
    }
    const f64 r2 = (ss_tot > 0.0) ? (1.0 - ssr / ss_tot) : nan_v;
    const f64 df_model = as<f64>(p) - 1.0;
    f64 f_stat = nan_v;
    f64 p_f = nan_v;
    if (df_model > 0.0 && df_err > 0.0 && !is_nan(r2)) {
        if (ssr == 0.0 && ss_tot > 0.0) {
            f_stat = Limits<f64>::infinity();
            p_f = 0.0;
        } else if ((1.0 - r2) > 0.0) {
            f_stat = (r2 / df_model) / ((1.0 - r2) / df_err);
            p_f = max(0.0, 1.0 - f_cdf(f_stat, df_model, df_err));
        }
    }
    const RegressStats out_stats{r2, f_stat, p_f, sigma2};

    const f64 nu = df_err;
    const f64 rmse = (!is_nan(sigma2) && sigma2 > 0.0) ? keel::sqrt(sigma2) : 0.0;
    const f64 tcrit_r = (nu > 1.0) ? t_inv(1.0 - alpha / 2.0, nu - 1.0) : tcrit;
    constexpr f64 kEpsThresh = 1.4901161193847656e-08;
    for (usize i = 0; i < n; ++i) {
        f64 hii = 0.0;
        for (usize j = 0; j < p; ++j) {
            f64 row = 0.0;
            for (usize k = 0; k < p; ++k) row += inv_mat[j + k * p] * x(i, k);
            hii += x(i, j) * row;
        }
        const f64 one_minus_h = 1.0 - hii;
        f64 ser = 0.0;
        if (one_minus_h > kEpsThresh && is_finite(one_minus_h)) {
            if (nu > 1.0) {
                const f64 denom = (nu - 1.0) * one_minus_h;
                const f64 sigma_i =
                    keel::sqrt(max(0.0, (nu * sigma2 / (nu - 1.0)) - (out_r[i] * out_r[i]) / denom));
                ser = keel::sqrt(one_minus_h) * sigma_i;
            } else {
                ser = keel::sqrt(one_minus_h) * rmse;
            }
        }
        out_rint(i, 0) = out_r[i] - tcrit_r * ser;
        out_rint(i, 1) = out_r[i] + tcrit_r * ser;
    }

    return out_stats;
}

Result<f64> lscov(MatRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out_x,
                  MutArrayRef<f64> out_stdx, MutMatRef<f64> out_s, Allocator* alloc) {
    return lscov_impl(a, b, {}, {}, out_x, out_stdx, out_s, alloc);
}

Result<f64> lscov(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> weights, MutArrayRef<f64> out_x,
                  MutArrayRef<f64> out_stdx, MutMatRef<f64> out_s, Allocator* alloc) {
    return lscov_impl(a, b, weights, {}, out_x, out_stdx, out_s, alloc);
}

Result<f64> lscov(MatRef<f64> a, ArrayRef<f64> b, MatRef<f64> cov_v, MutArrayRef<f64> out_x,
                  MutArrayRef<f64> out_stdx, MutMatRef<f64> out_s, Allocator* alloc) {
    if (cov_v.empty()) return Error{ErrorCode::InvalidArgument};
    return lscov_impl(a, b, {}, cov_v, out_x, out_stdx, out_s, alloc);
}

Error ridge(MatRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> k_vals, bool scaled, MutMatRef<f64> out_b,
            Allocator* alloc) {
    const usize n = x.rows();
    const usize p = x.cols();
    const usize nk = k_vals.size();
    const usize out_rows = scaled ? p : (p + 1);
    if (n == 0 || p == 0 || nk == 0 || mul_overflows(p, p) || y.size() != n ||
        out_b.rows() != out_rows || out_b.cols() != nk) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < nk; ++i) {
        if (!(k_vals[i] >= 0.0) || !is_finite(k_vals[i])) return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    f64 y_mean = 0.0;
    for (usize i = 0; i < n; ++i) y_mean += y[i];
    y_mean /= as<f64>(n);
    Array<f64> yc(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) yc[i] = y[i] - y_mean;

    Array<f64> x_mean(p, 0.0, sa);
    Array<f64> x_std(p, 0.0, sa);
    Array<f64> xs(n * p, 0.0, sa);
    for (usize j = 0; j < p; ++j) {
        for (usize i = 0; i < n; ++i) x_mean[j] += x(i, j);
        x_mean[j] /= as<f64>(n);
        f64 sq = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 d = x(i, j) - x_mean[j];
            xs[i + j * n] = d;
            sq += d * d;
        }
        const f64 s = (n > 1) ? keel::sqrt(sq / as<f64>(n - 1)) : 1.0;
        x_std[j] = s;
        if (s > 0.0) {
            for (usize i = 0; i < n; ++i) xs[i + j * n] /= s;
        }
    }

    Array<f64> xtx(p * p, 0.0, sa);
    Array<f64> xty(p, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        const f64 yi = yc[i];
        for (usize j = 0; j < p; ++j) {
            const f64 xij = xs[i + j * n];
            xty[j] += xij * yi;
            for (usize kk = j; kk < p; ++kk) xtx[kk + j * p] += xij * xs[i + kk * n];
        }
    }
    for (usize j = 0; j < p; ++j) {
        for (usize kk = 0; kk < j; ++kk) xtx[kk + j * p] = xtx[j + kk * p];
    }

    Array<f64> M(p * p, 0.0, sa);
    Array<f64> L(p * p, 0.0, sa);
    Array<f64> beta(p, 0.0, sa);
    Array<f64> z(p, 0.0, sa);

    for (usize k_idx = 0; k_idx < nk; ++k_idx) {
        const f64 k = k_vals[k_idx];
        for (usize j = 0; j < p * p; ++j) M[j] = xtx[j];
        for (usize j = 0; j < p; ++j) M[j + j * p] += k;
        if (!cholesky_col(M.data(), L.data(), p)) return Error{ErrorCode::Singular};
        fwd_solve_col(L.data(), z.data(), xty.data(), p);
        back_solve_col(L.data(), beta.data(), z.data(), p);
        if (scaled) {
            for (usize j = 0; j < p; ++j) out_b(j, k_idx) = beta[j];
        } else {
            f64 intercept = y_mean;
            for (usize j = 0; j < p; ++j) {
                const f64 bj = (x_std[j] > 0.0) ? (beta[j] / x_std[j]) : 0.0;
                out_b(j + 1, k_idx) = bj;
                intercept -= bj * x_mean[j];
            }
            out_b(0, k_idx) = intercept;
        }
    }
    return Error::ok();
}

Result<GlmFitOut> glmfit(MatRef<f64> x, ArrayRef<f64> y, GlmDist distr, GlmLink link,
                         Allocator* alloc) {
    const usize n = y.size();
    const usize p_in = x.empty() ? 0u : x.cols();
    if (!x.empty() && x.rows() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize p = p_in + 1;
    if (n == 0 || mul_overflows(n, p) || mul_overflows(p, p) || n <= p) {
        return Error{ErrorCode::InvalidArgument};
    }

    if (link == GlmLink::Identity && distr != GlmDist::Normal) {
        link = canonical_link(distr);
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* const sa = scratch.allocator();

    Array<f64> xb(n * p, 0.0, sa);
    for (usize i = 0; i < n; ++i) xb[i] = 1.0;
    for (usize j = 0; j < p_in; ++j) {
        for (usize i = 0; i < n; ++i) xb[(j + 1) * n + i] = x(i, j);
    }

    Array<f64> mu(n, 0.0, sa);
    Array<f64> eta(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        mu[i] = initial_mu(y[i], distr);
        switch (link) {
            case GlmLink::Identity:
                eta[i] = mu[i];
                break;
            case GlmLink::Logit: {
                const f64 m = clamp(mu[i], 1e-12, 1.0 - 1e-12);
                eta[i] = keel::log(m / (1.0 - m));
                break;
            }
            case GlmLink::Log:
                eta[i] = keel::log(max(mu[i], 1e-12));
                break;
            case GlmLink::Reciprocal:
                eta[i] = 1.0 / max(mu[i], 1e-12);
                break;
            case GlmLink::Probit: {
                const f64 m = clamp(mu[i], 1e-12, 1.0 - 1e-12);
                eta[i] = norm_inv(m, 0.0, 1.0);
                break;
            }
        }
    }

    Array<f64> beta(p, 0.0, sa);
    Array<f64> beta_prev(p, 0.0, sa);
    Array<f64> z(n, 0.0, sa);
    Array<f64> w(n, 0.0, sa);
    Array<f64> M(p * p, 0.0, sa);
    Array<f64> b(p, 0.0, sa);

    constexpr i32 kMaxIter = 100;
    constexpr f64 kTol = 1e-8;
    for (i32 it = 0; it < kMaxIter; ++it) {
        for (usize i = 0; i < n; ++i) {
            const f64 de = deta_dmu(mu[i], link);
            const f64 v = variance_fn(mu[i], distr);
            w[i] = 1.0 / (v * de * de + 1e-30);
            z[i] = eta[i] + (y[i] - mu[i]) * de;
        }
        for (usize i = 0; i < p; ++i) {
            for (usize j = 0; j < p; ++j) {
                f64 s = 0.0;
                for (usize k = 0; k < n; ++k) s += xb[i * n + k] * w[k] * xb[j * n + k];
                M[i * p + j] = s;
            }
            f64 s = 0.0;
            for (usize k = 0; k < n; ++k) s += xb[i * n + k] * w[k] * z[k];
            b[i] = s;
        }
        if (!gauss_solve_row(M.data(), b.data(), p)) {
            if (it == 0) return Error{ErrorCode::Singular};
            break;
        }

        for (usize j = 0; j < p; ++j) {
            beta_prev[j] = beta[j];
            beta[j] = b[j];
        }
        for (usize i = 0; i < n; ++i) {
            f64 e = 0.0;
            for (usize j = 0; j < p; ++j) e += xb[j * n + i] * beta[j];
            eta[i] = e;
            mu[i] = inv_link(e, link);
        }

        f64 max_step = 0.0;
        f64 max_beta = 0.0;
        for (usize j = 0; j < p; ++j) {
            max_step = max(max_step, keel::abs(beta[j] - beta_prev[j]));
            max_beta = max(max_beta, keel::abs(beta[j]));
        }
        if (it > 0 && max_step < kTol * max(max_beta, 1.0)) break;
    }

    GlmFitOut out(alloc);
    f64 dev = 0.0;
    f64 pearson_chi2 = 0.0;
    out.wts.resize(n);
    out.resid.resize(n);
    for (usize i = 0; i < n; ++i) {
        dev += dev_term(y[i], mu[i], distr);
        const f64 de = deta_dmu(mu[i], link);
        const f64 v = max(variance_fn(mu[i], distr), 1e-30);
        out.wts[i] = 1.0 / (v * de * de + 1e-30);
        const f64 r = y[i] - mu[i];
        out.resid[i] = r;
        pearson_chi2 += (r * r) / v;
    }

    const f64 dfe = as<f64>(n - p);
    const f64 sfit = keel::sqrt(max(0.0, dev) / dfe);
    const bool estdisp = (distr == GlmDist::Normal || distr == GlmDist::Gamma ||
                          distr == GlmDist::InverseGaussian);
    const f64 s_disp =
        !estdisp ? 1.0 : ((distr == GlmDist::Normal) ? sfit : keel::sqrt(pearson_chi2 / dfe));

    Array<f64> J(p * p, 0.0, sa);
    for (usize i = 0; i < p; ++i) {
        for (usize j = 0; j < p; ++j) {
            f64 acc = 0.0;
            for (usize k = 0; k < n; ++k) acc += xb[i * n + k] * out.wts[k] * xb[j * n + k];
            J[i * p + j] = acc;
        }
    }

    out.beta.resize(p);
    for (usize j = 0; j < p; ++j) out.beta[j] = beta[j];
    out.deviance = dev;
    out.dfe = dfe;
    out.sfit = sfit;
    out.s = s_disp;
    out.estdisp = estdisp;

    out.covb.resize(p * p, 0.0);
    Array<f64> rhs(p, 0.0, sa);
    for (usize col = 0; col < p; ++col) {
        for (usize i = 0; i < p * p; ++i) M[i] = J[i];
        for (usize i = 0; i < p; ++i) rhs[i] = 0.0;
        rhs[col] = 1.0;
        if (gauss_solve_row(M.data(), rhs.data(), p)) {
            for (usize row = 0; row < p; ++row) {
                out.covb[row + col * p] = (s_disp * s_disp) * rhs[row];
            }
        }
    }

    out.se.resize(p);
    out.t_stat.resize(p);
    for (usize j = 0; j < p; ++j) {
        const f64 sej = keel::sqrt(max(0.0, out.covb[j + j * p]));
        out.se[j] = sej;
        out.t_stat[j] = (sej > 0.0) ? (beta[j] / sej) : 0.0;
    }

    out.coeffcorr.resize(p * p);
    for (usize j = 0; j < p; ++j) {
        for (usize k = 0; k < p; ++k) {
            const f64 sej = out.se[j];
            const f64 sek = out.se[k];
            out.coeffcorr[j + k * p] =
                (sej > 0.0 && sek > 0.0) ? (out.covb[j + k * p] / (sej * sek)) : (j == k ? 1.0 : 0.0);
        }
    }
    return out;
}

Error glmval(ArrayRef<f64> beta, MatRef<f64> x, GlmLink link, MutArrayRef<f64> out_y) noexcept {
    if (x.empty()) {
        if (beta.size() != 1u) return Error{ErrorCode::InvalidArgument};
        const f64 val = inv_link(beta[0], link);
        for (usize i = 0; i < out_y.size(); ++i) out_y[i] = val;
        return Error::ok();
    }
    const usize m = x.rows();
    const usize p_in = x.cols();
    if (beta.size() != p_in + 1u || out_y.size() != m) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < m; ++i) {
        f64 eta = beta[0];
        for (usize j = 0; j < p_in; ++j) eta += x(i, j) * beta[j + 1];
        out_y[i] = inv_link(eta, link);
    }
    return Error::ok();
}

} // namespace stem::stats
