// DCGN native kernels.
//
// Layout is compact NCHW: x[n, c, k] is at
//   ((n * C + c) * S + k)
// where S is the number of spatial positions.  A channel group is the explicit
// half-open interval [starts[g], ends[g]).  Zero-length groups are valid and
// simply produce zero-count statistics.

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(_OPENMP)
#include <omp.h>
#endif

extern "C" {

const char *dcgn_core_version(void) {
    return "dcgn-native-1.0";
}

static void configure_threads(int threads) {
#if defined(_OPENMP)
    if (threads > 0) {
        omp_set_num_threads(threads);
    }
#else
    (void)threads;
#endif
}

// Compute mergeable Welford statistics for every local (sample, group) family.
int dcgn_local_welford_f64(
    const double *x,
    int sample_count,
    int channels,
    int spatial_count,
    const int *group_starts,
    const int *group_ends,
    int group_count,
    long long *counts,
    double *means,
    double *m2_values,
    int threads) {
    if (x == nullptr || group_starts == nullptr || group_ends == nullptr ||
        counts == nullptr || means == nullptr || m2_values == nullptr) {
        return -1;
    }
    if (sample_count <= 0 || channels <= 0 || spatial_count <= 0 || group_count <= 0) {
        return -2;
    }

    configure_threads(threads);
    const int family_count = sample_count * group_count;
    for (int i = 0; i < family_count; ++i) {
        counts[i] = 0;
        means[i] = 0.0;
        m2_values[i] = 0.0;
    }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int sample = 0; sample < sample_count; ++sample) {
        for (int group = 0; group < group_count; ++group) {
            const int start = group_starts[group];
            const int end = group_ends[group];
            long long count = 0;
            double mean = 0.0;
            double m2 = 0.0;

            for (int channel = start; channel < end; ++channel) {
                const size_t base =
                    (static_cast<size_t>(sample) * channels + channel) * spatial_count;
                for (int spatial = 0; spatial < spatial_count; ++spatial) {
                    const double value = x[base + static_cast<size_t>(spatial)];
                    ++count;
                    const double delta = value - mean;
                    mean += delta / static_cast<double>(count);
                    const double delta2 = value - mean;
                    m2 += delta * delta2;
                }
            }

            const size_t index = static_cast<size_t>(sample) * group_count + group;
            counts[index] = count;
            means[index] = mean;
            m2_values[index] = m2;
        }
    }
    return 0;
}

// Apply global family statistics and accumulate affine parameter gradients.
//
// family_mean and family_inv_std are indexed [sample * group_count + group].
// When dout is null this is forward-only.  When dgamma/dbeta are non-null they
// are reset and filled with channel-wise sums.  y may alias x for in-place
// normalization because all family statistics have already been computed.
int dcgn_apply_affine_f64(
    const double *x,
    const double *dout,
    double *y,
    int sample_count,
    int channels,
    int spatial_count,
    int group_count,
    const int *channel_group,
    const double *family_mean,
    const double *family_inv_std,
    const double *gamma,
    const double *beta,
    double *dgamma,
    double *dbeta,
    int threads) {
    if (x == nullptr || y == nullptr || channel_group == nullptr ||
        family_mean == nullptr || family_inv_std == nullptr || gamma == nullptr ||
        beta == nullptr) {
        return -1;
    }
    if (sample_count <= 0 || channels <= 0 || spatial_count <= 0 || group_count <= 0) {
        return -2;
    }
    if ((dgamma == nullptr) != (dbeta == nullptr)) {
        return -3;
    }

    configure_threads(threads);
    if (dgamma != nullptr) {
        std::memset(dgamma, 0, static_cast<size_t>(channels) * sizeof(double));
    }
    if (dbeta != nullptr) {
        std::memset(dbeta, 0, static_cast<size_t>(channels) * sizeof(double));
    }

    // Parallelize by output channel.  Each channel owns one accumulator, so
    // affine gradient sums need no atomics and remain deterministic.
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int channel = 0; channel < channels; ++channel) {
        const int group = channel_group[channel];
        const double gamma_value = gamma[channel];
        const double beta_value = beta[channel];
        double gamma_gradient = 0.0;
        double beta_gradient = 0.0;

        for (int sample = 0; sample < sample_count; ++sample) {
            const size_t family_index =
                static_cast<size_t>(sample) * group_count + group;
            const double mean = family_mean[family_index];
            const double inv_std = family_inv_std[family_index];
            const size_t base =
                (static_cast<size_t>(sample) * channels + channel) * spatial_count;

            const double *input_channel = x + base;
            double *output_channel = y + base;
            const double *upstream_channel =
                dout == nullptr ? nullptr : dout + base;

            for (int spatial = 0; spatial < spatial_count; ++spatial) {
                const double normalized =
                    (input_channel[spatial] - mean) * inv_std;
                output_channel[spatial] =
                    gamma_value * normalized + beta_value;

                if (upstream_channel != nullptr) {
                    const double upstream = upstream_channel[spatial];
                    gamma_gradient += upstream * normalized;
                    beta_gradient += upstream;
                }
            }
        }

        if (dgamma != nullptr) {
            dgamma[channel] = gamma_gradient;
        }
        if (dbeta != nullptr) {
            dbeta[channel] = beta_gradient;
        }
    }
    return 0;
}

// Deliberately simple serial group-by-group baseline used by the benchmark.
// It performs one Welford pass and one affine transform/gradient pass per group.
int dcgn_baseline_per_group_f64(
    const double *x,
    const double *dout,
    double *y,
    int sample_count,
    int channels,
    int spatial_count,
    int group_count,
    const int *group_starts,
    const int *group_ends,
    const double *gamma,
    const double *beta,
    double *dgamma,
    double *dbeta,
    double epsilon) {
    if (x == nullptr || y == nullptr || group_starts == nullptr || group_ends == nullptr ||
        gamma == nullptr || beta == nullptr) {
        return -1;
    }
    if (sample_count <= 0 || channels <= 0 || spatial_count <= 0 || group_count <= 0 ||
        epsilon <= 0.0) {
        return -2;
    }
    if (dgamma != nullptr) {
        std::memset(dgamma, 0, static_cast<size_t>(channels) * sizeof(double));
    }
    if (dbeta != nullptr) {
        std::memset(dbeta, 0, static_cast<size_t>(channels) * sizeof(double));
    }

    for (int group = 0; group < group_count; ++group) {
        const int start = group_starts[group];
        const int end = group_ends[group];
        for (int sample = 0; sample < sample_count; ++sample) {
            long long count = 0;
            double mean = 0.0;
            double m2 = 0.0;

            for (int channel = start; channel < end; ++channel) {
                const size_t base =
                    (static_cast<size_t>(sample) * channels + channel) * spatial_count;
                for (int spatial = 0; spatial < spatial_count; ++spatial) {
                    const double value = x[base + static_cast<size_t>(spatial)];
                    ++count;
                    const double delta = value - mean;
                    mean += delta / static_cast<double>(count);
                    const double delta2 = value - mean;
                    m2 += delta * delta2;
                }
            }

            if (count == 0) {
                continue;
            }
            const double variance = m2 / static_cast<double>(count);
            const double inv_std = 1.0 / std::sqrt(variance + epsilon);

            for (int channel = start; channel < end; ++channel) {
                const double gamma_value = gamma[channel];
                const double beta_value = beta[channel];
                const size_t base =
                    (static_cast<size_t>(sample) * channels + channel) * spatial_count;
                const double *input_channel = x + base;
                double *output_channel = y + base;
                const double *upstream_channel =
                    dout == nullptr ? nullptr : dout + base;

                for (int spatial = 0; spatial < spatial_count; ++spatial) {
                    const double normalized =
                        (input_channel[spatial] - mean) * inv_std;
                    output_channel[spatial] =
                        gamma_value * normalized + beta_value;
                    if (upstream_channel != nullptr && dgamma != nullptr &&
                        dbeta != nullptr) {
                        const double upstream = upstream_channel[spatial];
                        dgamma[channel] += upstream * normalized;
                        dbeta[channel] += upstream;
                    }
                }
            }
        }
    }
    return 0;
}

}  // extern "C"
