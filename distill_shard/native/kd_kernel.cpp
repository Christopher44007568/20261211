// Fused float64 distillation step for the two-layer student MLP.
//
// The kernel implements exactly the same temperature-scaled KL objective as
// distill_shard.numeric.  It is deliberately dependency-free and uses the C++
// standard library threading facilities so the shared object can be built with
// either the system compiler or the portable GCC toolchain on this host.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

namespace {

template <class Function>
void parallel_for(int begin, int end, int requested_threads, Function function) {
    if (end <= begin) {
        return;
    }

    int count = end - begin;
    int hardware = static_cast<int>(std::thread::hardware_concurrency());
    if (hardware <= 0) {
        hardware = 4;
    }
    int workers = requested_threads > 0 ? std::min(requested_threads, hardware) : hardware;
    workers = std::min(workers, count);

    if (workers <= 1 || count < workers * 2) {
        for (int index = begin; index < end; ++index) {
            function(index);
        }
        return;
    }

    int chunk = (count + workers - 1) / workers;
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(workers - 1));

    for (int worker = 1; worker < workers; ++worker) {
        int start = begin + worker * chunk;
        int stop = std::min(end, start + chunk);
        pool.emplace_back([function, start, stop]() {
            for (int index = start; index < stop; ++index) {
                function(index);
            }
        });
    }

    int first_stop = std::min(end, begin + chunk);
    for (int index = begin; index < first_stop; ++index) {
        function(index);
    }
    for (std::thread& thread : pool) {
        thread.join();
    }
}

template <class Function>
double parallel_sum(int count, int requested_threads, Function function) {
    if (count <= 0) {
        return 0.0;
    }

    int hardware = static_cast<int>(std::thread::hardware_concurrency());
    if (hardware <= 0) {
        hardware = 4;
    }
    int workers = requested_threads > 0 ? std::min(requested_threads, hardware) : hardware;
    workers = std::min(workers, count);
    int chunk = (count + workers - 1) / workers;

    std::vector<double> partial(workers, 0.0);
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(workers - 1));

    for (int worker = 0; worker < workers; ++worker) {
        int start = worker * chunk;
        int stop = std::min(count, start + chunk);
        if (worker == 0) {
            double sum = 0.0;
            for (int index = start; index < stop; ++index) {
                sum += function(index);
            }
            partial[0] = sum;
        } else {
            pool.emplace_back([&partial, function, worker, start, stop]() {
                double sum = 0.0;
                for (int index = start; index < stop; ++index) {
                    sum += function(index);
                }
                partial[worker] = sum;
            });
        }
    }

    for (std::thread& thread : pool) {
        thread.join();
    }

    double total = 0.0;
    for (double value : partial) {
        total += value;
    }
    return total;
}

// Softmax(z / temperature) evaluated by centering z before division.  This
// avoids overflow for very small temperatures and preserves zero probabilities
// for teacher columns expanded as negative infinity.
double stable_softmax_log(
    const double* logits,
    int classes,
    double temperature,
    double* probabilities,
    double* log_probabilities,
    std::vector<double>& scaled
) {
    double maximum = logits[0];
    for (int c = 1; c < classes; ++c) {
        maximum = std::max(maximum, logits[c]);
    }

    double exponential_sum = 0.0;
    for (int c = 0; c < classes; ++c) {
        scaled[c] = (logits[c] - maximum) / temperature;
        double value = std::exp(scaled[c]);
        probabilities[c] = value;
        exponential_sum += value;
    }

    double log_sum = std::log(exponential_sum);
    for (int c = 0; c < classes; ++c) {
        probabilities[c] /= exponential_sum;
        log_probabilities[c] = scaled[c] - log_sum;
    }
    return log_sum;
}

}  // namespace

extern "C" {

const char* kd_kernel_version(void) {
    return "distill-shard-kd-kernel-1";
}

int kd_step(
    const double* x,
    const double* w1,
    const double* b1,
    const double* w2,
    const double* b2,
    const double* teacher_logits,
    int samples,
    int input_dim,
    int hidden_dim,
    int class_count,
    double temperature,
    double* student_logits_out,
    double* teacher_probs_out,
    double* student_probs_out,
    double* loss_out,
    double* grad_w1,
    double* grad_b1,
    double* grad_w2,
    double* grad_b2,
    int thread_count
) {
    if (samples <= 0 || input_dim <= 0 || hidden_dim <= 0 || class_count <= 0) {
        return 2;
    }
    if (!std::isfinite(temperature) || temperature <= 0.0) {
        return 3;
    }
    if (x == nullptr || w1 == nullptr || b1 == nullptr || w2 == nullptr ||
        b2 == nullptr || teacher_logits == nullptr || loss_out == nullptr ||
        grad_w1 == nullptr || grad_b1 == nullptr || grad_w2 == nullptr ||
        grad_b2 == nullptr) {
        return 4;
    }

    const std::size_t n_h = static_cast<std::size_t>(samples) * hidden_dim;
    const std::size_t n_c = static_cast<std::size_t>(samples) * class_count;
    const std::size_t d_h = static_cast<std::size_t>(input_dim) * hidden_dim;
    const std::size_t h_c = static_cast<std::size_t>(hidden_dim) * class_count;

    std::vector<double> z1(n_h);
    std::vector<double> activations(n_h);
    std::vector<double> d_logits(n_c);
    std::vector<double> d_activations(n_h);
    std::vector<double> student_logits_storage;
    std::vector<double> teacher_probs_storage;
    std::vector<double> student_probs_storage;

    double* student_logits = student_logits_out;
    if (student_logits == nullptr) {
        student_logits_storage.resize(n_c);
        student_logits = student_logits_storage.data();
    }
    double* teacher_probs = teacher_probs_out;
    if (teacher_probs == nullptr) {
        teacher_probs_storage.resize(n_c);
        teacher_probs = teacher_probs_storage.data();
    }
    double* student_probs = student_probs_out;
    if (student_probs == nullptr) {
        student_probs_storage.resize(n_c);
        student_probs = student_probs_storage.data();
    }

    parallel_for(0, samples, thread_count, [&](int n) {
        double* z1_row = z1.data() + static_cast<std::size_t>(n) * hidden_dim;
        const double* x_row = x + static_cast<std::size_t>(n) * input_dim;
        std::memcpy(z1_row, b1, static_cast<std::size_t>(hidden_dim) * sizeof(double));

        for (int d = 0; d < input_dim; ++d) {
            double x_value = x_row[d];
            const double* w1_row = w1 + static_cast<std::size_t>(d) * hidden_dim;
            for (int h = 0; h < hidden_dim; ++h) {
                z1_row[h] += x_value * w1_row[h];
            }
        }

        double* activation_row = activations.data() + static_cast<std::size_t>(n) * hidden_dim;
        for (int h = 0; h < hidden_dim; ++h) {
            activation_row[h] = z1_row[h] > 0.0 ? z1_row[h] : 0.0;
        }

        double* z2_row = student_logits + static_cast<std::size_t>(n) * class_count;
        const double* activation_row_view = activation_row;
        std::memcpy(z2_row, b2, static_cast<std::size_t>(class_count) * sizeof(double));
        for (int h = 0; h < hidden_dim; ++h) {
            double activation_value = activation_row_view[h];
            const double* w2_row = w2 + static_cast<std::size_t>(h) * class_count;
            for (int c = 0; c < class_count; ++c) {
                z2_row[c] += activation_value * w2_row[c];
            }
        }
    });

    const double temperature_squared = temperature * temperature;
    double loss_sum = parallel_sum(samples, thread_count, [&](int n) {
        const double* zs = student_logits + static_cast<std::size_t>(n) * class_count;
        const double* zt = teacher_logits + static_cast<std::size_t>(n) * class_count;
        double* ps = student_probs + static_cast<std::size_t>(n) * class_count;
        double* pt = teacher_probs + static_cast<std::size_t>(n) * class_count;
        double* dz = d_logits.data() + static_cast<std::size_t>(n) * class_count;

        std::vector<double> scaled_student(class_count);
        std::vector<double> scaled_teacher(class_count);
        std::vector<double> log_student(class_count);
        std::vector<double> log_teacher(class_count);

        stable_softmax_log(zs, class_count, temperature, ps, log_student.data(), scaled_student);
        stable_softmax_log(zt, class_count, temperature, pt, log_teacher.data(), scaled_teacher);

        double row_kl = 0.0;
        for (int c = 0; c < class_count; ++c) {
            if (pt[c] > 0.0) {
                row_kl += pt[c] * (log_teacher[c] - log_student[c]);
            }
            dz[c] = temperature * (ps[c] - pt[c]) / static_cast<double>(samples);
        }
        return row_kl;
    });
    *loss_out = temperature_squared * loss_sum / static_cast<double>(samples);

    std::fill(grad_w2, grad_w2 + h_c, 0.0);
    parallel_for(0, hidden_dim, thread_count, [&](int h) {
        double* grad_w2_row = grad_w2 + static_cast<std::size_t>(h) * class_count;
        for (int n = 0; n < samples; ++n) {
            double activation_value = activations[static_cast<std::size_t>(n) * hidden_dim + h];
            const double* d_logits_row = d_logits.data() + static_cast<std::size_t>(n) * class_count;
            for (int c = 0; c < class_count; ++c) {
                grad_w2_row[c] += activation_value * d_logits_row[c];
            }
        }
    });

    std::fill(grad_b2, grad_b2 + class_count, 0.0);
    for (int n = 0; n < samples; ++n) {
        const double* d_row = d_logits.data() + static_cast<std::size_t>(n) * class_count;
        for (int c = 0; c < class_count; ++c) {
            grad_b2[c] += d_row[c];
        }
    }

    parallel_for(0, samples, thread_count, [&](int n) {
        const double* d_logits_row = d_logits.data() + static_cast<std::size_t>(n) * class_count;
        const double* z1_row = z1.data() + static_cast<std::size_t>(n) * hidden_dim;
        double* d_activation_row = d_activations.data() + static_cast<std::size_t>(n) * hidden_dim;
        for (int h = 0; h < hidden_dim; ++h) {
            double gradient = 0.0;
            const double* w2_row = w2 + static_cast<std::size_t>(h) * class_count;
            for (int c = 0; c < class_count; ++c) {
                gradient += d_logits_row[c] * w2_row[c];
            }
            d_activation_row[h] = gradient * (z1_row[h] > 0.0 ? 1.0 : 0.0);
        }
    });

    std::fill(grad_w1, grad_w1 + d_h, 0.0);
    parallel_for(0, input_dim, thread_count, [&](int d) {
        double* grad_w1_row = grad_w1 + static_cast<std::size_t>(d) * hidden_dim;
        for (int n = 0; n < samples; ++n) {
            double x_value = x[static_cast<std::size_t>(n) * input_dim + d];
            const double* d_activation_row = d_activations.data() + static_cast<std::size_t>(n) * hidden_dim;
            for (int h = 0; h < hidden_dim; ++h) {
                grad_w1_row[h] += x_value * d_activation_row[h];
            }
        }
    });

    std::fill(grad_b1, grad_b1 + hidden_dim, 0.0);
    for (int n = 0; n < samples; ++n) {
        const double* d_activation_row = d_activations.data() + static_cast<std::size_t>(n) * hidden_dim;
        for (int h = 0; h < hidden_dim; ++h) {
            grad_b1[h] += d_activation_row[h];
        }
    }

    return 0;
}

}  // extern "C"
