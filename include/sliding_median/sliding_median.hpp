#ifndef SLIDING_MEDIAN_HPP
#define SLIDING_MEDIAN_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace sliding_median {

// Non-finite handling is explicit because IEEE NaN has no natural numeric
// order. CanonicalOrder gives every NaN the same highest order key while
// preserving the ordinary order of finite values and signed infinities.
enum class NaNPolicy {
    CanonicalOrder,
    PropagateNaN,
};

inline std::uint64_t order_key(double value) {
    if (std::isnan(value)) {
        return std::numeric_limits<std::uint64_t>::max();
    }

    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    constexpr std::uint64_t sign_bit = 1ULL << 63;
    if ((bits & sign_bit) != 0) {
        // Negative values run from -infinity toward -0.  Complementing the
        // bit pattern turns that decreasing bit order into increasing keys.
        return ~bits;
    }
    // Place nonnegative values after all negative keys.
    return bits | sign_bit;
}

struct OrderLess {
    bool operator()(double left, double right) const {
        return order_key(left) < order_key(right);
    }
};

inline double quiet_nan() {
    return std::numeric_limits<double>::quiet_NaN();
}

// The input vector must already be sorted with OrderLess.  For an even count
// the result is the ordinary IEEE mean of the two exact middle values.
inline double median_of_sorted(const std::vector<double>& sorted,
                               NaNPolicy nan_policy,
                               std::size_t nan_count) {
    const std::size_t count = sorted.size();
    if (count == 0) {
        return quiet_nan();
    }

    if (nan_policy == NaNPolicy::PropagateNaN && nan_count != 0) {
        return quiet_nan();
    }

    if ((count & 1U) != 0) {
        const double value = sorted[count / 2];
        return std::isnan(value) ? quiet_nan() : value;
    }

    const double left = sorted[count / 2 - 1];
    const double right = sorted[count / 2];
    const double value = (left + right) * 0.5;
    return std::isnan(value) ? quiet_nan() : value;
}

inline std::optional<double> median_of_range(const double* values,
                                             std::size_t count,
                                             NaNPolicy nan_policy = NaNPolicy::CanonicalOrder) {
    if (count == 0) {
        return std::nullopt;
    }

    std::vector<double> sorted(values, values + count);
    std::sort(sorted.begin(), sorted.end(), OrderLess{});

    std::size_t nan_count = 0;
    for (double value : sorted) {
        if (std::isnan(value)) {
            ++nan_count;
        }
    }

    return median_of_sorted(sorted, nan_policy, nan_count);
}

inline std::optional<double> median_of_range(const std::vector<double>& values,
                                             NaNPolicy nan_policy = NaNPolicy::CanonicalOrder) {
    return median_of_range(values.data(), values.size(), nan_policy);
}

inline void erase_one_ordered(std::vector<double>& ordered, double outgoing) {
    auto position = std::lower_bound(ordered.begin(), ordered.end(), outgoing, OrderLess{});
    if (position == ordered.end() || order_key(*position) != order_key(outgoing)) {
        throw std::runtime_error("sliding median internal error: outgoing value is absent");
    }
    ordered.erase(position);
}

inline void insert_ordered(std::vector<double>& ordered, double incoming) {
    auto position = std::lower_bound(ordered.begin(), ordered.end(), incoming, OrderLess{});
    ordered.insert(position, incoming);
}

// Fixed-length complete-window scanner.  It owns one contiguous ordered copy
// of the active window and uses the caller's sequence only to identify the
// value leaving at each slide.
class FixedWindowScanner {
public:
    FixedWindowScanner(std::size_t window,
                       NaNPolicy nan_policy = NaNPolicy::CanonicalOrder)
        : window_(window), nan_policy_(nan_policy) {
        if (window_ == 0) {
            throw std::invalid_argument("fixed window must be positive; use RollingMedian for zero-length ranges");
        }
        ordered_.reserve(window_);
    }

    void initialize(const double* values) {
        ordered_.assign(values, values + window_);
        std::sort(ordered_.begin(), ordered_.end(), OrderLess{});
        nan_count_ = 0;
        for (double value : ordered_) {
            if (std::isnan(value)) {
                ++nan_count_;
            }
        }
    }

    std::optional<double> current_median() const {
        return median_of_sorted(ordered_, nan_policy_, nan_count_);
    }

    void advance(double outgoing, double incoming) {
        if (std::isnan(outgoing)) {
            --nan_count_;
        }
        erase_one_ordered(ordered_, outgoing);
        insert_ordered(ordered_, incoming);
        if (std::isnan(incoming)) {
            ++nan_count_;
        }
    }

    std::size_t window_payload_bytes() const {
        return window_ * sizeof(double);
    }

    std::size_t ordered_buffer_bytes() const {
        return ordered_.capacity() * sizeof(double);
    }

    double memory_ratio() const {
        return static_cast<double>(ordered_buffer_bytes()) /
               static_cast<double>(window_payload_bytes());
    }

private:
    std::size_t window_;
    NaNPolicy nan_policy_;
    std::vector<double> ordered_;
    std::size_t nan_count_ = 0;
};

// Returns one median for every complete W-length range.  For count < W the
// result is empty because no complete fixed window exists.
inline std::vector<std::optional<double>> fixed_window_medians(
        const double* values,
        std::size_t count,
        std::size_t window,
        NaNPolicy nan_policy = NaNPolicy::CanonicalOrder) {
    if (window == 0) {
        throw std::invalid_argument("fixed window must be positive; use rolling_medians for zero-length ranges");
    }
    if (count < window) {
        return {};
    }

    FixedWindowScanner scanner(window, nan_policy);
    scanner.initialize(values);

    std::vector<std::optional<double>> results;
    results.reserve(count - window + 1);
    results.push_back(scanner.current_median());

    for (std::size_t i = window; i < count; ++i) {
        scanner.advance(values[i - window], values[i]);
        results.push_back(scanner.current_median());
    }

    return results;
}

inline std::vector<std::optional<double>> fixed_window_medians(
        const std::vector<double>& values,
        std::size_t window,
        NaNPolicy nan_policy = NaNPolicy::CanonicalOrder) {
    return fixed_window_medians(values.data(), values.size(), window, nan_policy);
}

// Stateful stream window.  After each push its active range is the most recent
// min(number_of_values_seen, window) items.  A zero window remains empty.
class RollingMedian {
public:
    RollingMedian(std::size_t window,
                  NaNPolicy nan_policy = NaNPolicy::CanonicalOrder)
        : window_(window), nan_policy_(nan_policy) {
        ordered_.reserve(window_ == 0 ? 1 : window_);
        ring_.reserve(window_);
    }

    void push(double value) {
        if (window_ == 0) {
            return;
        }

        if (active_count_ < window_) {
            ring_.push_back(value);
            insert_ordered(ordered_, value);
            if (std::isnan(value)) {
                ++nan_count_;
            }
            ++active_count_;
            return;
        }

        const double outgoing = ring_[head_];
        if (std::isnan(outgoing)) {
            --nan_count_;
        }
        erase_one_ordered(ordered_, outgoing);

        ring_[head_] = value;
        insert_ordered(ordered_, value);
        if (std::isnan(value)) {
            ++nan_count_;
        }

        head_ = (head_ + 1) % window_;
    }

    std::optional<double> median() const {
        if (active_count_ == 0) {
            return std::nullopt;
        }
        return median_of_sorted(ordered_, nan_policy_, nan_count_);
    }

    std::size_t size() const {
        return active_count_;
    }

    std::size_t window() const {
        return window_;
    }

    void reset() {
        ring_.clear();
        ordered_.clear();
        head_ = 0;
        active_count_ = 0;
        nan_count_ = 0;
    }

private:
    std::size_t window_;
    NaNPolicy nan_policy_;
    std::vector<double> ring_;
    std::vector<double> ordered_;
    std::size_t head_ = 0;
    std::size_t active_count_ = 0;
    std::size_t nan_count_ = 0;
};

// One result per input position.  Early positions use the available prefix;
// after W values each result is the exact last-W range.
inline std::vector<std::optional<double>> rolling_medians(
        const double* values,
        std::size_t count,
        std::size_t window,
        NaNPolicy nan_policy = NaNPolicy::CanonicalOrder) {
    RollingMedian tracker(window, nan_policy);
    std::vector<std::optional<double>> results;
    results.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        tracker.push(values[i]);
        results.push_back(tracker.median());
    }
    return results;
}

inline std::vector<std::optional<double>> rolling_medians(
        const std::vector<double>& values,
        std::size_t window,
        NaNPolicy nan_policy = NaNPolicy::CanonicalOrder) {
    return rolling_medians(values.data(), values.size(), window, nan_policy);
}

}  // namespace sliding_median

#endif
