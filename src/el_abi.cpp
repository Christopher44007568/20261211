#include "el/c_api.h"

#include "el/empirical_likelihood.hpp"

#include <cstring>
#include <string>

namespace {

void copy_message(char* destination, std::size_t capacity, const std::string& message) {
    if (capacity == 0) {
        return;
    }
    const std::size_t length = std::min(message.size(), capacity - 1);
    std::memcpy(destination, message.data(), length);
    destination[length] = '\0';
}

} // namespace

extern "C" void el_options_default(ElOptionsC* options) {
    if (options == nullptr) {
        return;
    }
    std::memset(options, 0, sizeof(*options));
    options->confidence = 0.95;
    options->max_lambda_iterations = 200;
    options->max_endpoint_iterations = 80;
    options->lambda_residual_tolerance = 1.0e-15;
    options->endpoint_tolerance = 1.0e-16;
    options->flags = 0;
    options->reserved = 0;
}

extern "C" int el_estimate_c(const double* values,
                             uint64_t count,
                             const double* weights,
                             const uint8_t* observed,
                             const ElOptionsC* options,
                             ElResultC* result) {
    if (result == nullptr) {
        return -1;
    }
    std::memset(result, 0, sizeof(*result));

    ElOptionsC default_options;
    el_options_default(&default_options);
    const ElOptionsC& chosen = (options == nullptr) ? default_options : *options;

    el::Options cpp_options;
    cpp_options.confidence = (chosen.confidence > 0.0 && chosen.confidence < 1.0)
        ? chosen.confidence : 0.95;
    cpp_options.max_lambda_iterations = chosen.max_lambda_iterations > 0
        ? chosen.max_lambda_iterations : 200;
    cpp_options.max_endpoint_iterations = chosen.max_endpoint_iterations > 0
        ? chosen.max_endpoint_iterations : 80;
    cpp_options.lambda_residual_tolerance =
        chosen.lambda_residual_tolerance > 0.0
            ? chosen.lambda_residual_tolerance : 1.0e-15;
    cpp_options.endpoint_tolerance =
        chosen.endpoint_tolerance > 0.0 ? chosen.endpoint_tolerance : 1.0e-16;

    const el::Result core = el::estimate(
        values,
        static_cast<std::size_t>(count),
        weights,
        observed,
        cpp_options);

    result->status = static_cast<int32_t>(core.status);
    result->converged = core.converged ? 1 : 0;
    result->degenerate = core.degenerate ? 1 : 0;
    result->reserved = 0;
    result->confidence = core.confidence;
    result->critical_value = core.critical_value;
    result->center = core.center;
    result->lower = core.lower;
    result->upper = core.upper;
    result->lambda_lower = core.lambda_lower;
    result->lambda_upper = core.lambda_upper;
    result->statistic_lower = core.statistic_lower;
    result->statistic_upper = core.statistic_upper;
    result->residual_lower = core.residual_lower;
    result->residual_upper = core.residual_upper;
    result->input_count = static_cast<uint64_t>(core.input_count);
    result->valid_count = static_cast<uint64_t>(core.valid_count);
    result->missing_count = static_cast<uint64_t>(core.missing_count);
    result->zero_weight_count = static_cast<uint64_t>(core.zero_weight_count);
    result->lambda_iterations_lower = core.lambda_iterations_lower;
    result->lambda_iterations_upper = core.lambda_iterations_upper;
    result->endpoint_iterations_lower = core.endpoint_iterations_lower;
    result->endpoint_iterations_upper = core.endpoint_iterations_upper;
    copy_message(result->message, sizeof(result->message), core.message);
    return core.converged ? 0 : static_cast<int>(core.status) + 100;
}

extern "C" const char* el_status_name_c(int status) {
    return el::status_name(static_cast<el::Status>(status));
}

extern "C" const char* el_version(void) {
    return "1.0.0";
}
