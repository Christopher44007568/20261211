#include "batch_det4.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

bool parse_number(const std::string& token, double& value) {
  char* end = nullptr;
  errno = 0;
  value = std::strtod(token.c_str(), &end);
  return end != token.c_str() && *end == '\0';
}

void print_result(const bd4::Result& result) {
  if (result.status == bd4::Status::non_finite_input) {
    std::cout << "ERR NON_FINITE " << static_cast<unsigned>(result.error_index)
              << '\n';
    return;
  }
  std::cout << "OK " << std::scientific
            << std::setprecision(
                   std::numeric_limits<long double>::max_digits10)
            << result.value << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  bd4::MatrixLayout layout = bd4::MatrixLayout::row_major;
  bd4::Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--column-major") {
      layout = bd4::MatrixLayout::column_major;
    } else if (argument == "--threads" && index + 1 < argc) {
      options.threads = static_cast<std::size_t>(std::stoull(argv[++index]));
    } else {
      std::cerr << "usage: bd4_cli [--column-major] [--threads N]\n";
      return 2;
    }
  }

  std::vector<double> matrices;
  std::string token;
  while (std::cin >> token) {
    double value = 0.0;
    if (!parse_number(token, value)) {
      std::cerr << "invalid numeric token: " << token << '\n';
      return 2;
    }
    matrices.push_back(value);
  }
  if (matrices.size() % 16 != 0) {
    std::cerr << "input must contain a whole number of 4x4 matrices\n";
    return 2;
  }

  bd4::BatchDeterminant engine(options);
  const std::size_t count = matrices.size() / 16;
  std::vector<bd4::Result> results(count);
  engine.process(matrices.data(), count, results.data(), layout);
  for (const bd4::Result& result : results) {
    print_result(result);
  }
  return 0;
}
