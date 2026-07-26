#include <cuda_runtime_api.h>
#include <cudss.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

#define CUDA_CHECK(call)                                                         \
  do {                                                                           \
    const cudaError_t error = (call);                                            \
    if (error != cudaSuccess) {                                                  \
      std::fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(error)); \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (false)

#define CUDSS_CHECK(call)                                                                        \
  do {                                                                                           \
    const cudssStatus_t status = (call);                                                         \
    if (status != CUDSS_STATUS_SUCCESS) {                                                        \
      std::fprintf(stderr, "%s failed with cuDSS status %d\n", #call, static_cast<int>(status)); \
      std::exit(EXIT_FAILURE);                                                                   \
    }                                                                                            \
  } while (false)

template <typename T>
struct Result {
  double max_error = 0.0;
  int worst_batch = 0;
  int matrix_size = 0;
};

template <typename T>
Result<T> solve(int batch_size) {
  // A fixed block-sparse matrix [H A'; A -D]. H and D are positive
  // diagonal, so the matrix is symmetric quasi-definite.
  constexpr int block_count = 2;
  constexpr int column_block_size = 2;
  constexpr int auxiliary_block_size = 1;
  constexpr int rows_per_block = 3;
  constexpr int leading_size =
      (block_count + 1) * column_block_size + block_count * auxiliary_block_size;
  constexpr int trailing_size = block_count * rows_per_block;
  constexpr int n = leading_size + trailing_size;
  std::vector<int> row_offsets(n + 1);
  std::vector<int> column_indices;
  std::vector<T> matrix_values;
  for (int row = 0; row < leading_size; ++row) {
    column_indices.push_back(row);
    const bool is_auxiliary = row >= (block_count + 1) * column_block_size;
    const bool is_first_block = row < column_block_size;
    matrix_values.push_back(is_auxiliary ? T(0.111) : is_first_block ? T(1.1) : T(1.101));
    row_offsets[row + 1] = static_cast<int>(column_indices.size());
  }
  for (int block = 0; block < block_count; ++block) {
    for (int component = 0; component < rows_per_block; ++component) {
      const int row = leading_size + block * rows_per_block + component;
      column_indices.push_back(block * column_block_size + component);
      matrix_values.push_back(T(-1));
      if (component < auxiliary_block_size) {
        column_indices.push_back(block * column_block_size + component + auxiliary_block_size);
        matrix_values.push_back(T(-0.1));
      }
      column_indices.push_back((block + 1) * column_block_size + component);
      matrix_values.push_back(T(1));
      column_indices.push_back((block_count + 1) * column_block_size +
                               block * auxiliary_block_size + component % auxiliary_block_size);
      matrix_values.push_back(component < auxiliary_block_size ? T(-0.005) : T(-0.1));
      column_indices.push_back(row);
      matrix_values.push_back(T(-1));
      row_offsets[row + 1] = static_cast<int>(column_indices.size());
    }
  }
  const int nnz = static_cast<int>(column_indices.size());
  std::vector<T> a_values(static_cast<size_t>(batch_size) * nnz);
  std::vector<T> expected(static_cast<size_t>(batch_size) * n);
  std::vector<T> rhs(static_cast<size_t>(batch_size) * n);
  std::vector<T> solution(static_cast<size_t>(batch_size) * n);

  for (int batch = 0; batch < batch_size; ++batch) {
    T* values = a_values.data() + static_cast<size_t>(batch) * nnz;
    T* x = expected.data() + static_cast<size_t>(batch) * n;
    T* b = rhs.data() + static_cast<size_t>(batch) * n;
    std::copy(matrix_values.begin(), matrix_values.end(), values);
    for (int row = 0; row < n; ++row) {
      x[row] = batch % 2 == 0 ? T(1.0 + 0.0001 * row) : T(0);
      b[row] = T(0);
    }
    for (int row = 0; row < n; ++row) {
      for (int position = row_offsets[row]; position < row_offsets[row + 1]; ++position) {
        const int column = column_indices[position];
        b[row] += values[position] * x[column];
        if (column != row) {
          b[column] += values[position] * x[row];
        }
      }
    }
  }

  int *d_offsets = nullptr, *d_columns = nullptr;
  T *d_values = nullptr, *d_rhs = nullptr, *d_solution = nullptr;
  CUDA_CHECK(cudaMalloc(&d_offsets, row_offsets.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_columns, column_indices.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_values, a_values.size() * sizeof(T)));
  CUDA_CHECK(cudaMalloc(&d_rhs, rhs.size() * sizeof(T)));
  CUDA_CHECK(cudaMalloc(&d_solution, solution.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(d_offsets, row_offsets.data(), row_offsets.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_columns, column_indices.data(), column_indices.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(d_values, a_values.data(), a_values.size() * sizeof(T), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rhs, rhs.data(), rhs.size() * sizeof(T), cudaMemcpyHostToDevice));

  constexpr cudssDataType_t value_type = std::is_same_v<T, float> ? CUDSS_R_32F : CUDSS_R_64F;

  cudssHandle_t handle;
  cudssConfig_t config;
  cudssData_t data;
  cudssMatrix_t A, b, x;
  CUDSS_CHECK(cudssCreate(&handle));
  CUDSS_CHECK(cudssConfigCreate(&config));
  CUDSS_CHECK(cudssDataCreate(handle, &data));
  CUDSS_CHECK(cudssMatrixCreateCsr(&A, n, n, nnz, d_offsets, nullptr, d_columns, nullptr,
                                   CUDSS_R_32I, CUDSS_R_32I, value_type, CUDSS_MTYPE_SYMMETRIC,
                                   CUDSS_MVIEW_LOWER, CUDSS_BASE_ZERO));
  CUDSS_CHECK(cudssMatrixCreateDn(&b, n, 1, n, nullptr, value_type, CUDSS_LAYOUT_COL_MAJOR));
  CUDSS_CHECK(cudssMatrixCreateDn(&x, n, 1, n, nullptr, value_type, CUDSS_LAYOUT_COL_MAJOR));
  CUDSS_CHECK(cudssConfigSet(config, CUDSS_CONFIG_UBATCH_SIZE, &batch_size, sizeof(batch_size)));
  std::vector<int> batch_mask(batch_size, 1);
  CUDSS_CHECK(cudssDataSet(handle, data, CUDSS_DATA_UBATCH_MASK, batch_mask.data(),
                           batch_mask.size() * sizeof(int)));

  CUDSS_CHECK(cudssExecute(handle, CUDSS_PHASE_ANALYSIS, config, data, A, x, b));
  CUDSS_CHECK(cudssMatrixSetCsrPointers(A, d_offsets, nullptr, d_columns, d_values));
  CUDSS_CHECK(cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, config, data, A, x, b));
  CUDSS_CHECK(cudssMatrixSetValues(b, d_rhs));
  CUDSS_CHECK(cudssMatrixSetValues(x, d_solution));
  CUDSS_CHECK(cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, x, b));
  for (int batch = 0; batch < batch_size; ++batch) {
    batch_mask[batch] = batch % 2 == 0;
  }
  batch_mask.back() = 1;
  CUDSS_CHECK(cudssDataSet(handle, data, CUDSS_DATA_UBATCH_MASK, batch_mask.data(),
                           batch_mask.size() * sizeof(int)));
  CUDSS_CHECK(cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, x, b));
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(
      cudaMemcpy(solution.data(), d_solution, solution.size() * sizeof(T), cudaMemcpyDeviceToHost));

  CUDSS_CHECK(cudssMatrixDestroy(x));
  CUDSS_CHECK(cudssMatrixDestroy(b));
  CUDSS_CHECK(cudssMatrixDestroy(A));
  CUDSS_CHECK(cudssDataDestroy(handle, data));
  CUDSS_CHECK(cudssConfigDestroy(config));
  CUDSS_CHECK(cudssDestroy(handle));
  CUDA_CHECK(cudaFree(d_solution));
  CUDA_CHECK(cudaFree(d_rhs));
  CUDA_CHECK(cudaFree(d_values));
  CUDA_CHECK(cudaFree(d_columns));
  CUDA_CHECK(cudaFree(d_offsets));

  Result<T> result;
  result.matrix_size = n;
  for (int batch = 0; batch < batch_size; ++batch) {
    if (batch_mask[batch] == 0) {
      continue;
    }
    double error = 0.0;
    for (int row = 0; row < n; ++row) {
      const size_t i = static_cast<size_t>(batch) * n + row;
      if (!std::isfinite(static_cast<double>(solution[i]))) {
        error = INFINITY;
      } else {
        error = std::max(
            error, std::abs(static_cast<double>(solution[i]) - static_cast<double>(expected[i])));
      }
    }
    if (error > result.max_error) {
      result.max_error = error;
      result.worst_batch = batch;
    }
  }
  return result;
}

int main(int argc, char** argv) {
  const int batch_size = argc >= 2 ? std::atoi(argv[1]) : 512;
  if (batch_size < 1) {
    std::fprintf(stderr, "usage: %s [batch size]\n", argv[0]);
    return EXIT_FAILURE;
  }

  const auto f64 = solve<double>(batch_size);
  const auto f32 = solve<float>(batch_size);
  std::printf("uniform batch size: %d, matrix size: %d\n", batch_size, f64.matrix_size);
  std::printf("f64 max |x - x_expected|: %.9e (batch %d)\n", f64.max_error, f64.worst_batch);
  std::printf("f32 max |x - x_expected|: %.9e (batch %d)\n", f32.max_error, f32.worst_batch);

  const double f64_tolerance = 1e-12;
  const double f32_tolerance = 1e-4;
  const bool f64_ok = f64.max_error < f64_tolerance;
  const bool f32_ok = f32.max_error < f32_tolerance;
  std::printf("f64: %s\n", f64_ok ? "PASS" : "FAIL");
  std::printf("f32: %s\n", f32_ok ? "PASS" : "FAIL");

  return f64_ok && !f32_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
