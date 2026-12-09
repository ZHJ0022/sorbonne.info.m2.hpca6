#include "question3.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

// GPU reductions defined in src/question2/price_option.cu.
namespace question2 {
extern __global__ void reduce_payoffs_kernel(const double*, double*, std::uint64_t);
extern __global__ void finalize_payoffs_kernel(const double*, double*, std::uint64_t);
}

namespace question3 {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

__global__ void vega_kernel(
    double* contributions,
    const double* drift,
    const double* drift_derivative,
    std::uint64_t num_paths,
    int num_steps,
    double dt,
    double initial_rate,
    double decay,
    double noise_stddev,
    double noise_stddev_derivative,
    double bond_a,
    double bond_b,
    double strike,
    double log_bond_a_derivative,
    unsigned long long seed) {
    // One thread per path, with the same Philox stream as in Question 2(b).
    const std::uint64_t path_id =
        static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (path_id >= num_paths) {
        return;
    }

    curandStatePhilox4_32_10_t rng;
    curand_init(seed, path_id, 0ULL, &rng);

    // Start from a fixed initial rate, so dr/dsigma is initially zero.
    double r = initial_rate;
    double u = 0.0;
    double integral = 0.0;
    double integral_derivative = 0.0;

    // Simulate the short rate and its derivative up to option expiry.
    for (int k = 0; k < num_steps; ++k) {
        const double G = curand_normal_double(&rng);

        // Update the rate and its derivative using the same Gaussian draw.
        const double r_next = decay * r + drift[k] + noise_stddev * G;
        const double u_next =
            decay * u + drift_derivative[k] + noise_stddev_derivative * G;

        // Accumulate both integrals by the trapezoidal rule.
        integral += 0.5 * dt * (r + r_next);
        integral_derivative += 0.5 * dt * (u + u_next);

        r = r_next;
        u = u_next;
    }

    // Compute the bond price at expiry and check whether the option pays off.
    const double bond_price = bond_a * exp(-bond_b * r);
    if (bond_price <= strike) {
        contributions[path_id] = 0.0;
        return;
    }

    // Differentiate the discounted payoff using the product rule.
    const double payoff = bond_price - strike;
    const double discount = exp(-integral);
    const double payoff_derivative = bond_price * (log_bond_a_derivative - bond_b * u);
    contributions[path_id] = discount * (payoff_derivative - integral_derivative * payoff);
}

}  // namespace

double pathwise_vega(const question1::SimulationConfig& config,
                     double initial_rate,
                     const question1::TransitionCoefficients& coefficients,
                     double bond_a, double bond_b, double strike,
                     const VegaCoefficients& derivatives) {
    const int threads = config.threads_per_block;
    if (config.num_paths == 0 || config.num_steps <= 0 ||
        threads <= 0 || threads > 1024 || (threads & (threads - 1)) != 0) {
        throw std::invalid_argument("Invalid simulation or reduction dimensions");
    }
    if (coefficients.drift.size() != static_cast<std::size_t>(config.num_steps) ||
        derivatives.drift_derivative.size() != coefficients.drift.size()) {
        throw std::invalid_argument("Expected one drift and drift derivative per step");
    }

    // Set up the GPU grid and buffer sizes.
    const auto block_count = 1 + (config.num_paths - 1) / threads;
    if (block_count > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Too many CUDA blocks");
    }
    if (config.num_paths > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
        throw std::overflow_error("Path buffer size overflow");
    }

    const int blocks = static_cast<int>(block_count);
    const double dt = config.t_max / config.num_steps;
    const std::size_t drift_bytes = coefficients.drift.size() * sizeof(double);
    const std::size_t path_bytes = static_cast<std::size_t>(config.num_paths) * sizeof(double);
    const std::size_t block_bytes = static_cast<std::size_t>(blocks) * sizeof(double);
    const std::size_t shared_bytes = threads * sizeof(double);

    double* d_drift = nullptr;
    double* d_drift_derivative = nullptr;
    double* d_contributions = nullptr;
    double* d_partial = nullptr;
    double* d_result = nullptr;
    double sum = 0.0;

    try {
        // Allocate GPU buffers.
        check_cuda(cudaMalloc(&d_drift, drift_bytes), "allocate drift");
        check_cuda(cudaMalloc(&d_drift_derivative, drift_bytes), "allocate drift derivative");
        check_cuda(cudaMalloc(&d_contributions, path_bytes), "allocate path contributions");
        check_cuda(cudaMalloc(&d_partial, block_bytes), "allocate block sums");
        check_cuda(cudaMalloc(&d_result, sizeof(sum)), "allocate Vega sum");

        // Copy the drift coefficients and their derivatives to the GPU.
        check_cuda(cudaMemcpy(d_drift, coefficients.drift.data(), drift_bytes, cudaMemcpyHostToDevice),
                   "copy drift to GPU");
        check_cuda(cudaMemcpy(d_drift_derivative, derivatives.drift_derivative.data(),
                              drift_bytes, cudaMemcpyHostToDevice),
                   "copy drift derivative to GPU");

        // Simulate and differentiate one path per thread.
        vega_kernel<<<blocks, threads>>>(
            d_contributions,
            d_drift,
            d_drift_derivative,
            config.num_paths,
            config.num_steps,
            dt,
            initial_rate,
            coefficients.decay,
            coefficients.noise_stddev,
            derivatives.noise_stddev_derivative,
            bond_a,
            bond_b,
            strike,
            derivatives.log_bond_a_derivative,
            config.seed);
        check_cuda(cudaGetLastError(), "launch vega_kernel");
        check_cuda(cudaDeviceSynchronize(), "execute vega_kernel");

        // Sum the path derivatives within each block.
        question2::reduce_payoffs_kernel<<<blocks, threads, shared_bytes>>>(
            d_contributions, d_partial, config.num_paths);
        check_cuda(cudaGetLastError(), "launch reduce_payoffs_kernel");
        check_cuda(cudaDeviceSynchronize(), "execute reduce_payoffs_kernel");

        // Sum the block results on the GPU.
        question2::finalize_payoffs_kernel<<<1, threads, shared_bytes>>>(
            d_partial, d_result, blocks);
        check_cuda(cudaGetLastError(), "launch finalize_payoffs_kernel");
        check_cuda(cudaDeviceSynchronize(), "execute finalize_payoffs_kernel");

        // Copy the final sum back to the CPU.
        check_cuda(cudaMemcpy(&sum, d_result, sizeof(sum), cudaMemcpyDeviceToHost),
                   "copy Vega sum to CPU");
    } catch (...) {
        cudaFree(d_result);
        cudaFree(d_partial);
        cudaFree(d_contributions);
        cudaFree(d_drift_derivative);
        cudaFree(d_drift);
        throw;
    }

    // Free every buffer before checking the first cleanup error.
    const cudaError_t result_status = cudaFree(d_result);
    const cudaError_t partial_status = cudaFree(d_partial);
    const cudaError_t contributions_status = cudaFree(d_contributions);
    const cudaError_t derivative_status = cudaFree(d_drift_derivative);
    const cudaError_t drift_status = cudaFree(d_drift);
    check_cuda(result_status, "free Vega sum");
    check_cuda(partial_status, "free block sums");
    check_cuda(contributions_status, "free path contributions");
    check_cuda(derivative_status, "free drift derivative");
    check_cuda(drift_status, "free drift");

    return sum / static_cast<double>(config.num_paths);
}

}  // namespace question3
