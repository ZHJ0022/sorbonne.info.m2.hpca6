#include "question3.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/device_vector.h>

#include <cmath>
#include <limits>
#include <stdexcept>

// GPU reductions defined in src/question2/price_option.cu.
namespace question2 {
extern __global__ void reduce_payoffs_kernel(const double*, double*, std::uint64_t);
extern __global__ void finalize_payoffs_kernel(const double*, double*, std::uint64_t);
}

namespace question3 {
namespace {

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

__global__ void vega_kernel(
    double* contributions, const double* drift, const double* drift_derivative,
    std::uint64_t num_paths, int num_steps, double dt, double initial_rate,
    double decay, double noise_stddev, double noise_stddev_derivative,
    double bond_a, double bond_b, double strike, double log_bond_a_derivative,
    unsigned long long seed) {
    // One thread per path, with the same Philox stream as in Question 2(b).
    const std::uint64_t path_id =
        static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (path_id >= num_paths) return;

    curandStatePhilox4_32_10_t rng;
    curand_init(seed, path_id, 0ULL, &rng);
    double r = initial_rate;
    // u = dr/dsigma, initially zero because the initial rate is fixed.
    double u = 0.0;
    double integral = 0.0;
    double integral_derivative = 0.0;

    for (int k = 0; k < num_steps; ++k) {
        // Use the same Gaussian draw for the rate and its derivative.
        const double G = curand_normal_double(&rng);
        const double r_next = decay * r + drift[k] + noise_stddev * G;
        const double u_next = decay * u + drift_derivative[k] + noise_stddev_derivative * G;
        // Integrate the rate and its derivative by the trapezoidal rule.
        integral += 0.5 * dt * (r + r_next);
        integral_derivative += 0.5 * dt * (u + u_next);
        r = r_next;
        u = u_next;
    }

    // At option expiry, only paths with bond price above the strike contribute.
    const double bond = bond_a * exp(-bond_b * r);
    if (bond <= strike) {
        contributions[path_id] = 0.0;
        return;
    }
    const double bond_derivative = bond * (log_bond_a_derivative - bond_b * u);
    // Product rule: include the derivatives of both the payoff and the discount factor.
    contributions[path_id] = exp(-integral) *
        (bond_derivative - integral_derivative * (bond - strike));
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

    const auto block_count = 1 + (config.num_paths - 1) / threads;
    if (block_count > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Too many CUDA blocks");
    }
    const int blocks = static_cast<int>(block_count);
    const auto shared_bytes = threads * sizeof(double);
    thrust::device_vector<double> drift(coefficients.drift.begin(), coefficients.drift.end());
    thrust::device_vector<double> drift_derivative(derivatives.drift_derivative.begin(),
                                                  derivatives.drift_derivative.end());
    thrust::device_vector<double> contributions(config.num_paths);
    thrust::device_vector<double> partial(blocks);
    thrust::device_vector<double> result(1);

    vega_kernel<<<blocks, threads>>>(
        contributions.data().get(), drift.data().get(), drift_derivative.data().get(),
        config.num_paths, config.num_steps, config.t_max / config.num_steps, initial_rate,
        coefficients.decay, coefficients.noise_stddev, derivatives.noise_stddev_derivative,
        bond_a, bond_b, strike, derivatives.log_bond_a_derivative, config.seed);
    check_cuda(cudaGetLastError());

    // Reuse the two GPU reductions from Question 2(b) to sum the path derivatives.
    question2::reduce_payoffs_kernel<<<blocks, threads, shared_bytes>>>(
        contributions.data().get(), partial.data().get(), config.num_paths);
    check_cuda(cudaGetLastError());
    question2::finalize_payoffs_kernel<<<1, threads, shared_bytes>>>(
        partial.data().get(), result.data().get(), blocks);
    check_cuda(cudaGetLastError());

    double sum;
    check_cuda(cudaMemcpy(&sum, result.data().get(), sizeof(sum), cudaMemcpyDeviceToHost));
    return sum / static_cast<double>(config.num_paths);
}

}  // namespace question3
