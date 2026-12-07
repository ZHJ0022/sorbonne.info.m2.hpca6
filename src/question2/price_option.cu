
#include "question2.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace question2 {

// ============================================================
// 1. Gestion des erreurs CUDA
// ============================================================

static void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(error)
        );
    }
}

// ============================================================
// 2. Kernel principal : simulation Monte-Carlo
// ============================================================

// Un thread CUDA simule une trajectoire complète.
// Il calcule directement le payoff actualisé à l'année 5.

__global__ void price_option_kernel(
    double* payoffs,
    const double* drift,
    std::uint64_t num_paths,
    int num_steps,
    double dt,
    double initial_rate,
    double decay,
    double noise_stddev,
    double bond_a,
    double bond_b,
    double strike,
    unsigned long long seed
) {
    const std::uint64_t path_id =
        static_cast<std::uint64_t>(blockIdx.x) *
        blockDim.x + threadIdx.x;

    if (path_id >= num_paths) {
        return;
    }

    // Initialisation du générateur aléatoire
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, path_id, 0ULL, &rng);

    // État initial de la trajectoire
    double r = initial_rate;
    double integral = 0.0;

    // Simulation jusqu'à l'échéance de l'option
    for (int k = 0; k < num_steps; ++k) {

        // Génération d'une variable normale N(0,1)
        const double G = curand_normal_double(&rng);

        // Évolution du taux de Hull-White
        const double r_next =
            decay * r
            + drift[k]
            + noise_stddev * G;

        // Intégration par la méthode des trapèzes
        integral += 0.5 * dt * (r + r_next);

        // Passage au pas de temps suivant
        r = r_next;
    }

    // Facteur d'actualisation entre 0 et 5
    const double discount = exp(-integral);

    // Prix de l'obligation zéro-coupon P(5,10)
    const double bond_price =
        bond_a * exp(-bond_b * r);

    // Payoff de l'option d'achat
    const double payoff =
        fmax(bond_price - strike, 0.0);

    // Contribution actualisée de cette trajectoire
    payoffs[path_id] = discount * payoff;
}

// ============================================================
// 3. Première réduction : somme par bloc
// ============================================================

extern __global__ void reduce_payoffs_kernel(
    const double* payoffs,
    double* partial_sums,
    std::uint64_t num_paths
) {
    const unsigned int tid = threadIdx.x;

    const std::uint64_t index =
        static_cast<std::uint64_t>(blockIdx.x) *
        blockDim.x + tid;

    extern __shared__ double shared[];

    // Les threads inactifs contribuent zéro
    shared[tid] =
        (index < num_paths) ? payoffs[index] : 0.0;

    __syncthreads();

    // Réduction parallèle dans le bloc
    for (unsigned int stride = blockDim.x / 2;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    // Le thread 0 écrit la somme du bloc
    if (tid == 0) {
        partial_sums[blockIdx.x] = shared[0];
    }
}

// ============================================================
// 4. Réduction finale : somme de tous les blocs
// ============================================================

extern __global__ void finalize_payoffs_kernel(
    const double* partial_sums,
    double* result,
    std::uint64_t num_blocks
) {
    const unsigned int tid = threadIdx.x;

    extern __shared__ double shared[];

    // Chaque thread additionne plusieurs blocs si nécessaire
    double local_sum = 0.0;

    for (std::uint64_t b = tid;
         b < num_blocks;
         b += blockDim.x) {

        local_sum += partial_sums[b];
    }

    shared[tid] = local_sum;

    __syncthreads();

    // Réduction finale dans un seul bloc
    for (unsigned int stride = blockDim.x / 2;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0) {
        result[0] = shared[0];
    }
}

// ============================================================
// 5. Fonction principale : price_option()
// ============================================================

double price_option(
    const question1::SimulationConfig& config,
    double initial_rate,
    const question1::TransitionCoefficients& coefficients,
    double bond_a,
    double bond_b,
    double strike
) {

    // --------------------------------------------------------
    // Validation des paramètres
    // --------------------------------------------------------

    if (config.num_paths == 0 ||
        config.num_steps <= 0 ||
        !std::isfinite(config.t_max) ||
        config.t_max <= 0.0 ||
        config.t_max > 10.0) {

        throw std::invalid_argument(
            "Invalid simulation configuration"
        );
    }

    if (!std::isfinite(initial_rate) ||
        !std::isfinite(bond_a) ||
        bond_a <= 0.0 ||
        !std::isfinite(bond_b) ||
        bond_b < 0.0 ||
        !std::isfinite(strike) ||
        strike < 0.0) {

        throw std::invalid_argument(
            "Invalid option parameters"
        );
    }

    if (!std::isfinite(coefficients.decay) ||
        !std::isfinite(coefficients.noise_stddev) ||
        coefficients.noise_stddev < 0.0 ||
        coefficients.drift.size() !=
            static_cast<std::size_t>(config.num_steps)) {

        throw std::invalid_argument(
            "Invalid transition coefficients"
        );
    }

    for (double value : coefficients.drift) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Non-finite drift coefficient"
            );
        }
    }

    const int threads = config.threads_per_block;

    if (threads <= 0 ||
        threads > 1024 ||
        (threads & (threads - 1)) != 0) {

        throw std::invalid_argument(
            "threads_per_block must be a power of two <= 1024"
        );
    }

    // --------------------------------------------------------
    // Dimensions de la grille CUDA
    // --------------------------------------------------------

    const std::uint64_t num_blocks =
        (config.num_paths - 1) / threads + 1;

    const double dt =
        config.t_max / config.num_steps;

    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");

    cudaDeviceProp properties;

    check_cuda(
        cudaGetDeviceProperties(&properties, device),
        "cudaGetDeviceProperties"
    );

    if (threads > properties.maxThreadsPerBlock ||
        threads * sizeof(double) >
            properties.sharedMemPerBlock ||
        num_blocks >
            static_cast<std::uint64_t>(
                properties.maxGridSize[0]
            )) {

        throw std::invalid_argument(
            "Unsupported CUDA grid or block configuration"
        );
    }

    // --------------------------------------------------------
    // Vérification des tailles mémoire
    // --------------------------------------------------------

    if (config.num_paths >
        std::numeric_limits<std::size_t>::max() /
        sizeof(double)) {

        throw std::overflow_error(
            "Payoff allocation size overflow"
        );
    }

    if (num_blocks >
        std::numeric_limits<std::size_t>::max() /
        sizeof(double)) {

        throw std::overflow_error(
            "Partial sum allocation size overflow"
        );
    }

    const std::size_t payoff_bytes =
        static_cast<std::size_t>(config.num_paths) *
        sizeof(double);

    const std::size_t partial_bytes =
        static_cast<std::size_t>(num_blocks) *
        sizeof(double);

    const std::size_t drift_bytes =
        static_cast<std::size_t>(config.num_steps) *
        sizeof(double);

    // --------------------------------------------------------
    // Allocation mémoire GPU
    // --------------------------------------------------------

    double* d_drift = nullptr;
    double* d_payoffs = nullptr;
    double* d_partial_sums = nullptr;
    double* d_result = nullptr;

    try {

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&d_drift),
                drift_bytes
            ),
            "cudaMalloc drift"
        );

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&d_payoffs),
                payoff_bytes
            ),
            "cudaMalloc payoffs"
        );

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&d_partial_sums),
                partial_bytes
            ),
            "cudaMalloc partial sums"
        );

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&d_result),
                sizeof(double)
            ),
            "cudaMalloc result"
        );

        // ----------------------------------------------------
        // Transfert des coefficients CPU vers GPU
        // ----------------------------------------------------

        check_cuda(
            cudaMemcpy(
                d_drift,
                coefficients.drift.data(),
                drift_bytes,
                cudaMemcpyHostToDevice
            ),
            "cudaMemcpy drift"
        );

        // ----------------------------------------------------
        // Lancement du kernel Monte-Carlo
        // ----------------------------------------------------

        price_option_kernel<<<
            static_cast<unsigned int>(num_blocks),
            threads
        >>>(
            d_payoffs,
            d_drift,
            config.num_paths,
            config.num_steps,
            dt,
            initial_rate,
            coefficients.decay,
            coefficients.noise_stddev,
            bond_a,
            bond_b,
            strike,
            config.seed
        );

        check_cuda(
            cudaGetLastError(),
            "price_option_kernel"
        );

        check_cuda(
            cudaDeviceSynchronize(),
            "simulation synchronization"
        );

        // ----------------------------------------------------
        // Première réduction : somme par bloc
        // ----------------------------------------------------

        reduce_payoffs_kernel<<<
            static_cast<unsigned int>(num_blocks),
            threads,
            threads * sizeof(double)
        >>>(
            d_payoffs,
            d_partial_sums,
            config.num_paths
        );

        check_cuda(
            cudaGetLastError(),
            "reduce_payoffs_kernel"
        );

        check_cuda(
            cudaDeviceSynchronize(),
            "first reduction synchronization"
        );

        // ----------------------------------------------------
        // Réduction finale sur GPU
        // ----------------------------------------------------

        finalize_payoffs_kernel<<<
            1,
            threads,
            threads * sizeof(double)
        >>>(
            d_partial_sums,
            d_result,
            num_blocks
        );

        check_cuda(
            cudaGetLastError(),
            "finalize_payoffs_kernel"
        );

        check_cuda(
            cudaDeviceSynchronize(),
            "final reduction synchronization"
        );

        // ----------------------------------------------------
        // Récupération du résultat sur CPU
        // ----------------------------------------------------

        double result = 0.0;

        check_cuda(
            cudaMemcpy(
                &result,
                d_result,
                sizeof(double),
                cudaMemcpyDeviceToHost
            ),
            "cudaMemcpy result"
        );

        // ----------------------------------------------------
        // Libération de la mémoire GPU
        // ----------------------------------------------------

        check_cuda(cudaFree(d_drift), "cudaFree drift");
        d_drift = nullptr;

        check_cuda(cudaFree(d_payoffs), "cudaFree payoffs");
        d_payoffs = nullptr;

        check_cuda(
            cudaFree(d_partial_sums),
            "cudaFree partial sums"
        );
        d_partial_sums = nullptr;

        check_cuda(cudaFree(d_result), "cudaFree result");
        d_result = nullptr;

        // Prix moyen de l'option
        return result / static_cast<double>(config.num_paths);

    } catch (...) {

        // Nettoyage en cas d'erreur
        if (d_drift) cudaFree(d_drift);
        if (d_payoffs) cudaFree(d_payoffs);
        if (d_partial_sums) cudaFree(d_partial_sums);
        if (d_result) cudaFree(d_result);

        throw;
    }
}

} // namespace question2
