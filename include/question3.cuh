#ifndef HPCA_QUESTION3_CUH
#define HPCA_QUESTION3_CUH

#include <vector>

#include "question1.cuh"

namespace question3 {

// CPU-prepared derivatives with respect to sigma, holding the input curve fixed.
struct VegaCoefficients {
    std::vector<double> drift_derivative;  // One entry per step, aligned with drift.
    double noise_stddev_derivative;        // d(noise_stddev)/d(sigma).
    double log_bond_a_derivative;          // d(log(A))/d(sigma) at option expiry.
};

// GPU mean of the pathwise derivatives of the discounted call payoffs.
// Use the same seed and path numbering as in Question 2(b). At each step,
// update the rate and its derivative using the same Gaussian draw.
// Include the derivative of discounting. Paths with bond price <= strike contribute zero.
double pathwise_vega(const question1::SimulationConfig& config,
                     double initial_rate,
                     const question1::TransitionCoefficients& coefficients,
                     double bond_a, double bond_b, double strike,
                     const VegaCoefficients& derivatives);

}  // namespace question3
#endif  // HPCA_QUESTION3_CUH
