#include "hull_white.cuh"
#include "question2.cuh"
#include "question3.cuh"

#include <cmath>
#include <exception>
#include <iostream>

namespace {

question3::VegaCoefficients make_vega_coefficients(
    const question1::SimulationConfig& config, double a, double sigma, double bond_b) {
    // Precompute the sigma derivatives while holding the market curve fixed.
    const double dt = config.t_max / config.num_steps;
    question3::VegaCoefficients derivatives;

    // Differentiate sigma * sqrt((1 - exp(-2*a*dt)) / (2*a)).
    derivatives.noise_stddev_derivative =
        std::sqrt(-std::expm1(-2 * a * dt) / (2 * a));

    // Drift derivative over [s,t] from the pathwise recursion in Question 3.
    const double step_factor = -std::expm1(-a * dt);
    derivatives.drift_derivative.resize(config.num_steps);
    for (int k = 0; k < config.num_steps; ++k) {
        const double s = k * dt;
        const double t = (k + 1) * dt;
        derivatives.drift_derivative[k] =
            sigma / (a * a) * step_factor * (-std::expm1(-a * (s + t)));
    }

    // With P, f, and B fixed, only the variance term in log(A) depends on sigma.
    derivatives.log_bond_a_derivative =
        -bond_b * bond_b * sigma * (-std::expm1(-2 * a * config.t_max)) / (2 * a);
    return derivatives;
}


// Bundle the inputs for pricing the bond option at a given sigma.
struct PricingInputs {
    question1::SimulationConfig config;
    question1::TransitionCoefficients coefficients;
    double initial_rate;
    double bond_a;
    double bond_b;
    double strike;
};

PricingInputs prepare_inputs(const question1::Curve& curve, double a, double sigma) {
    const double dt = curve.time[1] - curve.time[0];
    // Recalibrate theta for this sigma using the same forward curve.
    const auto theta = question2::recover_theta(curve.forward_rate, dt, a, sigma);

    // The CSV reader checks that the midpoint is year 5.
    const int mid = static_cast<int>((curve.time.size() - 1) / 2);
    PricingInputs inputs{};
    auto& config = inputs.config;
    config.num_steps = mid;
    config.t_max = curve.time[mid];

    // Same linear interpolation of theta as in Question 2(b).
    auto& coeff = inputs.coefficients;
    coeff.decay = std::exp(-a * dt);
    coeff.noise_stddev = sigma * std::sqrt(-std::expm1(-2 * a * dt) / (2 * a));
    const double weight = -std::expm1(-a * dt) / a;
    coeff.drift.resize(config.num_steps);
    for (int k = 0; k < config.num_steps; ++k) {
        const double slope = (theta[k + 1] - theta[k]) / dt;
        coeff.drift[k] = theta[k] * weight + slope * (dt - weight) / a;
    }

    // P(5,10) = A * exp(-B * r(5)).
    const double expiry = config.t_max;
    const double maturity = curve.time.back();
    const double bond_b = -std::expm1(-a * (maturity - expiry)) / a;
    const double rate_variance =
        sigma * sigma * (-std::expm1(-2 * a * expiry)) / (2 * a);
    inputs.bond_a = curve.bond_price.back() / curve.bond_price[mid] *
        std::exp(bond_b * curve.forward_rate[mid] - 0.5 * rate_variance * bond_b * bond_b);
    inputs.initial_rate = curve.forward_rate.front();
    inputs.bond_b = bond_b;
    inputs.strike = std::exp(-0.1);
    return inputs;
}

double price_option(const PricingInputs& inputs) {
    return question2::price_option(inputs.config, inputs.initial_rate, inputs.coefficients,
                                   inputs.bond_a, inputs.bond_b, inputs.strike);
}

}  // namespace

int main() {
    try {
        // Use the Question 1 market curve for both Vega estimates.
        const auto curve = question2::read_curve_csv("results/question1.csv");
        const hull_white::Parameters model;
        const auto base = prepare_inputs(curve, model.a, model.sigma);
        const double price = price_option(base);
        std::cout << "Option price (sigma=" << model.sigma << "): " << price << '\n';

        // Use the same seed and path indices for both sides of the central difference.
        const double h = 0.001;
        const double price_up = price_option(prepare_inputs(curve, model.a, model.sigma + h));
        const double price_down = price_option(prepare_inputs(curve, model.a, model.sigma - h));
        const double vega_fd = (price_up - price_down) / (2.0 * h);
        std::cout << "Finite-difference Vega: " << vega_fd << '\n';

        // Evaluate the pathwise derivative at the baseline sigma.
        const auto derivatives =
            make_vega_coefficients(base.config, model.a, model.sigma, base.bond_b);
        const double vega_pathwise = question3::pathwise_vega(
            base.config, base.initial_rate, base.coefficients,
            base.bond_a, base.bond_b, base.strike, derivatives);
        std::cout << "Pathwise Vega: " << vega_pathwise << '\n'
                  << "Absolute difference: " << std::abs(vega_pathwise - vega_fd) << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
