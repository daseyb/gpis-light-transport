#ifndef DIRECTTRANSMITTANCE_HPP_
#define DIRECTTRANSMITTANCE_HPP_

// Unbiased estimators of the transmittance of a Gaussian process implicit
// surface along one ray, from "Unbiased Direct Transmittance Estimation for
// Gaussian Process Implicit Surfaces" (https://arxiv.org/abs/2612.37980).
//
// This file knows nothing about the renderer. FunctionSpaceGaussianProcessMedium
// turns a ray into a RayField and calls freeSpace() or fromVertex().
//
// The field along the ray is X(t) = mean(t) + G(t), divided by its standard
// deviation. G is stationary with unit variance. Distances are measured in the
// kernel's own unit, in which its correlation is
//     Matern52            r(t) = (1 + t + t^2/3) exp(-t)
//     SquaredExponential  r(t) = exp(-t^2/2).

#include <cstdint>
#include <cmath>
#include <functional>

namespace Tungsten {
namespace DirectTransmittance {

enum class Kernel { Matern52, SquaredExponential };

// SplitMix64. The estimators pick their
// refinement level and cell from 64-bit integers, which the renderer's 32-bit
// float samples cannot represent.
struct Random
{
    uint64_t state;
    double spare = 0.0;
    bool hasSpare = false;

    explicit Random(uint64_t seed) : state(seed) {}

    uint64_t bits()
    {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27))*0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double uniform() { return double(bits() >> 11)*0x1p-53; }

    double normal()
    {
        if (hasSpare) {
            hasSpare = false;
            return spare;
        }
        double x, y, r;
        do {
            x = 2.0*uniform() - 1.0;
            y = 2.0*uniform() - 1.0;
            r = x*x + y*y;
        } while (r >= 1.0 || r == 0.0);
        double z = std::sqrt(-2.0*std::log(r)/r);
        spare = y*z;
        hasSpare = true;
        return x*z;
    }
};

struct RayField
{
    Kernel kernel;
    double length;                       // Length of the ray in kernel units
    std::function<double(double)> mean;  // Mean divided by the standard deviation. Empty means zero
    double meanSlope = 0.0;              // Its derivative at t = 0. Only fromVertex() uses it
    double step = 0.5;                   // Longest step of the starting grids that are sampled.
                                         // Affects variance and cost, not the expected value
};

// P[X > 0 on [0, L] | X(0) > 0], for a ray that starts in free space.
// Zero mean: forced crossing (Alg. 1), started from a finer grid on long rays
// (Appendix "Starting from a finer grid"). Otherwise: pivot().
double freeSpace(const RayField &field, Random &rng);

// The same quantity by integrating the field value at one site and removing the
// grid bias by random refinement (Appendix "Integrating a field value for a
// noncentral ray"). Works for any continuous mean.
double pivot(const RayField &field, Random &rng);

// P[X > 0 on (0, L]] for a ray that starts at a point where the field value is
// known: zero at a surface hit, positive for the parts of a union that were not
// hit. If the slope along the ray is known as well (Renewal+), this integrates
// the curvature, otherwise (Renewal) the slope (Appendix "Direct visibility at
// a surface vertex").
double fromVertex(const RayField &field, double value, bool slopeKnown, double slope, Random &rng);

}
}

#endif /* DIRECTTRANSMITTANCE_HPP_ */
