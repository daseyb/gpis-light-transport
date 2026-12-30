![Tungsten Sample Render](https://raw.githubusercontent.com/daseyb/gpis-light-transport/main/Header.jpg "Tungsten Sample Render")

# From microfacets to participating media: A unified theory of light transport with stochastic geometry p/b The Tungsten Renderer #

## About ##

This is the code for our [2024 SIGGRAPH paper](https://cs.dartmouth.edu/~wjarosz/publications/seyb24from.html). It is based on the [Tungsten renderer](https://github.com/tunabrain/tungsten) and we defer to Tungsten for general documentation.

A Gaussian process implicit surface is implemented as a new medium type, which allows for free-flight distance sampling. We use a track length estimator to compute transmittance.
To account for "surface-like reflectance" at what are technically medium scattering events, we implement a new phase function that defers to a BSDF instance for scattering computations.
We implement our own Gaussian process utilities.
Spatially varying mean and covariance parameters can be specified in many ways, including via dense or OpenVDB-based grids.

In addition to the core code, `src/tungsten-test` contains many experiments and test executables.

## Unbiased direct transmittance ##

The medium also implements the estimators of ["Unbiased Direct Transmittance Estimation for Gaussian Process Implicit Surfaces"](https://arxiv.org/abs/2612.37980). Instead of sampling a hit and testing whether it lies behind the light, the medium estimates the probability that a shadow ray is clear. Add this to a medium of type `gaussian_process` or `function_space_gaussian_process`:

    "transmittance_estimator": "direct",
    "transmittance_step": 0.5

The default, `"track_length"`, is the estimator of the 2024 paper. `transmittance_step` is the longest step of the sampled starting grids in kernel units, and only affects variance and cost.

| Ray | Estimator (`src/core/math/DirectTransmittance.cpp`) |
| --- | --- |
| Starts in free space, zero mean | Forced crossing, with a finer starting grid on longer rays. On very long rays, the next row |
| Starts in free space, any other mean | Integrates the field value at one site, with random refinement of the grid |
| Starts at a hit, `goldfish` (Renewal+) | Integrates the curvature, with random refinement |
| Starts at a hit, `dori` (Renewal) | Integrates the slope, with random refinement |

It supports the stationary squared exponential and Matern 5/2 (`"type": "matern", "v": 2.5`) covariances with any `aniso`, and unions (`csg`) of such fields. Other settings stop with an error when the scene loads.

What to keep in mind:

* The estimate is unbiased for the transmittance of a ray with a given start. Hits are still found by the marcher of the 2024 paper (`step_size`, `step_size_cov`, `sample_points`), whose error remains. Mirror and other specular paths use no shadow rays and do not change.
* As in the 2024 renderer, a shadow ray that leaves a hit remembers only that hit, not that the incoming ray was clear.
* Single estimates can be negative or larger than one. Clamping them would introduce bias.
* Finite variance is proven in the paper for rays with smooth means. Distance functions have creases, where only the expected value is covered. Within 0.01 kernel units of a hit, a varying mean is replaced by a parabola, to avoid rounding errors.

`tungsten-direct-transmittance-test` checks the estimators against values from the paper and against each other, and compares the medium with brute-force sampling by the renderer's own Gaussian process code. `data/example-scenes/gp-direct-transmittance/matern-sheets.json` is an example scene.

Other changes to the code of the 2024 paper:

* The Matern covariance used `lgamma` where the formula has the Gamma function, and its derivatives were wrong. Scenes with this covariance render differently now. None of the example scenes of the 2024 paper use it.
* With the `dori` context, a second ray from the same hit read past the start of an array.
* Paths whose throughput is negative in one channel and zero in another are no longer dropped.
* CMake finds the OpenVDB, Boost and Blosc packages of Debian and Ubuntu.

### Build on Ubuntu 24.04 ###

    git submodule update --init --depth 1
    sudo apt-get install cmake ninja-build libopenexr-dev libimath-dev libopenvdb-dev libtbb-dev libboost-dev libboost-iostreams-dev libblosc-dev
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    ninja -C build tungsten tungsten-direct-transmittance-test
    build/tungsten-direct-transmittance-test
    build/tungsten data/example-scenes/gp-direct-transmittance/matern-sheets.json
