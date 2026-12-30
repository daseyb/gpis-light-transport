// Checks math/DirectTransmittance against values from the paper, its estimators
// against each other, and, through FunctionSpaceGaussianProcessMedium::transmittance, against
// brute-force sampling with the renderer's own Gaussian process code.
//
// Every statistical check prints z, the difference in standard errors. The
// program fails if any |z| exceeds 4.5 or any exact check fails.

#include <core/math/DirectTransmittance.hpp>
#include <core/math/GaussianProcess.hpp>
#include <core/math/Ray.hpp>
#include <core/media/FunctionSpaceGaussianProcessMedium.hpp>
#include <core/phasefunctions/IsotropicPhaseFunction.hpp>
#include <core/sampling/UniformPathSampler.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <thread>
#include <vector>

using namespace Tungsten;
using DirectTransmittance::Kernel;
using DirectTransmittance::RayField;

static int failures = 0;

struct Estimate { double mean, error, variance; };

// f(batch) returns a function that draws one sample. Batches have their own random numbers.
template<typename MakeSampler>
static Estimate average(int count, uint64 seed, MakeSampler make)
{
    constexpr int Batches = 32;
    int threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<double> sum(Batches), square(Batches);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t]() {
            for (int b = t; b < Batches; b += threads) {
                auto draw = make(seed*1000 + b);
                for (int i = 0; i < count/Batches; ++i) {
                    double x = draw();
                    sum[b] += x;
                    square[b] += x*x;
                }
            }
        });
    }
    for (auto &t : pool)
        t.join();
    double n = double(count/Batches)*Batches, m = 0, s = 0;
    for (int b = 0; b < Batches; ++b) {
        m += sum[b]/n;
        s += square[b]/n;
    }
    double variance = std::max(s - m*m, 0.);
    return { m, std::sqrt(variance/n), variance };
}

static void compare(const std::string &name, Estimate a, double reference, double referenceError)
{
    double z = (a.mean - reference)/std::sqrt(a.error*a.error + referenceError*referenceError + 1e-24);
    bool ok = std::abs(z) < 4.5;
    failures += !ok;
    std::printf("%-4s %-58s %.6f +- %.6f  reference %.6f +- %.6f  z %5.2f\n", ok ? "ok" : "FAIL",
        name.c_str(), a.mean, a.error, reference, referenceError, z);
    std::fflush(stdout);
}

static void knownValues()
{
    auto draws = [](RayField field, auto f) {
        return [field, f](uint64 seed) {
            return [field, f, rng = DirectTransmittance::Random(seed)]() mutable { return f(field, rng); };
        };
    };
    using Rng = DirectTransmittance::Random;

    const double v = 1/std::sqrt(3.);
    RayField field{Kernel::Matern52, 2., nullptr};
    // References: the table in the paper's appendix "Direct visibility at a surface vertex". Their
    // standard errors are at most 0.0003.
    compare("Matern 5/2, zero with slope v/2, L = 2 (paper)", average(800000, 1, draws(field, [=](const RayField &f, Rng &r) {
        return DirectTransmittance::fromVertex(f, 0, true, v/2, r);
    })), 0.59135, 0.0003);
    compare("Matern 5/2, zero with unit normal, c = 0.6, L = 2 (paper)", average(800000, 2, draws(field, [=](const RayField &f, Rng &r) {
        double x = r.normal(), y = r.normal(), z = r.normal();
        return DirectTransmittance::fromVertex(f, 0, true, 0.6*v*std::sqrt(x*x + y*y + z*z), r);
    })), 0.71991, 0.0003);

    for (Kernel kernel : {Kernel::Matern52, Kernel::SquaredExponential}) {
        for (double length : {0.5, 2., 5., 10.}) {
            RayField ray{kernel, length, nullptr};
            Estimate forced = average(800000, 3, draws(ray, DirectTransmittance::freeSpace));
            Estimate pivot = average(800000, 4, draws(ray, DirectTransmittance::pivot));
            compare(tfm::format("%s, L = %.1f: pivot against forced crossing",
                kernel == Kernel::Matern52 ? "Matern 5/2" : "Squared exp.", length), pivot, forced.mean, forced.error);
        }
    }
}

static void maternDerivatives()
{
    MaternCovariance cov(0.7f, 0.4f, 2.5f, Vec3f(1.f, 2.f, 0.5f));
    auto none = Derivative::None, first = Derivative::First;
    const double h = 1e-4;
    double worst = 0;
    for (Vec3d b : {Vec3d(0.), Vec3d(0.05, -0.02, 0.1), Vec3d(0.3, 0.4, -0.2)}) {
        Vec3d a(0.), da(0.6, 0.8, 0.), db(0., 0.6, -0.8);
        auto k = [&](double s, double t) { return cov(none, none, a + da*s, b + db*t, da, db); };
        worst = std::max(worst, std::abs(cov(first, none, a, b, da, db) - (k(h, 0) - k(-h, 0))/(2*h)));
        worst = std::max(worst, std::abs(cov(first, first, a, b, da, db)
            - (k(h, h) - k(h, -h) - k(-h, h) + k(-h, -h))/(4*h*h)));
    }
    double u = std::sqrt(5.)*0.3/0.4;
    double exact = 0.49*(1 + u + u*u/3)*std::exp(-u);
    double value = std::abs(cov(none, none, Vec3d(0.), Vec3d(0.3, 0., 0.), Vec3d(1.), Vec3d(1.)) - exact);
    bool ok = worst < 1e-4 && value < 1e-6;
    failures += !ok;
    std::printf("%-4s Matern 5/2 covariance: error of the value %.1e, of the derivatives against differences %.1e\n",
        ok ? "ok" : "FAIL", value, worst);
}

// The probability that the renderer's own samples of the field are positive at `points` places on the
// ray, given what the medium remembers. A grid can only miss crossings, so this is slightly too large.
static Estimate bruteForce(const GPSampleNode &gp, const Ray &ray, const std::function<std::shared_ptr<GPRealNode>()> &memory,
    GPCorrelationContext ctxt, uint64 seed)
{
    constexpr int Points = 256, Samples = 8000;
    Vec3d rd = vec_conv<Vec3d>(ray.dir()), ro = vec_conv<Vec3d>(ray.pos());
    std::vector<Vec3d> ps(Points + 1);
    std::vector<Derivative> ds(Points + 1, Derivative::None);
    for (int i = 0; i <= Points; ++i) {
        // At a hit, the field starts at zero and can return within a short distance: use a graded grid
        double u = double(i)/Points;
        ps[i] = ro + rd*(ray.nearT() + ((double)ray.farT() - ray.nearT())*(memory ? u*u : u));
    }
    Vec3d conditionPs[] = {ps[0], ps[0]};
    Derivative conditionDs[] = {Derivative::None, Derivative::First};

    std::vector<double> clear(32), total(32);
    std::vector<std::thread> pool;
    int threads = std::max(1u, std::thread::hardware_concurrency());
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t]() {
            for (int b = t; b < 32; b += threads) {
                UniformPathSampler sampler(MathUtil::hash32(uint32(seed*1000 + b)));
                Eigen::MatrixXd field;
                if (memory) {
                    auto values = memory();
                    values->applyMemory(ctxt, rd);
                    field = std::get<0>(gp.sample_cond(ps.data() + 1, ds.data(), Points, nullptr, conditionPs, values.get(),
                        conditionDs, ctxt == GPCorrelationContext::Goldfish ? 2 : 1, nullptr, nullptr, 0, rd, Samples, sampler)->flatten());
                } else {
                    field = std::get<0>(gp.sample(ps.data(), ds.data(), Points + 1, nullptr, nullptr, 0, rd, Samples, sampler)->flatten());
                }
                for (int i = 0; i < field.cols(); ++i) {
                    if (!memory && field(0, i) <= 0)
                        continue; // Free-space rays start outside every part of the solid
                    total[b]++;
                    clear[b] += field.col(i).minCoeff() > 0;
                }
            }
        });
    }
    for (auto &t : pool)
        t.join();
    double n = 0, m = 0;
    for (int b = 0; b < 32; ++b) {
        n += total[b];
        m += clear[b];
    }
    m /= n;
    return { m, std::sqrt(m*(1 - m)/n), m*(1 - m) };
}

static uint64 checkSeed = 10;

static void mediumCheck(const std::string &name, std::shared_ptr<GPSampleNode> gp, Ray ray, bool hit, GPCorrelationContext ctxt)
{
    std::vector<std::shared_ptr<PhaseFunction>> phase{std::make_shared<IsotropicPhaseFunction>()};
    FunctionSpaceGaussianProcessMedium medium(nullptr, phase, 0.f, 1.f, 1.f, 32, ctxt);
    medium._gp = gp;
    medium.setTransmittanceEstimator(GPTransmittanceEstimator::Direct);
    medium.prepareForRender();

    // For rays that start at a hit, first find one: march towards ray.pos() until the medium reports a
    // surface, then leave from there along ray.dir(). The hit stays fixed; only the shadow ray is random.
    MediumSample sample;
    Medium::MediumState state;
    if (hit) {
        UniformPathSampler sampler(7);
        for (int i = 0; ; ++i) {
            state.reset();
            Ray incoming(Vec3f(-1.f, 0.3f, 0.1f), (ray.pos() - Vec3f(-1.f, 0.3f, 0.1f)).normalized(), 0.f, 3.f);
            if (medium.sampleDistance(sampler, incoming, state, sample) && !sample.exited) {
                // A shallow launch, for which visibility is uncertain
                double cosine = sample.aniso.dot(vec_conv<Vec3d>(ray.dir()))/sample.aniso.length();
                if (cosine > 0.02 && cosine < 0.15)
                    break;
            }
            if (i == 1000000)
                FAIL("No hit found");
        }
        ray.setPos(sample.p);
    }
    const GPContextFunctionSpace *context = hit ? static_cast<GPContextFunctionSpace *>(sample.ctxt) : nullptr;

    // The reference copies the memory for every batch, since applyMemory changes it.
    std::function<std::shared_ptr<GPRealNode>(const GPRealNode *)> copy = [&](const GPRealNode *node) -> std::shared_ptr<GPRealNode> {
        if (auto csg = dynamic_cast<const GPRealNodeCsg *>(node))
            return std::make_shared<GPRealNodeCsg>(copy(csg->_left.get()), copy(csg->_right.get()));
        return std::make_shared<GPRealNodeValues>(*static_cast<const GPRealNodeValues *>(node));
    };

    Estimate direct = average(128000, ++checkSeed, [&](uint64 seed) {
        return [&, sampler = std::make_shared<UniformPathSampler>(uint32(MathUtil::hash32(uint32(seed))))]() {
            MediumSample local = sample;
            return double(medium.transmittance(*sampler, ray, !hit, true, hit ? &local : nullptr).x());
        };
    });
    std::function<std::shared_ptr<GPRealNode>()> memory;
    if (hit)
        memory = [&]() { return copy(context->values.get()); };
    Estimate brute = bruteForce(*gp, ray, memory, ctxt, ++checkSeed);
    compare(name, direct, brute.mean, brute.error);
    std::printf("       variance %.4f against %.4f for a binary test\n", direct.variance, direct.mean*(1 - direct.mean));
}

static void mediumChecks()
{
    auto matern = std::make_shared<MaternCovariance>(0.2f, 0.5f, 2.5f, Vec3f(1.f, 2.f, 0.5f));
    auto se = std::make_shared<SquaredExponentialCovariance>(0.2f, 0.4f);
    auto zero = std::make_shared<HomogeneousMean>(0.f);
    auto sphere = std::make_shared<SphericalMean>(Vec3d(0.), 0.5f);
    auto other = std::make_shared<SphericalMean>(Vec3d(0.3, 0.5, 0.), 0.3f);
    auto gp = [](std::shared_ptr<MeanFunction> m, std::shared_ptr<CovarianceFunction> c, int id = 0) {
        auto result = std::make_shared<GaussianProcess>(m, c);
        result->_id = id;
        return result;
    };
    auto both = std::make_shared<GPSampleNodeCSG>(gp(sphere, matern, 0), gp(other, se, 1));

    Ray through(Vec3f(-1.f, 0.65f, 0.1f), Vec3f(1.f, -0.05f, 0.f).normalized(), 0.05f, 2.f);
    // Towards the surface, then away from it
    Ray away(Vec3f(0.f, 0.f, 0.f), Vec3f(-0.3f, 1.f, 0.2f).normalized(), 0.f, 1.2f);
    auto renewalPlus = GPCorrelationContext::Goldfish, renewal = GPCorrelationContext::Dori;

    mediumCheck("Medium: Matern 5/2, zero mean, free space", gp(zero, matern), through, false, renewalPlus);
    mediumCheck("Medium: squared exp., zero mean, free space", gp(zero, se), through, false, renewalPlus);
    mediumCheck("Medium: Matern 5/2, sphere, free space", gp(sphere, matern), through, false, renewalPlus);
    mediumCheck("Medium: squared exp., sphere, free space", gp(sphere, se), through, false, renewalPlus);
    mediumCheck("Medium: union, free space", both, through, false, renewalPlus);
    mediumCheck("Medium: Matern 5/2, sphere, from a hit, Renewal+", gp(sphere, matern), away, true, renewalPlus);
    mediumCheck("Medium: squared exp., sphere, from a hit, Renewal+", gp(sphere, se), away, true, renewalPlus);
    mediumCheck("Medium: union, from a hit, Renewal+", both, away, true, renewalPlus);
    mediumCheck("Medium: Matern 5/2, sphere, from a hit, Renewal", gp(sphere, matern), away, true, renewal);
    mediumCheck("Medium: squared exp., sphere, from a hit, Renewal", gp(sphere, se), away, true, renewal);
}

int main()
{
    maternDerivatives();
    knownValues();
    mediumChecks();
    std::printf("%d checks failed\n", failures);
    return failures ? 1 : 0;
}
