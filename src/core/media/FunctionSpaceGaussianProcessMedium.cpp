#include "FunctionSpaceGaussianProcessMedium.hpp"

#include <cfloat>

#include "sampling/PathSampleGenerator.hpp"

#include "math/GaussianProcess.hpp"
#include "math/TangentFrame.hpp"
#include "math/Ray.hpp"

#include "io/JsonObject.hpp"
#include "io/Scene.hpp"
#include "bsdfs/Microfacet.hpp"
#include <bsdfs/NDFs/beckmann.h>
#include <bsdfs/NDFs/GGX.h>

namespace Tungsten {

    std::string FunctionSpaceGaussianProcessMedium::transmittanceEstimatorToString(GPTransmittanceEstimator estimator)
    {
        return estimator == GPTransmittanceEstimator::Direct ? "direct" : "track_length";
    }

    GPTransmittanceEstimator FunctionSpaceGaussianProcessMedium::stringToTransmittanceEstimator(const std::string& name)
    {
        if (name == "track_length")
            return GPTransmittanceEstimator::TrackLength;
        else if (name == "direct")
            return GPTransmittanceEstimator::Direct;
        FAIL("Invalid transmittance estimator: '%s'", name);
    }

    FunctionSpaceGaussianProcessMedium::FunctionSpaceGaussianProcessMedium()
        : GaussianProcessMedium(
            std::make_shared<GaussianProcess>(std::make_shared<SphericalMean>(), std::make_shared<SquaredExponentialCovariance>()), 
            {},
            0.f, 0.f, 1.f, GPCorrelationContext::Goldfish, GPIntersectMethod::GPDiscrete, GPNormalSamplingMethod::ConditionedGaussian),
            _samplePoints(32),
            _stepSizeCov(0.),
        _stepSize(0.),
        _skipSpace(0.)
    {
    }

    void FunctionSpaceGaussianProcessMedium::fromJson(JsonPtr value, const Scene& scene)
    {
        GaussianProcessMedium::fromJson(value, scene);
        value.getField("sample_points", _samplePoints);
        value.getField("step_size_cov", _stepSizeCov);
        value.getField("step_size", _stepSize);
        value.getField("skip_space", _skipSpace);

        std::string estimatorString = transmittanceEstimatorToString(_transmittanceEstimator);
        double transmittanceStep = _transmittanceStep;
        value.getField("transmittance_estimator", estimatorString);
        value.getField("transmittance_step", transmittanceStep);
        setTransmittanceEstimator(stringToTransmittanceEstimator(estimatorString), transmittanceStep);
    }

    rapidjson::Value FunctionSpaceGaussianProcessMedium::toJson(Allocator& allocator) const
    {
        return JsonObject{ GaussianProcessMedium::toJson(allocator), allocator,
            "type", "function_space_gaussian_process",
            "sample_points", _samplePoints,
            "step_size_cov", _stepSizeCov,
            "step_size", _stepSize,
            "skip_space", _skipSpace,
            "transmittance_estimator", transmittanceEstimatorToString(_transmittanceEstimator),
            "transmittance_step", _transmittanceStep,
        };
    }

    bool FunctionSpaceGaussianProcessMedium::intersectGP(PathSampleGenerator& sampler, const Ray& ray, MediumState& state, double& t) const {
        std::vector<Vec3d> points(_samplePoints);
        std::vector<Derivative> derivs(_samplePoints);
        std::vector<double> ts(_samplePoints);
        double tOffset = sampler.next1D();

        auto ro = vec_conv<Vec3d>(ray.pos());
        auto rd = vec_conv<Vec3d>(ray.dir()).normalized();


        double nearT = ray.nearT();
        double farT = ray.farT();
        if (_skipSpace > 0) {
            double emptySpaceStepSize = _stepSize > 0 ? _stepSize : 0.01;
            while (_gp->cdf(ro + (nearT + emptySpaceStepSize) * rd) < _skipSpace && nearT < farT) {
                nearT += emptySpaceStepSize;
            }

            if (farT - nearT < emptySpaceStepSize) {
                t = ray.farT();
                return false;
            }

            /*while (_gp->cdf(ro + (farT - emptySpaceStepSize) * rd) < _skipSpace && nearT < farT) {
                farT -= emptySpaceStepSize;
            }

            if (farT - nearT < emptySpaceStepSize) {
                t = ray.farT();
                return false;
            }*/
        }


        double maxRayDist = farT - nearT;
        double determinedStepSize = maxRayDist / _samplePoints;

        if (_stepSizeCov > 0) {
            double goodStepSize = _gp->goodStepsize(ro, _stepSizeCov, rd);

            if (goodStepSize < determinedStepSize) {
                determinedStepSize = goodStepSize;
            }
        }
        else if (_stepSize > 0 && _stepSize < determinedStepSize) {
            determinedStepSize = _stepSize;
        }


        maxRayDist = determinedStepSize * _samplePoints;

        double maxT = nearT + maxRayDist;

        for (int i = 0; i < _samplePoints; i++) {
            double rt = lerp((double)ray.nearT()+determinedStepSize*0.1, ray.nearT() + maxRayDist, clamp((i - tOffset) / (_samplePoints-1), 0., 1.));
            if (i == 0)
                rt = nearT + determinedStepSize * 0.1;
            else if (i == _samplePoints - 1)
                rt = nearT + maxRayDist;

            ts[i] =  rt;
            points[i] = ro + rt * rd;
            derivs[i] = Derivative::None;
        }

        std::shared_ptr<GPRealNode> gpSamples;

        if (state.firstScatter) {
            auto rp = vec_conv<Vec3d>(ray.pos() + ray.nearT() * ray.dir());
            std::array<Vec3d, 1> cond_pts = { rp };
            std::array<Derivative, 1> cond_deriv = { Derivative::None };
            std::shared_ptr<GPRealNode> cond_vs = _gp->sample_start_value(rp, sampler);
            gpSamples = _gp->sample_cond(
                points.data(), derivs.data(), _samplePoints, nullptr,
                cond_pts.data(), cond_vs.get(), cond_deriv.data(), 1, nullptr,
                nullptr, 0,
                rd, 1, sampler);
        }
        else {
            auto ctxt = std::static_pointer_cast<GPContextFunctionSpace>(state.gpContext);

            if (ctxt->points.size() == 0) {
                std::cerr << "Empty context!\n";
            }

            assert(ctxt->points.size() > 0);

            Vec3d lastIntersectPt = ctxt->points[ctxt->points.size() - 1];

            ctxt->values->applyMemory(_ctxt, rd);

            switch (_ctxt) {
            case GPCorrelationContext::None:
            {
                gpSamples = _gp->sample(
                    points.data(), derivs.data(), _samplePoints, nullptr,
                    nullptr, 0,
                    rd, 1, sampler);
                break;
            }
            case GPCorrelationContext::Dori:
            {
                std::array<Vec3d, 1> cond_pts = { lastIntersectPt };
                std::array<Derivative, 1> cond_deriv = { Derivative::None };

                gpSamples = _gp->sample_cond(
                    points.data(), derivs.data(), _samplePoints, nullptr,
                    cond_pts.data(), ctxt->values.get(), cond_deriv.data(), cond_pts.size(), nullptr,
                    nullptr, 0,
                    rd, 1, sampler);
                break;
            }
            case GPCorrelationContext::Goldfish:
            {
                std::array<Vec3d, 2> cond_pts = { lastIntersectPt, lastIntersectPt };
                std::array<Derivative, 2> cond_deriv = { Derivative::None, Derivative::First };

                gpSamples = _gp->sample_cond(
                    points.data(), derivs.data(), _samplePoints, nullptr,
                    cond_pts.data(), ctxt->values.get(), cond_deriv.data(), cond_pts.size(), nullptr,
                    nullptr, 0,
                    rd, 1, sampler);
                break;
            }
            case GPCorrelationContext::Elephant:
            {
                std::vector<Vec3d> cond_pts = ctxt->points;
                std::vector<Derivative> cond_derivs = ctxt->derivs;

                cond_pts.push_back(lastIntersectPt);
                cond_derivs.push_back(Derivative::First);

                gpSamples = _gp->sample_cond(
                    points.data(), derivs.data(), _samplePoints, nullptr,
                    cond_pts.data(), ctxt->values.get(), cond_derivs.data(), cond_pts.size(), nullptr,
                    nullptr, 0,
                    rd, 1, sampler);
                break;
            }
            }
        }

        auto [sampleValues, sampleIds] = gpSamples->flatten();

        double prevV = sampleValues(0);

        /*if (prevV < 0) {
            std::cerr << "First sample along ray was less than 0: " << prevV << "\n";
            return false;
        }*/

        prevV = max(prevV, 0.);

        double prevT = ts[0];
        for (int p = 1; p < _samplePoints; p++) {
            double currV = sampleValues(p);
            double currT = ts[p];
            if (currV < 0) {
                double offsetT = prevV / (prevV - currV);
                t = lerp(prevT, currT, offsetT);

                if (t >= maxT) {
                    std::cerr << "Somehow got a distance that's greater than the max distance.\n";
                }

                derivs.resize(p + 2);
                points.resize(p + 2);

                gpSamples->makeIntersect(p, offsetT, prevT - currT);

                points[p] = ro + t * rd;
                derivs[p] = Derivative::None;

                points[p+1] = ro + t * rd;
                derivs[p+1] = Derivative::First;

                auto ctxt = std::make_shared<GPContextFunctionSpace>();
                ctxt->derivs = std::move(derivs);
                ctxt->points = std::move(points);
                ctxt->values = gpSamples;
                state.gpContext = ctxt;
                state.lastGPId = sampleIds(p,0);

                return true;
            }
            prevV = currV;
            prevT = currT;
        }

        t = maxT;
        auto ctxt = std::make_shared<GPContextFunctionSpace>();
        ctxt->derivs = std::move(derivs);
        ctxt->points = std::move(points);
        ctxt->values = gpSamples;
        state.gpContext = ctxt;
        state.lastGPId = sampleIds(sampleIds.size()-1,0);

        return false;
    }

    bool FunctionSpaceGaussianProcessMedium::sampleGradient(PathSampleGenerator& sampler, const Ray& ray, const Vec3d& ip,
        MediumState& state, Vec3d& grad) const {

        GPContextFunctionSpace& ctxt = *(GPContextFunctionSpace*)state.gpContext.get();

        auto rd = vec_conv<Vec3d>(ray.dir());

        switch (_normalSamplingMethod) {
        case GPNormalSamplingMethod::FiniteDifferences: // Get rid of this for simplicity
        case GPNormalSamplingMethod::ConditionedGaussian:
        {
            ctxt.values->sampleGrad(state.lastGPId, ip, rd, ctxt.points.data(), ctxt.derivs.data(), sampler, grad);

            if (!std::isfinite(grad.avg())) {
                std::cout << "Sampled gradient invalid.\n";
                return false;
            }

            break;
        }
        case GPNormalSamplingMethod::Beckmann:
        {
            auto deriv = Derivative::First;
            Vec3d normal = Vec3d(
                _gp->mean(&ip, &deriv, nullptr, Vec3d(1.f, 0.f, 0.f), 1)(0),
                _gp->mean(&ip, &deriv, nullptr, Vec3d(0.f, 1.f, 0.f), 1)(0),
                _gp->mean(&ip, &deriv, nullptr, Vec3d(0.f, 0.f, 1.f), 1)(0)).normalized();

            TangentFrameD<Eigen::Matrix3d, Eigen::Vector3d> frame(vec_conv<Eigen::Vector3d>(normal));

            Eigen::Vector3d wi = frame.toLocal(vec_conv<Eigen::Vector3d>(-ray.dir()));
            float alpha = std::min(_gp->compute_beckmann_roughness(ip), 10.);
            BeckmannNDF ndf(0, alpha, alpha);

            grad = vec_conv<Vec3d>(frame.toGlobal(vec_conv<Eigen::Vector3d>(ndf.sampleD_wi(vec_conv<Vector3>(wi)))));
            if (ctxt.values)
                ctxt.values->setGrad(grad);
            break;
        }
        case GPNormalSamplingMethod::GGX:
        {
            auto deriv = Derivative::First;
            Vec3d normal = Vec3d(
                _gp->mean(&ip, &deriv, nullptr, Vec3d(1.f, 0.f, 0.f), 1)(0),
                _gp->mean(&ip, &deriv, nullptr, Vec3d(0.f, 1.f, 0.f), 1)(0),
                _gp->mean(&ip, &deriv, nullptr, Vec3d(0.f, 0.f, 1.f), 1)(0)).normalized();

            TangentFrameD<Eigen::Matrix3d, Eigen::Vector3d> frame(vec_conv<Eigen::Vector3d>(normal));

            Eigen::Vector3d wi = frame.toLocal(vec_conv<Eigen::Vector3d>(-ray.dir()));
            float alpha = _gp->compute_beckmann_roughness(ip);
            GGXNDF ndf(0, alpha, alpha);

            grad = vec_conv<Vec3d>(frame.toGlobal(vec_conv<Eigen::Vector3d>(ndf.sampleD_wi(vec_conv<Vector3>(wi)))));
            if (ctxt.values)
                ctxt.values->setGrad(grad);
            break;
        }
        }

        return true;
    }
    

    // One factor per Gaussian process: the parts of a union are independent, so the ray clears the
    // union with the product of the probabilities that it clears each part. The estimates are
    // independent as well, hence so is the product of their expected values. memory holds the field
    // that the previous ray segment sampled, or null if the segment starts in free space.
    static double directTransmittance(const GPSampleNode& node, const GPRealNode* memory, GPCorrelationContext ctxt,
        const Vec3d& start, const Vec3d& rd, double length, double step, DirectTransmittance::Random& rng)
    {
        if (auto csg = dynamic_cast<const GPSampleNodeCSG*>(&node)) {
            auto csgMemory = static_cast<const GPRealNodeCsg*>(memory);
            double left = directTransmittance(*csg->left(), csgMemory ? csgMemory->_left.get() : nullptr,
                ctxt, start, rd, length, step, rng);
            if (left == 0.)
                return 0.;
            return left * directTransmittance(*csg->right(), csgMemory ? csgMemory->_right.get() : nullptr,
                ctxt, start, rd, length, step, rng);
        }

        auto& gp = static_cast<const GaussianProcess&>(node);
        DirectTransmittance::RayField field;
        double sigma, scale;
        gp._cov->directTransmittanceKernel(rd, field.kernel, sigma, scale);
        field.length = length * scale;
        field.step = step;

        auto homogeneous = dynamic_cast<const HomogeneousMean*>(gp._mean.get());
        if (!homogeneous || (*gp._mean)(Derivative::None, start, rd) != 0.) {
            field.mean = [&gp, start, rd, sigma, scale](double t) {
                return (*gp._mean)(Derivative::None, start + rd * (t / scale), rd) / sigma;
            };
        }

        if (!memory)
            return DirectTransmittance::freeSpace(field, rng);

        auto real = static_cast<const GPRealNodeValues*>(memory);
        // A shadow ray may have reduced the stored values to the last one (see applyMemory)
        size_t n = real->_values.size();
        double value = real->_values(real->_isIntersect && n > 1 ? n - 2 : n - 1, 0) / sigma;
        // The hit is interpolated between two values, which leaves a rounding error
        if (std::abs(value) < 1e-9)
            value = 0.;
        if (field.mean)
            field.meanSlope = (*gp._mean)(Derivative::First, start, rd) / (sigma * scale);
        return DirectTransmittance::fromVertex(field, value, ctxt == GPCorrelationContext::Goldfish,
            real->_sampledGrad.dot(rd) / (sigma * scale), rng);
    }

    Vec3f FunctionSpaceGaussianProcessMedium::transmittance(PathSampleGenerator& sampler, const Ray& ray, bool startOnSurface,
        bool endOnSurface, MediumSample* sample) const
    {
        if (_transmittanceEstimator == GPTransmittanceEstimator::TrackLength)
            return GaussianProcessMedium::transmittance(sampler, ray, startOnSurface, endOnSurface, sample);

        if (ray.farT() == Ray::infinity())
            return Vec3f(0.0f);

        const GPRealNode* memory = nullptr;
        if (!startOnSurface) {
            if (!sample || !sample->ctxt)
                FAIL("Direct transmittance: a ray that starts inside the medium needs the previous hit");
            memory = static_cast<const GPContextFunctionSpace*>(sample->ctxt)->values.get();
        }

        auto rd = vec_conv<Vec3d>(ray.dir()).normalized();
        auto start = vec_conv<Vec3d>(ray.pos()) + (double)ray.nearT() * rd;
        uint64 seed = uint64(sampler.uniformGenerator().nextI()) << 32;
        seed |= sampler.uniformGenerator().nextI();
        DirectTransmittance::Random rng(seed);
        return Vec3f(float(directTransmittance(*_gp, memory, _ctxt, start, rd,
            (double)ray.farT() - (double)ray.nearT(), _transmittanceStep, rng)));
    }

    static void checkDirectTransmittance(const GPSampleNode& node) {
        if (auto csg = dynamic_cast<const GPSampleNodeCSG*>(&node)) {
            checkDirectTransmittance(*csg->left());
            checkDirectTransmittance(*csg->right());
            return;
        }
        auto gp = dynamic_cast<const GaussianProcess*>(&node);
        DirectTransmittance::Kernel kernel;
        double sigma, scale;
        if (!gp || !gp->_cov->directTransmittanceKernel(Vec3d(1., 0., 0.), kernel, sigma, scale))
            FAIL("Direct transmittance supports the stationary squared exponential and Matern 5/2 (v = 2.5) covariances");
        if (gp->_embedCov || gp->_conditioningDataPath || !gp->_globalCondPs.empty())
            FAIL("Direct transmittance does not support conditioning data or an embedded covariance");
    }

    void FunctionSpaceGaussianProcessMedium::checkDirectTransmittance() const {
        if (_ctxt != GPCorrelationContext::Goldfish && _ctxt != GPCorrelationContext::Dori)
            FAIL("Direct transmittance supports the correlation contexts 'goldfish' (Renewal+) and 'dori' (Renewal)");
        if (_intersectMethod != GPIntersectMethod::GPDiscrete)
            FAIL("Direct transmittance needs the intersect method 'gp_discrete'");
        if (!(_transmittanceStep > 0.))
            FAIL("transmittance_step must be positive");
        Tungsten::checkDirectTransmittance(*_gp);
    }

    void FunctionSpaceGaussianProcessMedium::setTransmittanceEstimator(GPTransmittanceEstimator estimator, double step) {
        _transmittanceEstimator = estimator;
        _transmittanceStep = step;
        if (estimator == GPTransmittanceEstimator::Direct)
            checkDirectTransmittance();
    }
}
