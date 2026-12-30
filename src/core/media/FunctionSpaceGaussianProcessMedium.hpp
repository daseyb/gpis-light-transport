#ifndef FUNCTIONSPACEGAUSSIANPROCESSMEDIUM_HPP_
#define FUNCTIONSPACEGAUSSIANPROCESSMEDIUM_HPP_

#include "GaussianProcessMedium.hpp"

namespace Tungsten {

class GaussianProcess;

enum class GPTransmittanceEstimator {
    TrackLength, // Sample a hit and test whether it lies beyond the ray's end (Seyb et al. 2024)
    Direct       // Unbiased estimate of the probability that the ray is clear, see math/DirectTransmittance.hpp
};

class FunctionSpaceGaussianProcessMedium : public GaussianProcessMedium
{
    int _samplePoints;
    double _stepSizeCov;
    double _stepSize;
    double _skipSpace;

    GPTransmittanceEstimator _transmittanceEstimator = GPTransmittanceEstimator::TrackLength;
    double _transmittanceStep = 0.5;

    void checkDirectTransmittance() const;

public:
    static GPTransmittanceEstimator stringToTransmittanceEstimator(const std::string& name);
    static std::string transmittanceEstimatorToString(GPTransmittanceEstimator estimator);

    FunctionSpaceGaussianProcessMedium();
    FunctionSpaceGaussianProcessMedium(std::shared_ptr<GaussianProcess> gp, 
        std::vector<std::shared_ptr<PhaseFunction>> phase,
        float materialSigmaA, float materialSigmaS, float density, int samplePoints,
        GPCorrelationContext ctxt = GPCorrelationContext::Goldfish, 
        GPIntersectMethod intersectMethod = GPIntersectMethod::GPDiscrete, 
        GPNormalSamplingMethod normalSamplingMethod = GPNormalSamplingMethod::ConditionedGaussian,
        double stepSizeCov = 0, double stepSize = 0, double skipSpace = 0) :
            GaussianProcessMedium(gp, phase, materialSigmaA, materialSigmaS, density, ctxt, intersectMethod, normalSamplingMethod),
            _samplePoints(samplePoints), _stepSizeCov(stepSizeCov), _stepSize(stepSize), _skipSpace(skipSpace)
    {}

    FunctionSpaceGaussianProcessMedium(std::shared_ptr<GaussianProcess> gp,
        float materialSigmaA, float materialSigmaS, float density, int samplePoints,
        GPCorrelationContext ctxt = GPCorrelationContext::Goldfish,
        GPIntersectMethod intersectMethod = GPIntersectMethod::GPDiscrete,
        GPNormalSamplingMethod normalSamplingMethod = GPNormalSamplingMethod::ConditionedGaussian,
        double stepSizeCov = 0, double stepSize = 0, double skipSpace = 0) :
        GaussianProcessMedium(gp, {nullptr}, materialSigmaA, materialSigmaS, density, ctxt, intersectMethod, normalSamplingMethod),
        _samplePoints(samplePoints), _stepSizeCov(stepSizeCov), _stepSize(stepSize), _skipSpace(skipSpace)
    {}

    virtual void fromJson(JsonPtr value, const Scene &scene) override;
    virtual rapidjson::Value toJson(Allocator &allocator) const override;

    virtual bool sampleGradient(PathSampleGenerator& sampler, const Ray& ray, const Vec3d& ip,
        MediumState& state,
        Vec3d& grad) const override;

    virtual bool intersectGP(PathSampleGenerator& sampler, const Ray& ray, MediumState& state, double& t) const override;

    virtual Vec3f transmittance(PathSampleGenerator& sampler, const Ray& ray, bool startOnSurface,
        bool endOnSurface, MediumSample * sample) const override;

    void setTransmittanceEstimator(GPTransmittanceEstimator estimator, double step = 0.5);
};

}

#endif /* FUNCTIONSPACEGAUSSIANPROCESSMEDIUM_HPP_ */
