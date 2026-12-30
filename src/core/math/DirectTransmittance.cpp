#include "DirectTransmittance.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace Tungsten {
namespace DirectTransmittance {

static constexpr double Pi = 3.14159265358979323846264338;
static constexpr double InvSqrt2 = 0.70710678118654752440;
static constexpr double InvSqrt3 = 0.57735026918962576450914878;
static constexpr double CurvatureSd = 0.94280904158206336587; // sqrt(8)/3
static constexpr double Infinity = std::numeric_limits<double>::infinity();

// P[N(0,1) > x]
static double survival(double x)
{
    return 0.5*std::erfc(x*InvSqrt2);
}

// survival(a) - survival(b) for a <= b
static double survivalDifference(double a, double b)
{
    if (b <= 0.0)
        return 0.5*(std::erfc(-b*InvSqrt2) - std::erfc(-a*InvSqrt2));
    if (a >= 0.0)
        return 0.5*(std::erfc(a*InvSqrt2) - std::erfc(b*InvSqrt2));
    return 0.5*(std::erf(b*InvSqrt2) - std::erf(a*InvSqrt2));
}

// ---------------------------------------------------------------------------
// Matern 5/2. The state (X, (D+1)X, (D+1)^2 X) is Markov.
// ---------------------------------------------------------------------------

struct State { double x, v, w; };

struct Transition
{
    double h, decay, q00, q10, q11, q20, q21, q22;

    explicit Transition(double d) : h(d), decay(std::exp(-d))
    {
        // Normalized moments I_p = int_0^1 x^p exp(-2hx) dx. The power of h is
        // divided out before the Cholesky factorization.
        long double u = 2.0L*d;
        long double I[5];
        if (u < 1) {
            for (int k = 0; k <= 4; ++k) {
                long double sum = 1.0L/(k + 1), term = 1;
                for (int j = 1; j <= 26; ++j) {
                    term *= -u/j;
                    sum += term/(k + j + 1);
                }
                I[k] = sum;
            }
        } else {
            long double e = std::exp(-u);
            I[0] = -std::expm1(-u)/u;
            for (int k = 1; k <= 4; ++k)
                I[k] = (k*I[k - 1] - e)/u;
        }
        long double l00 = std::sqrt(I[4]), l10 = I[3]/l00, l20 = I[2]/l00;
        long double l11 = std::sqrt(I[2] - l10*l10), l21 = (I[1] - l10*l20)/l11;
        long double l22 = std::sqrt(I[0] - l20*l20 - l21*l21);
        const long double s = std::sqrt(16.0L*d/3);
        q00 = double(s*d*d/2*l00); q10 = double(s*d*l10); q11 = double(s*d*l11);
        q20 = double(s*l20); q21 = double(s*l21); q22 = double(s*l22);
    }
};

static void step(State &s, const Transition &tr, Random &rng)
{
    double x = rng.normal(), v = rng.normal(), w = rng.normal();
    s = {tr.decay*(s.x + tr.h*(s.v + 0.5*tr.h*s.w)) + tr.q00*x,
         tr.decay*(s.v + tr.h*s.w) + tr.q10*x + tr.q11*v,
         tr.decay*s.w + tr.q20*x + tr.q21*v + tr.q22*w};
}

// ---------------------------------------------------------------------------
// Squared exponential. Around any center,
//     G(t) = sum_k w_k(t) Z_k,   w_k(t) = exp(-t^2/2) t^k / sqrt(k!),
// for independent standard normals Z_k, since the products of the weights sum
// to exp(-(s-t)^2/2). Z_0, Z_1 and Z_2 fix value, slope and curvature at the
// center, so conditioning on them needs no matrix factorization. We drop terms
// once the variance they carry is below 1e-30.
// ---------------------------------------------------------------------------

struct Series
{
    std::vector<double> z;

    // Sum over the terms with k >= first
    double evaluate(double t, int first, Random &rng)
    {
        const double lambda = t*t;
        double sum = 0.0;
        if (lambda < 900.0) {
            double w = std::exp(-0.5*lambda);
            for (int k = 0; ; ++k) {
                if (k > 0)
                    w *= t/std::sqrt(double(k));
                if (k >= first)
                    sum += w*coefficient(k, rng);
                if (k > lambda && k >= first && w*w < 1e-32)
                    return sum;
            }
        }
        // The squared weights are Poisson probabilities with mean t^2. Start at
        // the largest one, because the first ones underflow.
        const int peak = int(lambda);
        double top = std::exp(0.5*(peak*std::log(lambda) - lambda - std::lgamma(peak + 1.0)));
        if (t < 0.0 && (peak & 1))
            top = -top;
        double w = top;
        for (int k = peak; k >= first && w*w >= 1e-32; --k) {
            sum += w*coefficient(k, rng);
            w *= std::sqrt(double(k))/t;
        }
        w = top;
        for (int k = peak + 1; ; ++k) {
            w *= t/std::sqrt(double(k));
            if (w*w < 1e-32)
                return sum;
            sum += w*coefficient(k, rng);
        }
    }

    double coefficient(int k, Random &rng)
    {
        while (int(z.size()) <= k)
            z.push_back(rng.normal());
        return z[k];
    }
};

// ---------------------------------------------------------------------------
// Quantities of the two correlations
// ---------------------------------------------------------------------------

static double rate(Kernel kernel) // sqrt(-r''(0))
{
    return kernel == Kernel::Matern52 ? InvSqrt3 : 1.0;
}

static double correlation(Kernel kernel, double t)
{
    return kernel == Kernel::Matern52 ? (1 + t + t*t/3)*std::exp(-t) : std::exp(-0.5*t*t);
}

// 1 - r(t), without cancellation at small t
static double decorrelation(Kernel kernel, double t)
{
    if (kernel == Kernel::SquaredExponential)
        return -std::expm1(-0.5*t*t);
    if (t < 0.02)
        return t*t*(1.0/6 + t*t*(-1.0/24 + t*(1.0/45 + t*(-1.0/144 + t*(1.0/630 - t/3456)))));
    return 1 - correlation(kernel, t);
}

// rate*h - arccos r(h). This is O(h^3), hence the series at small h.
static double angleDefect(Kernel kernel, double h)
{
    if (kernel == Kernel::Matern52) {
        if (h < 0.03) {
            constexpr double c[] = {1./9, -1./15, 1./30, -1./63, 71./9450, -1./270,
                                    2011./1020600, -1781./1559250, 2063./2910600};
            double v = c[8];
            for (int i = 7; i >= 0; --i)
                v = c[i] + h*v;
            return InvSqrt3*h*h*h*v;
        }
        const long double x = h;
        const long double corr = (1 + x + x*x/3)*std::exp(-x);
        return double(x/std::sqrt(3.L) - std::acos(corr));
    }
    if (h < 0.3) {
        constexpr double c[] = {1./12, -1./480, -1./2688, 1./92160, 19./4055040,
                                -79./805109760, -11./148635648};
        double v = c[6];
        for (int i = 5; i >= 0; --i)
            v = c[i] + h*h*v;
        return h*h*h*v;
    }
    const long double x = h;
    return double(x - 2*std::asin(std::sqrt(-0.5L*std::expm1(-0.5L*x*x))));
}

static double angle(Kernel kernel, double h)
{
    return h*rate(kernel) - angleDefect(kernel, h);
}

// ---------------------------------------------------------------------------
// Forced crossing on a centered ray
// ---------------------------------------------------------------------------

// Cells of half width h. With independent standard normals M, E, O, the field is
// M at the midpoint and rho*M + evenSd*E -+ oddSd*O at the two ends.
struct Level
{
    double h, rho, evenSd, oddSd;

    Level(Kernel kernel, double h_) : h(h_)
    {
        if (kernel == Kernel::Matern52) {
            const Transition one(h);
            rho = one.decay*(1 + h + h*h/3);
            evenSd = std::hypot(one.decay*h*h*std::sqrt(2.)/3, one.q00/std::sqrt(2.));
            oddSd = std::hypot(one.decay*h*(1 + h)*InvSqrt3, one.q00/std::sqrt(2.));
        } else {
            // Sums of w_k(h)^2 over even k >= 2 and over odd k
            rho = std::exp(-0.5*h*h);
            evenSd = -InvSqrt2*std::expm1(-h*h);
            oddSd = std::sqrt(-0.5*std::expm1(-2*h*h));
        }
    }
};

// (M, E, O) conditional on the signs +, -, + at the left end, midpoint and right end.
static State alternatingTriple(const Level &level, Random &rng)
{
    const double a = level.rho/level.evenSd, b = level.oddSd/level.evenSd;
    const double floor = std::min(a, b);
    const double envelope = floor >= 1 ? std::min(3., .5*std::pow(1 + std::sqrt(2.)/floor, 2)) : 3.;
    double c, s, g, z;
    do {
        const double u = rng.uniform();
        const double x = (1 + b)*(1 - u), y = (1 + a)*u;
        const double norm = std::hypot(x, y);
        c = x/norm; s = y/norm; g = a*c + b*s; z = std::hypot(1., g);
        const double t = (g + c + s)/z;
        if (rng.uniform()*envelope < t*t*z/(z + g))
            break;
    } while (true);
    const double delta = rng.uniform()/z/(z + g);
    const double side = std::sqrt(delta*(2 - delta));
    const double x = rng.normal(), y = rng.normal(), w = rng.normal();
    const double radius = std::sqrt(x*x + y*y + w*w);
    return {-radius*side*c, radius*(1 - delta), (rng.bits() & 1 ? 1 : -1)*radius*side*s};
}

// Forces a crossing in a uniformly chosen cell and tests its prefix. sites is
// the number of half cells on the ray; the fields at even multiples of h are the
// ends of the cells, those at odd multiples their midpoints.
static bool ownsCrossing(Kernel kernel, const Level &level, uint64_t sites, Random &rng)
{
    const double h = level.h;
    const State z = alternatingTriple(level, rng);

    if (kernel == Kernel::Matern52) {
        const Transition t(h), two(2*h);
        const double evenCoeff = t.decay*h*h*std::sqrt(2.)/3, oddCoeff = t.decay*h*(1 + h)*InvSqrt3;
        double W = rng.normal(), V = rng.normal(), left0 = rng.normal(), right0 = rng.normal();
        const double ce = evenCoeff/level.evenSd, co = oddCoeff/level.oddSd;
        const double qe = .5*t.q00/level.evenSd, qo = .5*t.q00/level.oddSd;
        const double de = z.v - (ce*W + qe*(left0 + right0));
        const double od = z.w - (co*V + qo*(right0 - left0));
        W += ce*de; V += co*od;
        left0 += qe*de - qo*od; right0 += qe*de + qo*od;
        const double center = level.rho*z.x + level.evenSd*z.v;
        const uint64_t middle = 2*(rng.bits() & (sites/2 - 1)) + 1;
        for (int side = -1; side <= 1; side += 2) {
            const double mid1 = z.x + side*InvSqrt3*V;
            const double mid2 = 2*z.x/3 + side*2*InvSqrt3*V + (std::sqrt(8.)/3)*W;
            const double n0 = side < 0 ? left0 : right0, n1 = rng.normal(), n2 = rng.normal();
            State st{center + side*level.oddSd*z.w,
                     t.decay*(mid1 + t.h*mid2) + t.q10*n0 + t.q11*n1,
                     t.decay*mid2 + t.q20*n0 + t.q21*n1 + t.q22*n2};
            // Left of the cell, all sites precede it. Right of it, only the cell ends do.
            const uint64_t count = side < 0 ? middle - 1 : (sites - middle - 1)/2;
            const Transition &advance = side < 0 ? t : two;
            for (uint64_t j = 0; j < count; ++j) {
                step(st, advance, rng);
                if (st.x <= 0)
                    return false;
            }
        }
        return true;
    }

    // Project the coefficients around the midpoint onto the sampled triple.
    Series series;
    series.coefficient(1, rng);
    series.z[0] = z.x;
    for (int parity = 0; parity < 2; ++parity) {
        const double sd = parity ? level.oddSd : level.evenSd, target = parity ? z.w : z.v;
        std::vector<double> weights;
        double w = std::exp(-0.5*h*h), dot = 0.0;
        for (int k = 1; ; ++k) {
            w *= h/std::sqrt(double(k));
            if ((k & 1) != parity)
                continue;
            weights.push_back(w/sd);
            dot += weights.back()*series.coefficient(k, rng);
            if (k > h*h && weights.back()*weights.back() < 1e-34)
                break;
        }
        for (size_t i = 0; i < weights.size(); ++i)
            series.z[2*i + (parity ? 1 : 2)] += weights[i]*(target - dot);
    }
    const uint64_t middle = 2*(rng.bits() & (sites/2 - 1)) + 1;
    for (uint64_t j = 2; j <= middle; ++j)
        if (series.evaluate(-h*double(j), 0, rng) <= 0)
            return false;
    for (uint64_t j = 3; j <= sites - middle; j += 2)
        if (series.evaluate(h*double(j), 0, rng) <= 0)
            return false;
    return true;
}

// Clearance on n cells, given positive entry, from one residual: integrates the
// midpoint value over the two tails that make all sites positive or all negative.
static double centeredGrid(Kernel kernel, double length, uint64_t n, Random &rng)
{
    const double h = length/n;
    double hi = 0.0, lo = 0.0;
    auto add = [&](double t, double residual) {
        double threshold = -residual/correlation(kernel, t);
        hi = std::max(hi, threshold);
        lo = std::min(lo, threshold);
    };
    if (kernel == Kernel::Matern52) {
        const Transition tr(h);
        const double first = InvSqrt3*rng.normal(), second = CurvatureSd*rng.normal();
        for (int side = -1; side <= 1; side += 2) {
            State s{0., side*first, second + side*2*first};
            for (uint64_t i = 1; i <= n/2; ++i) {
                step(s, tr, rng);
                add(i*h, s.x);
            }
        }
    } else {
        Series series;
        for (uint64_t i = 1; i <= n/2; ++i) {
            add(i*h, series.evaluate(i*h, 1, rng));
            add(i*h, series.evaluate(-(i*h), 1, rng));
        }
    }
    return survival(hi) + survival(-lo);
}

// Number of cells of the starting grid for which the variance is provably at
// most that of a binary test (Appendix "Guaranteeing at most binary variance").
static uint64_t startingCells(Kernel kernel, double length)
{
    const double v = rate(kernel);
    auto parityBound = [&](double l) { return 1 - (l*v + angle(kernel, l))/(2*Pi); };
    if (parityBound(length) >= 0)
        return 2;
    const double m = std::ceil(length*v/(5*InvSqrt3));
    const double u0 = 1 - (2*angle(kernel, length/2) + angle(kernel, length))/(2*Pi);
    const double target = std::exp2(1 - m)*std::pow(parityBound(length/m), m)*(1 - u0);
    for (uint64_t n = 4; ; n *= 2) {
        const double b = n*angleDefect(kernel, length/n)/(2*Pi);
        if (b + b*b/2 <= target)
            return n;
    }
}

static double forcedCrossing(Kernel kernel, double length, Random &rng)
{
    const uint64_t n = startingCells(kernel, length);
    double base;
    if (n == 2)
        base = 1 - (2*angle(kernel, length/2) + angle(kernel, length))/(2*Pi);
    else
        base = 0.5*(centeredGrid(kernel, length, n, rng) + centeredGrid(kernel, length, n, rng));
    const double budget = n*angleDefect(kernel, length/n)/(2*Pi);
    if (base - budget == base)
        return base;

    for (uint64_t sites = 2*n; ; sites *= 2) {
        const double h = length/sites;
        // Share of the remaining weight that lies on finer levels
        const double skip = 2*angleDefect(kernel, h)/angleDefect(kernel, 2*h);
        if (rng.uniform() >= skip)
            return base - (ownsCrossing(kernel, Level(kernel, h), sites, rng) ? budget : 0.0);
        if (sites > (UINT64_MAX >> 1))
            throw std::overflow_error("Direct transmittance: refinement level exceeds a 64-bit cell index");
    }
}

// Exponents s of the refinement below. The threshold's grid error is O(n^-2) for
// a smooth mean, which allows s < 4. A crease in the mean, as in most distance
// functions, leaves O(n^-1), so the second moment of the decrement is O(n^-2)
// and finite variance needs s < 2.
static constexpr double SmoothExponent = 2.5, CreasedExponent = 1.75;

// Number of cells of a randomly refined grid, and the probability of drawing it.
// Continuing with probability 2^-s takes finite expected work for s > 1.
static uint64_t refine(uint64_t cells, double keep, double &probability, Random &rng)
{
    uint64_t fine = 2*cells;
    probability = 1 - keep;
    while (rng.uniform() < keep) {
        if (fine > UINT64_MAX/2)
            throw std::overflow_error("Direct transmittance: refinement level exceeds a 64-bit cell index");
        fine *= 2;
        probability *= keep;
    }
    return fine;
}

double freeSpace(const RayField &field, Random &rng)
{
    if (field.length <= 0)
        return 1.0;
    // Beyond 24 Matern units the rule in startingCells() asks for more than a
    // thousand cells.
    if (!field.mean && field.length*rate(field.kernel) <= 24*InvSqrt3)
        return forcedCrossing(field.kernel, field.length, rng);
    return pivot(field, rng);
}

double pivot(const RayField &field, Random &rng)
{
    const double length = field.length;
    if (length <= 0)
        return 1.0;
    // An even number of cells, so that the ray's midpoint is a site.
    const uint64_t cells = 2*uint64_t(std::max(1., std::ceil(length/(2*field.step))));
    std::vector<double> baseMean(cells + 1, 0.0);
    if (field.mean)
        for (uint64_t i = 0; i <= cells; ++i)
            baseMean[i] = field.mean(length*double(i)/double(cells));

    const double entry = survival(-baseMean[0]);
    if (entry == 0)
        throw std::domain_error("Direct transmittance: the ray starts where the mean is more than 37 "
                                "standard deviations inside the solid");

    // Any site chosen from the mean alone is valid. Take the one that is most
    // likely blocked if the ray surely starts outside. Otherwise take the start
    // (which bounds the estimate of the grid clearance by one), or the midpoint
    // of a short ray.
    const auto extrema = std::minmax_element(baseMean.begin(), baseMean.end());
    uint64_t site;
    if (*extrema.first == *extrema.second)
        site = cells/2;
    else if (entry > 0.9)
        site = extrema.first - baseMean.begin();
    else
        site = length < 4 ? cells/2 : 0;

    double probability;
    const double keep = std::exp2(-CreasedExponent);
    const uint64_t fineCells = refine(cells, keep, probability, rng);
    const uint64_t perBase = fineCells/cells, center = site*perBase;
    const double h = length/fineCells;

    double base = -baseMean[site], coarse = base, fine = base;
    // Adds the bound that site i puts on the pivot value. False once the
    // starting grid is blocked for every pivot value.
    auto add = [&](uint64_t i, double t, auto residual) {
        const double mean = i % perBase == 0 ? baseMean[i/perBase] : (field.mean ? field.mean(h*i) : 0.0);
        // The field cannot reach zero here in double precision
        if (mean > 40)
            return true;
        const double r = correlation(field.kernel, t), x = mean + residual();
        const double threshold = r > 0 ? -x/r : (x > 0 ? -Infinity : Infinity);
        fine = std::max(fine, threshold);
        if (i % 2 == 0)
            coarse = std::max(coarse, threshold);
        if (i % perBase == 0)
            base = std::max(base, threshold);
        return survival(base) > 0;
    };
    if (survival(base) == 0)
        return 0.0;
    if (field.kernel == Kernel::Matern52) {
        const Transition tr(h);
        const double first = InvSqrt3*rng.normal(), second = CurvatureSd*rng.normal();
        for (int side = -1; side <= 1; side += 2) {
            State s{0., side*first, second + side*2*first};
            const uint64_t count = side < 0 ? center : fineCells - center;
            for (uint64_t i = 1; i <= count; ++i) {
                step(s, tr, rng);
                if (!add(side < 0 ? center - i : center + i, i*h, [&]() { return s.x; }))
                    return 0.0;
            }
        }
    } else {
        Series series;
        for (int side = -1; side <= 1; side += 2) {
            const uint64_t count = side < 0 ? center : fineCells - center;
            for (uint64_t i = 1; i <= count; ++i)
                if (!add(side < 0 ? center - i : center + i, i*h,
                         [&]() { return series.evaluate(side*(i*h), 1, rng); }))
                    return 0.0;
        }
    }
    return (survival(base) - survivalDifference(coarse, fine)/probability)/entry;
}

double fromVertex(const RayField &field, double value, bool slopeKnown, double slope, Random &rng)
{
    if (value < 0 || (value == 0 && slopeKnown && slope <= 0))
        return 0.0;
    const double length = field.length;
    if (length <= 0)
        return 1.0;
    const bool matern = field.kernel == Kernel::Matern52;
    const double mean0 = field.mean ? field.mean(0) : 0.0, slope0 = field.mean ? field.meanSlope : 0.0;

    // mean(t) - mean(0) - mean'(0) t. We divide this by t^2 below, so near the
    // vertex we use the parabola that meets the mean at t = Near instead of
    // subtracting nearly equal numbers.
    constexpr double Near = 1e-2;
    const double parabola = field.mean ? (field.mean(Near) - mean0 - slope0*Near)/(Near*Near) : 0.0;
    auto meanRemainder = [&](double t) {
        if (!field.mean)
            return 0.0;
        return t < Near ? parabola*t*t : field.mean(t) - mean0 - slope0*t;
    };

    // The grid t = split*u^p of the paper resolves the vertex on [0, split]. A
    // uniform grid covers the rest of the ray, where the threshold is smooth.
    // Refinement bisects the cells of both parts.
    const double keep = std::exp2(field.mean ? -CreasedExponent : -SmoothExponent);
    const double split = std::min(length, 1.0);
    const int power = slopeKnown ? 6 : 2;
    const uint64_t nearCells = std::max(4., std::ceil(power*split/field.step));
    const uint64_t farCells = std::ceil((length - split)/field.step), cells = nearCells + farCells;
    double probability;
    const uint64_t perBase = refine(1, keep, probability, rng), fineCells = cells*perBase;

    // X(t) = known(t) + loading(t) C + residual(t) with a standard normal C,
    // which is the curvature given value and slope, or the slope given the value.
    // The slope must be positive if the ray starts on the surface.
    const double initial = !slopeKnown && value == 0 ? -slope0/rate(field.kernel) : -Infinity;
    double base = initial, coarse = initial, fine = initial, previousT = 0.0;
    uint64_t previous = 0;
    const Transition uniform(farCells > 0 ? (length - split)/double(farCells*perBase) : 1.0);
    State s{0., 0., slopeKnown ? 0. : CurvatureSd*rng.normal()};
    Series series;
    for (uint64_t i = 1; i <= fineCells; ++i) {
        double t;
        if (i <= nearCells*perBase) {
            const double u = double(i)/double(nearCells*perBase);
            t = split*(slopeKnown ? u*u*u*u*u*u : u*u);
        } else {
            t = split + (length - split)*double(i - nearCells*perBase)/double(farCells*perBase);
        }
        const double decay = matern ? std::exp(-t) : std::exp(-0.5*t*t);
        const double slopeLoading = matern ? t*(1 + t)*decay : t*decay;
        double known = value + meanRemainder(t) - decorrelation(field.kernel, t)*(value - mean0);
        double loading, residual;
        if (slopeKnown) {
            known += slope*slopeLoading + slope0*(t - slopeLoading);
            loading = matern ? 0.5*CurvatureSd*t*t*decay : InvSqrt2*t*t*decay;
        } else {
            known += slope0*t;
            loading = rate(field.kernel)*slopeLoading;
        }
        // The field cannot reach zero here in double precision
        if (known > 40)
            continue;
        if (matern) {
            // The uniform part of the grid needs only one transition, unless sites were skipped
            if (i > nearCells*perBase + 1 && previous == i - 1)
                step(s, uniform, rng);
            else
                step(s, Transition(t - previousT), rng);
            residual = s.x;
            previous = i;
            previousT = t;
        } else {
            residual = series.evaluate(t, slopeKnown ? 3 : 2, rng);
        }
        const double x = known + residual;
        const double threshold = loading > 0 ? -x/loading : (x > 0 ? -Infinity : Infinity);
        fine = std::max(fine, threshold);
        if (i % 2 == 0)
            coarse = std::max(coarse, threshold);
        if (i % perBase == 0) {
            base = std::max(base, threshold);
            if (survival(base) == 0)
                return 0.0;
        }
    }
    return survival(base) - survivalDifference(coarse, fine)/probability;
}

}
}
