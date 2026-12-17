#pragma once
#include <juce_dsp/juce_dsp.h>

struct Line {
    std::vector<float> b; int w = 0;
    void prepare(int n) { b.assign((size_t)n + 4, 0.f); w = 0; }
    void push(float x) { b[(size_t)w] = x; if (++w >= (int)b.size()) w = 0; }
    // Hermite interpolasyon: modülasyonda tizleri korur
    float read(float d) const {
        const int n = (int)b.size();
        d = juce::jlimit(2.f, (float)(n - 3), d);
        float p = (float)w - d; if (p < 0) p += (float)n;
        const int i = (int)p; const float f = p - (float)i;
        const float a = b[(size_t)((i + n - 1) % n)], c = b[(size_t)(i % n)],
                    e = b[(size_t)((i + 1) % n)], g = b[(size_t)((i + 2) % n)];
        const float c1 = .5f * (e - a), c2 = a - 2.5f * c + 2.f * e - .5f * g, c3 = .5f * (g - a) + 1.5f * (c - e);
        return ((c3 * f + c2) * f + c1) * f + c;
    }
};

// 8 hatlı Feedback Delay Network reverb
struct Reverb {
    static constexpr int N = 8;
    Line pre[2], diff[2][4], line[N];
    float lp[N] {}, sr = 48000.f, phase = 0, size = 1.f, preS = 1.f;
    void prepare(double s) {
        sr = (float)s; phase = 0;
        for (auto& p : pre) p.prepare((int)(sr * .3f));
        for (auto& c : diff) for (auto& d : c) d.prepare((int)(sr * .03f));
        for (auto& l : line) l.prepare((int)(sr * .25f));
        std::fill(lp, lp + N, 0.f);
    }
    void process(float inL, float inR, float& outL, float& outR, float sizeT, float decay,
                 float preMs, float dampHz, float diffusion, float depth, float rate) {
        static const float ms[N] { 29.7f, 37.1f, 41.1f, 43.7f, 53.3f, 61.9f, 71.3f, 79.9f };
        static const float ap[4] { 4.77f, 3.59f, 12.73f, 9.31f };
        size += .0002f * (sizeT - size);
        preS += .0005f * (preMs * .001f * sr + 2.f - preS);
        float in[2] { inL, inR };
        for (int c = 0; c < 2; ++c) {
            pre[c].push(in[c]);
            float x = pre[c].read(preS);
            for (int i = 0; i < 4; ++i) {
                const float g = .75f * diffusion;
                const float d = diff[c][i].read(ap[i] * (c ? 1.13f : 1.f) * .001f * sr);
                const float v = x - g * d;
                diff[c][i].push(v);
                x = d + g * v;
            }
            in[c] = x;
        }
        phase += rate / sr; if (phase >= 1.f) phase -= 1.f;
        const float damp = 1.f - std::exp(-juce::MathConstants<float>::twoPi * juce::jmin(dampHz, sr * .45f) / sr);
        float s[N];
        for (int i = 0; i < N; ++i) {
            const float len = ms[i] * size * .001f * sr;
            const float mod = depth * .0006f * sr * std::sin(juce::MathConstants<float>::twoPi * (phase + (float)i / N));
            const float x = line[i].read(len + mod);
            lp[i] += damp * (x - lp[i]);
            s[i] = lp[i] * std::pow(10.f, -3.f * len / (decay * sr));
        }
        outL = .5f * (s[0] - s[1] + s[2] - s[3] + s[4] - s[5] + s[6] - s[7]);
        outR = .5f * (s[0] + s[1] - s[2] - s[3] + s[4] + s[5] - s[6] - s[7]);
        for (int h = 1; h < N; h *= 2)              // Hadamard karıştırma
            for (int i = 0; i < N; i += 2 * h)
                for (int j = i; j < i + h; ++j) { const float a = s[j], b = s[j + h]; s[j] = a + b; s[j + h] = a - b; }
        for (int i = 0; i < N; ++i) line[i].push(s[i] * .35355339f + in[i & 1] * .5f);
    }
};

using Coeffs = std::array<std::array<float, 6>, 3>;
// low cut, orta bell, high cut
inline Coeffs eqCoeffs(double sr, float lc, float f, float db, float q, float hc) {
    using A = juce::dsp::IIR::ArrayCoefficients<float>;
    const float top = (float)sr * .45f;
    return { A::makeHighPass(sr, lc), A::makePeakFilter(sr, juce::jmin(f, top), q, juce::Decibels::decibelsToGain(db)),
             A::makeLowPass(sr, juce::jmin(hc, top)) };
}
struct Eq {
    juce::dsp::IIR::Filter<float> f[2][3];
    void set(const Coeffs& c) { for (auto& ch : f) for (int i = 0; i < 3; ++i) *ch[i].coefficients = c[(size_t)i]; }
    void reset() { for (auto& ch : f) for (auto& x : ch) x.reset(); }
    float run(int ch, float x) { for (auto& s : f[ch]) x = s.processSample(x); return x; }
};
