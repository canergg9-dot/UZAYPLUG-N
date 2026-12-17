#include <juce_audio_utils/juce_audio_utils.h>
#include "DSP.h"
using APVTS = juce::AudioProcessorValueTreeState;

struct P { const char* id; const char* name; float lo, hi, def, mid; const char* unit; };
static const P params[] {
 {"size","Boyut",.4f,2.5f,1.2f,1.2f,""}, {"decay","Kuyruk",.2f,15,2.2f,2.5f," s"}, {"pre","Pre-Delay",0,250,25,60," ms"},
 {"damp","Damping",1000,20000,8000,5000," Hz"}, {"diff","Yayılım",0,1,.8f,.5f,""}, {"depth","Mod Derinlik",0,1,.3f,.5f,""},
 {"rate","Mod Hız",.05f,5,.6f,.8f," Hz"}, {"width","Genişlik",0,2,1,1,""}, {"rlev","Reverb Seviye",-60,6,-14,-18," dB"},
 {"rlc","R Low Cut",20,1000,180,150," Hz"}, {"rf","R Orta Frek",100,10000,1500,1000," Hz"}, {"rg","R Orta Gain",-15,15,0,0," dB"},
 {"rq","R Orta Q",.2f,8,.8f,1,""}, {"rhc","R High Cut",1000,20000,11000,5000," Hz"},
 {"time","Süre",20,2000,375,400," ms"}, {"fb","Feedback",0,.95f,.35f,.47f,""}, {"dlev","Delay Seviye",-60,6,-16,-18," dB"},
 {"send","Delay > Reverb",0,1,.2f,.5f,""},
 {"dlc","D Low Cut",20,1000,250,150," Hz"}, {"df","D Orta Frek",100,10000,1200,1000," Hz"}, {"dg","D Orta Gain",-15,15,0,0," dB"},
 {"dq","D Orta Q",.2f,8,.8f,1,""}, {"dhc","D High Cut",1000,20000,6000,5000," Hz"},
 {"dry","Kuru Ses",-60,6,0,-12," dB"}, {"duck","Ducking",0,1,0,.5f,""}, {"out","Çıkış",-24,12,0,-6," dB"} };
static const juce::StringArray divNames { "1/2", "1/4.", "1/4", "1/8.", "1/4T", "1/8", "1/8T", "1/16" };
static const float divBeats[] { 2, 1.5f, 1, .75f, 2.f/3, .5f, 1.f/3, .25f };

static APVTS::ParameterLayout layout() {
    APVTS::ParameterLayout l;
    for (auto& p : params) {
        juce::NormalisableRange<float> r(p.lo, p.hi);
        if (p.mid > p.lo && p.mid < p.hi) r.setSkewForCentre(p.mid);
        const juce::String unit = juce::String::fromUTF8(p.unit);
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{p.id,1}, juce::String::fromUTF8(p.name), r, p.def,
              juce::AudioParameterFloatAttributes().withStringFromValueFunction([unit](float v, int) {
                  return juce::String(v, std::abs(v) < 100 ? 2 : 0) + unit; })));
    }
    l.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"sync",1}, "Tempo Sync", true));
    l.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"ping",1}, "Ping-Pong", false));
    l.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{"div",1}, "Nota", divNames, 2));
    return l;
}
static Coeffs coeffsFor(APVTS& s, double sr, const juce::String& p) {
    auto v = [&](const char* n) { return s.getRawParameterValue(p + n)->load(); };
    return eqCoeffs(sr, v("lc"), v("f"), v("g"), v("q"), v("hc"));
}

struct Proc : juce::AudioProcessor {
    APVTS state { *this, nullptr, "S", layout() };
    Reverb rev; Eq revEq, dlyEq; Line dl[2];
    float sr = 48000, time = 18000, env = 0, fbS[2] {};
    juce::SmoothedValue<float> gDry, gRev, gDly, gOut;
    Proc() : AudioProcessor(BusesProperties().withInput("In", juce::AudioChannelSet::stereo())
                                             .withOutput("Out", juce::AudioChannelSet::stereo())) {}
    float v(const char* id) { return state.getRawParameterValue(id)->load(); }
    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        return b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo()
            && (b.getMainInputChannelSet() == juce::AudioChannelSet::stereo() || b.getMainInputChannelSet() == juce::AudioChannelSet::mono());
    }
    void prepareToPlay(double s, int) override {
        sr = (float)s; rev.prepare(s); env = 0; fbS[0] = fbS[1] = 0;
        for (auto& d : dl) d.prepare((int)(sr * 4.f));
        revEq.set(coeffsFor(state, s, "r")); dlyEq.set(coeffsFor(state, s, "d"));
        revEq.reset(); dlyEq.reset();
        for (auto* g : { &gDry, &gRev, &gDly, &gOut }) g->reset(s, .03);
        time = v("time") * .001f * sr;
    }
    void releaseResources() override {}
    void processBlock(juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals nd;
        revEq.set(coeffsFor(state, sr, "r")); dlyEq.set(coeffsFor(state, sr, "d"));
        auto gain = [&](const char* id) { const float d = v(id); return d <= -59.9f ? 0.f : juce::Decibels::decibelsToGain(d); };
        gDry.setTargetValue(gain("dry")); gRev.setTargetValue(gain("rlev"));
        gDly.setTargetValue(gain("dlev")); gOut.setTargetValue(gain("out"));
        float target = v("time") * .001f * sr;
        if (v("sync") > .5f) {
            double bpm = 120;
            if (auto* ph = getPlayHead()) if (auto pos = ph->getPosition()) if (auto t = pos->getBpm()) bpm = *t;
            target = (float)(60.0 / juce::jmax(20.0, bpm)) * divBeats[(int)v("div")] * sr;
        }
        const bool ping = v("ping") > .5f, mono = getTotalNumInputChannels() == 1;
        const float fb = v("fb"), send = v("send"), duck = v("duck"), width = v("width");
        const float size = v("size"), decay = v("decay"), pre = v("pre"), damp = v("damp"),
                    diff = v("diff"), depth = v("depth"), rate = v("rate");
        float* L = buf.getWritePointer(0); float* R = buf.getWritePointer(1);
        const float rel = std::exp(-1.f / (.25f * sr)), att = std::exp(-1.f / (.005f * sr));
        for (int n = 0; n < buf.getNumSamples(); ++n) {
            const float l = L[n], r = mono ? l : R[n];
            time += .0003f * (target - time);
            float a = dl[0].read(time), b = dl[1].read(time);
            a = dlyEq.run(0, a); b = dlyEq.run(1, b);
            fbS[0] = std::tanh((ping ? b : a) * fb);   // yumuşak doyum, patlamayı önler
            fbS[1] = std::tanh((ping ? a : b) * fb);
            dl[0].push((ping ? .5f * (l + r) : l) + fbS[0]);
            dl[1].push((ping ? 0.f : r) + fbS[1]);
            float wl, wr;
            rev.process(l + a * send, r + b * send, wl, wr, size, decay, pre, damp, diff, depth, rate);
            wl = revEq.run(0, wl); wr = revEq.run(1, wr);
            const float m = .5f * (wl + wr), s = .5f * (wl - wr) * width;
            const float peak = juce::jmax(std::abs(l), std::abs(r));
            const float c = peak > env ? att : rel; env = c * env + (1 - c) * peak;
            const float dk = 1.f - duck * juce::jmin(1.f, env * 4.f);
            const float dry = gDry.getNextValue(), rg = gRev.getNextValue() * dk, dg = gDly.getNextValue() * dk, o = gOut.getNextValue();
            L[n] = (l * dry + (m + s) * rg + a * dg) * o;
            R[n] = (r * dry + (m - s) * rg + b * dg) * o;
        }
    }
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "VokalUzay"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 20; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& m) override { if (auto x = state.copyState().createXml()) copyXmlToBinary(*x, m); }
    void setStateInformation(const void* d, int n) override {
        if (auto x = getXmlFromBinary(d, n)) state.replaceState(juce::ValueTree::fromXml(*x));
    }
};

struct Curve : juce::Component {
    APVTS& s; juce::String p; juce::Colour col;
    Curve(APVTS& a, const char* pre, juce::Colour c) : s(a), p(pre), col(c) {}
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff0d0e12));
        g.setColour(juce::Colours::white.withAlpha(.15f));
        g.drawHorizontalLine(getHeight() / 2, 0, (float)getWidth());
        const auto co = coeffsFor(s, 48000, p);
        juce::dsp::IIR::Coefficients<float> f[3];
        for (int i = 0; i < 3; ++i) f[i] = co[(size_t)i];
        juce::Path path;
        for (int x = 0; x < getWidth(); ++x) {
            const double hz = 20.0 * std::pow(1000.0, x / (double)getWidth());
            double m = 1; for (auto& c : f) m *= c.getMagnitudeForFrequency(hz, 48000);
            const float y = getHeight() * (.5f - (float)juce::Decibels::gainToDecibels(m) / 40.f);
            x == 0 ? path.startNewSubPath(0, y) : path.lineTo((float)x, y);
        }
        g.setColour(col); g.strokePath(path, juce::PathStrokeType(2.f));
    }
};

struct Editor : juce::AudioProcessorEditor, juce::Timer {
    struct Knob { juce::Slider s { juce::Slider::RotaryHorizontalVerticalDrag, juce::Slider::TextBoxBelow };
                  juce::Label l; std::unique_ptr<APVTS::SliderAttachment> a; };
    juce::OwnedArray<Knob> knobs; Curve rc, dc;
    juce::ToggleButton sync { "Tempo Sync" }, ping { "Ping-Pong" }; juce::ComboBox div;
    std::unique_ptr<APVTS::ButtonAttachment> sa, pa; std::unique_ptr<APVTS::ComboBoxAttachment> da;
    Editor(Proc& p) : AudioProcessorEditor(p), rc(p.state, "r", juce::Colour(0xff5ad1ff)), dc(p.state, "d", juce::Colour(0xffffb347)) {
        for (auto& q : params) {
            auto* k = knobs.add(new Knob);
            k->l.setText(juce::String::fromUTF8(q.name), juce::dontSendNotification);
            k->l.setJustificationType(juce::Justification::centred);
            k->s.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 80, 18);
            const bool isDelay = juce::String(q.id).startsWithChar('d') && juce::String(q.id) != "decay" && juce::String(q.id) != "damp" && juce::String(q.id) != "diff" && juce::String(q.id) != "depth";
            k->s.setColour(juce::Slider::rotarySliderFillColourId, juce::Colour(isDelay ? 0xffffb347 : 0xff5ad1ff));
            k->a = std::make_unique<APVTS::SliderAttachment>(p.state, q.id, k->s);
            addAndMakeVisible(k->s); addAndMakeVisible(k->l);
        }
        div.addItemList(divNames, 1);
        for (juce::Component* c : std::initializer_list<juce::Component*> { &rc, &dc, &sync, &ping, &div }) addAndMakeVisible(c);
        sa = std::make_unique<APVTS::ButtonAttachment>(p.state, "sync", sync);
        pa = std::make_unique<APVTS::ButtonAttachment>(p.state, "ping", ping);
        da = std::make_unique<APVTS::ComboBoxAttachment>(p.state, "div", div);
        setSize(960, 700); startTimerHz(20);
    }
    void timerCallback() override { rc.repaint(); dc.repaint(); }
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff17191f)); g.setColour(juce::Colours::white); g.setFont(16.f);
        const char* t[] { "REVERB", "REVERB EQ", "DELAY", "DELAY EQ", "GENEL" };
        const int y[] { 8, 148, 288, 428, 568 };
        for (int i = 0; i < 5; ++i) g.drawText(t[i], 16, y[i], 200, 20, juce::Justification::left);
    }
    void place(int from, int count, int y) {
        for (int i = 0; i < count; ++i) {
            auto* k = knobs[from + i]; const int x = 12 + i * 104;
            k->l.setBounds(x, y, 104, 18); k->s.setBounds(x, y + 18, 104, 96);
        }
    }
    void resized() override {
        place(0, 9, 30); place(9, 5, 170); rc.setBounds(545, 170, 400, 112);
        place(14, 4, 310); sync.setBounds(450, 320, 130, 26); ping.setBounds(450, 355, 130, 26); div.setBounds(600, 320, 110, 28);
        place(18, 5, 450); dc.setBounds(545, 450, 400, 112);
        place(23, 3, 586);
    }
};
juce::AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
