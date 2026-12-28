// Package kokoro runs Kokoro, a small open-weights text-to-speech model
// (https://github.com/hexgrad/kokoro), on github.com/ahmedtd/ml.
//
// It speaks phonemes, not text: they're in the International Phonetic
// Alphabet, with the additions of the misaki library
// (https://github.com/hexgrad/misaki), which the reference implementation
// converts text with.
package kokoro

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// SampleRate is the audio's, in Hz.
const SampleRate = 24000

// Repo is the model's name on Hugging Face.
const Repo = "hexgrad/Kokoro-82M"

// Model is a Kokoro model on an accelerator.  It must not be used
// concurrently.
type Model struct {
	Config *Config

	acc toolbox.Accelerator
	w   *weights
	fft *fourier
	// The mix of the source's harmonics; see source.
	mix     []float32
	mixBias float32

	// trace, if it isn't nil, is given intermediate values, for tests.
	trace func(name string, a *array.AF32)
}

// Open loads the model in dir, which has config.json and kokoro-v1_0.pth, as
// downloaded from Repo.
func Open(acc toolbox.Accelerator, dir string) (_ *Model, err error) {
	c, err := loadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	file, fh, err := openTorch(filepath.Join(dir, "kokoro-v1_0.pth"))
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	w := &weights{file: file, leaves: map[string]*autograd.Value{}, isLeaf: map[*autograd.Value]bool{}}
	m := &Model{Config: c, acc: acc, w: w, fft: newFourier(c.Generator.FFTSize)}

	// Building the graphs, of any length, reads all the weights.
	defer func() {
		switch e := recover().(type) {
		case nil:
		case weightError:
			m.Close()
			err = fmt.Errorf("%s: %w", fh.Name(), e.err)
		default:
			panic(e)
		}
	}()
	m.mix = w.read("decoder.module.generator.m_source.l_linear.weight", 1, harmonics).V
	m.mixBias = w.read("decoder.module.generator.m_source.l_linear.bias", 1).V[0]
	style, voice := autograd.Zeros(1, c.StyleDim), autograd.Zeros(1, c.StyleDim)
	d, text, durations := m.encode([]int{0, 0}, style)
	f0, energy, x := m.prosody([]float32{0, 1}, d, text, style, voice)
	har := autograd.Zeros(2*2*c.upsample()/c.Generator.HopSize+1, c.Generator.FFTSize+2)
	spec := m.generate(x, har, voice)
	if err := autograd.AllocateValues(acc, w.used(durations, f0, energy, spec)); err != nil {
		m.Close()
		return nil, err
	}
	for _, v := range w.leaves {
		if err := v.DropInit(); err != nil {
			m.Close()
			return nil, err
		}
	}
	w.file = nil
	return m, nil
}

// used returns the weights that roots depend on.
func (w *weights) used(roots ...*autograd.Value) []*autograd.Value {
	var out []*autograd.Value
	for _, v := range autograd.TopologicalSort(roots) {
		if w.isLeaf[v] {
			out = append(out, v)
		}
	}
	return out
}

// Close frees the model's memory on the accelerator.
func (m *Model) Close() {
	for v := range m.w.isLeaf {
		autograd.Release(v)
	}
}

// Options are Synthesize's options.
type Options struct {
	// Speed multiplies the speed of the speech; 0 means 1.
	Speed float64

	// Noise returns samples of a standard normal distribution, from which
	// the sounds of breath and unvoiced consonants are made.  It's by
	// default random.
	Noise func() float32
}

// Synthesize speaks phonemes in a voice, returning audio of SampleRate.
// Phonemes that aren't in the vocabulary are left out.  There must be at most
// Config.MaxPhonemes.
func (m *Model) Synthesize(phonemes string, voice *Voice, opts Options) ([]float32, error) {
	ids, _ := m.Config.Encode(phonemes)
	if len(ids) == 0 {
		return nil, errors.New("there are no phonemes to speak")
	}
	if n := m.Config.MaxPhonemes(); len(ids) > n {
		return nil, fmt.Errorf("%d phonemes are too many to speak at once; the most is %d", len(ids), n)
	}
	ref, err := voice.style(runes(phonemes))
	if err != nil {
		return nil, err
	}
	return m.synthesize(ids, ref, opts)
}

// graph evaluates a graph's roots, and frees what was allocated for it, other
// than weights, when it's closed.
type graph struct {
	m     *Model
	roots []*autograd.Value
}

func (m *Model) infer(roots ...*autograd.Value) (*graph, error) {
	g := &graph{m, roots}
	if err := autograd.Infer(m.acc, roots); err != nil {
		g.close()
		return nil, err
	}
	return g, nil
}

func (g *graph) close() {
	for _, v := range autograd.TopologicalSort(g.roots) {
		if !g.m.w.isLeaf[v] {
			autograd.Release(v)
		}
	}
}

// download returns a root's value.
func (g *graph) download(name string, v *autograd.Value) (*array.AF32, error) {
	a := array.MakeAF32(v.Shape...)
	if err := v.Get(a); err != nil {
		return nil, err
	}
	if g.m.trace != nil {
		g.m.trace(name, a)
	}
	return a, nil
}

// borrow returns a leaf for another graph with v's value.
func (m *Model) borrow(v *autograd.Value) (*autograd.Value, error) {
	leaf := autograd.Zeros(v.Shape...)
	return leaf, leaf.Borrow(m.acc, v.Y)
}

func (m *Model) synthesize(ids []int, ref []float32, opts Options) ([]float32, error) {
	c := m.Config
	if len(ref) != 2*c.StyleDim {
		return nil, fmt.Errorf("the voice's style has %d values, want %d", len(ref), 2*c.StyleDim)
	}
	speed := opts.Speed
	if speed == 0 {
		speed = 1
	}
	if !(speed > 0) || math.IsInf(speed, 0) {
		return nil, fmt.Errorf("invalid speed %v", speed)
	}
	noise := opts.Noise
	if noise == nil {
		noise = func() float32 { return float32(rand.NormFloat64()) }
	}
	// The first half is the voice's sound, and the second its manner.
	half := func(i int) *autograd.Value {
		return autograd.Concrete(&array.AF32{V: ref[i*c.StyleDim:][:c.StyleDim], Shape: []int{1, c.StyleDim}})
	}

	// The model wants a padding token, 0, at each end.
	padded := append(append([]int{0}, ids...), 0)
	d, text, durations := m.encode(padded, half(1))
	enc, err := m.infer(d, text, durations)
	if err != nil {
		return nil, err
	}
	defer enc.close()
	logits, err := enc.download("durations", durations)
	if err != nil {
		return nil, err
	}
	if m.trace != nil {
		enc.download("d", d)
		enc.download("text", text)
	}
	frames := frameTokens(logits, speed)

	dl, err := m.borrow(d)
	if err != nil {
		return nil, err
	}
	tl, err := m.borrow(text)
	if err != nil {
		return nil, err
	}
	f0, energy, x := m.prosody(frames, dl, tl, half(1), half(0))
	pro, err := m.infer(f0, energy, x)
	if err != nil {
		return nil, err
	}
	defer pro.close()
	pitch, err := pro.download("f0", f0)
	if err != nil {
		return nil, err
	}
	if m.trace != nil {
		pro.download("energy", energy)
		pro.download("x", x)
	}

	excitation := source(pitch.V, c.upsample(), m.mix, m.mixBias, noise)
	if m.trace != nil {
		a := array.MakeAF32(len(excitation), 1)
		for i, v := range excitation {
			a.V[i] = float32(v)
		}
		m.trace("source", a)
	}
	hop := c.Generator.HopSize
	rows, har := m.fft.spectrum(excitation, hop)
	harA := &array.AF32{V: har, Shape: []int{rows, 2 * m.fft.bins()}}
	if m.trace != nil {
		m.trace("har", harA)
	}

	xl, err := m.borrow(x)
	if err != nil {
		return nil, err
	}
	spec := m.generate(xl, autograd.Concrete(harA), half(0))
	gen, err := m.infer(spec)
	if err != nil {
		return nil, err
	}
	defer gen.close()
	s, err := gen.download("spec", spec)
	if err != nil {
		return nil, err
	}
	bins := m.fft.bins()
	for i, v := range s.V {
		if i%(2*bins) < bins {
			s.V[i] = float32(math.Exp(float64(v)))
		} else {
			s.V[i] = float32(math.Sin(float64(v)))
		}
	}
	return m.fft.inverse(s.V, hop), nil
}

// frameTokens returns the index of the token that each frame belongs to, given
// the logits of the tokens' durations.
func frameTokens(logits *array.AF32, speed float64) []float32 {
	n := logits.Shape[1]
	var frames []float32
	for t := range logits.Shape[0] {
		var sum float64
		for _, v := range logits.V[t*n:][:n] {
			sum += 1 / (1 + math.Exp(-float64(v)))
		}
		for range max(1, int(math.RoundToEven(sum/speed))) {
			frames = append(frames, float32(t))
		}
	}
	return frames
}
