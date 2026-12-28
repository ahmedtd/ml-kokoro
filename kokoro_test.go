package kokoro

import (
	"bytes"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/golden"
)

// modelDir returns $KOKORO_DIR, or the model in the Hugging Face cache, or
// skips the test if there's neither.
func modelDir(t testing.TB) string {
	t.Helper()
	if dir := os.Getenv("KOKORO_DIR"); dir != "" {
		return dir
	}
	dir, err := hfhub.Snapshot(Repo)
	if err != nil {
		t.Skipf("KOKORO_DIR isn't set, and %v", err)
	}
	return dir
}

// goldenNoise returns generate.py's noise.
func goldenNoise() func() float32 {
	i := 0
	return func() float32 {
		v := float64(i*7919%2003)/1001.5 - 1
		i++
		return float32(v)
	}
}

// generatorTolerance is for what the generator makes.  Its input has phases,
// which are ill-conditioned where the magnitude is small: changing the
// reference implementation's source by 1e-6 changes its own spec by 7e-4, and
// its audio by 6e-4, relative to their largest values.
const generatorTolerance = 5e-3

// complexRows turns rows of magnitudes and then phases into rows of real and
// then imaginary parts, as generate.py does.
func complexRows(a *array.AF32) *array.AF32 {
	out := array.MakeAF32(a.Shape...)
	n := a.Shape[1] / 2
	for i := range a.V {
		if i%(2*n) < n {
			sin, cos := math.Sincos(float64(a.V[i+n]))
			out.V[i], out.V[i+n] = float32(float64(a.V[i])*cos), float32(float64(a.V[i])*sin)
		}
	}
	return out
}

// TestMatchesReference compares every stage with the reference
// implementation.  Each stage's input is the last one's output, so errors
// accumulate, except that the source is made from the reference's f0.
func TestMatchesReference(t *testing.T) {
	dir := modelDir(t)
	ref := golden.Open(t, "testdata/golden.safetensors")
	style := golden.Read(t, ref, "style").V
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			m, err := Open(acc, dir)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			m.trace = func(name string, a *array.AF32) {
				rtol := 2e-5
				switch name {
				case "har":
					a = complexRows(a)
				case "spec":
					rtol = generatorTolerance
				}
				golden.CompareArray(t, ref, name, a, 0, rtol)
				if name == "f0" {
					// The source's phase sums f0, and so its errors.  Go on
					// from the reference's f0, to not count them again.
					copy(a.V, golden.Read(t, ref, name).V)
				}
			}
			ids, unknown := m.Config.Encode(ref.Metadata["phonemes"])
			if len(unknown) > 0 {
				t.Fatalf("unknown phonemes %q", string(unknown))
			}
			audio, err := m.synthesize(ids, style, Options{Noise: goldenNoise()})
			if err != nil {
				t.Fatal(err)
			}
			golden.CompareArray(t, ref, "audio", &array.AF32{V: audio, Shape: []int{len(audio)}}, 0, generatorTolerance)
		})
	}
}

// TestFourierRoundTrip checks that inverse inverts spectrum.
func TestFourierRoundTrip(t *testing.T) {
	x := make([]float64, 200)
	for i := range x {
		x[i] = math.Sin(float64(i)*0.3) + 0.1*float64(i%7)
	}
	f := newFourier(20)
	rows, spec := f.spectrum(x, 5)
	if rows != 41 {
		t.Errorf("%d rows, want 41", rows)
	}
	got := f.inverse(spec, 5)
	if len(got) != len(x) {
		t.Fatalf("%d samples, want %d", len(got), len(x))
	}
	for i, v := range got {
		if math.Abs(float64(v)-x[i]) > 1e-6 {
			t.Fatalf("sample %d is %v, want %v", i, v, x[i])
		}
	}
}

func TestFrameTokens(t *testing.T) {
	// Sigmoids of 0 are a half: durations of 1, 2.5
	// (rounded to even) and 0 (but at least 1) frames.
	const low, half, high = -100, 0, 100
	logits := &array.AF32{Shape: []int{3, 5}, V: []float32{
		half, half, low, low, low,
		high, high, half, low, low,
		low, low, low, low, low,
	}}
	for _, c := range []struct {
		speed float64
		want  []float32
	}{
		{1, []float32{0, 1, 1, 2}},
		{0.5, []float32{0, 0, 1, 1, 1, 1, 1, 2}},
	} {
		if got := frameTokens(logits, c.speed); !slices.Equal(got, c.want) {
			t.Errorf("at speed %v: %v, want %v", c.speed, got, c.want)
		}
	}
}

func TestEncode(t *testing.T) {
	c := &Config{Vocab: map[string]int{"a": 43, "ˈ": 156, " ": 16}}
	ids, unknown := c.Encode("ˈa #a")
	if !slices.Equal(ids, []int{156, 43, 16, 43}) || string(unknown) != "#" {
		t.Errorf("Encode gave %v, unknown %q", ids, string(unknown))
	}
}

func TestSynthesizeErrors(t *testing.T) {
	m := &Model{Config: &Config{Vocab: map[string]int{"a": 1}}}
	m.Config.BERT.MaxPositions = 6
	v := &Voice{styles: make([]float32, 3*256), n: 3, dim: 256}
	for phonemes, want := range map[string]string{
		"#":     "no phonemes",
		"aaaaa": "too many",
		"aaaa":  "no style",
	} {
		if _, err := m.Synthesize(phonemes, v, Options{}); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("Synthesize(%q) gave error %v, want %q", phonemes, err, want)
		}
	}
}

func TestWriteWAV(t *testing.T) {
	var b bytes.Buffer
	if err := WriteWAV(&b, []float32{0, 1, -2, 0.5}); err != nil {
		t.Fatal(err)
	}
	want := "RIFF\x2c\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\xc0\x5d\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00" +
		"data\x08\x00\x00\x00\x00\x00\xff\x7f\x01\x80\x00\x40"
	if b.String() != want {
		t.Errorf("wrote %q, want %q", b.String(), want)
	}
}
