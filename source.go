package kokoro

import (
	"math"
)

// The parts of the model that run on the host: they're cheap, and need
// float64's precision or functions that accelerators don't have.

const (
	harmonics       = 9
	voicedThreshold = 10 // Hz
	sineAmplitude   = 0.1
	voicedNoise     = 0.003
)

// source makes the excitation that the generator shapes into speech: a mix of
// sines at the pitch f0 and its harmonics where it's voiced, plus noise,
// which is louder where it isn't.  Each value of f0 lasts for upsample
// samples.  The mix has the given weights and bias.
func source(f0 []float32, upsample int, mix []float32, bias float32, noise func() float32) []float64 {
	// The phases are linear between the middles of f0's steps, in turns.
	var phase [harmonics][]float64
	for h := range phase {
		phase[h] = make([]float64, len(f0))
		var sum float64
		for i, f := range f0 {
			step := math.Mod(float64(f)*float64(h+1)/SampleRate, 1)
			if step < 0 {
				step++
			}
			sum += step
			phase[h][i] = sum * float64(upsample)
		}
	}
	out := make([]float64, len(f0)*upsample)
	for t := range out {
		at := (float64(t)+0.5)/float64(upsample) - 0.5
		at = min(max(at, 0), float64(len(f0)-1))
		i := int(at)
		j, frac := min(i+1, len(f0)-1), at-float64(i)
		voiced := f0[t/upsample] > voicedThreshold
		sum := float64(bias)
		for h := range phase {
			var v float64
			if voiced {
				turns := phase[h][i] + frac*(phase[h][j]-phase[h][i])
				v = sineAmplitude*math.Sin(2*math.Pi*(turns-math.Floor(turns))) + voicedNoise*float64(noise())
			} else {
				v = sineAmplitude / 3 * float64(noise())
			}
			sum += float64(mix[h]) * v
		}
		out[t] = math.Tanh(sum)
	}
	return out
}

// fourier has the tables for short Fourier transforms of size n, windowed by a
// Hann window.
type fourier struct {
	n        int
	window   []float64
	cos, sin []float64 // of i/n turns
}

func newFourier(n int) *fourier {
	f := &fourier{n: n}
	for i := range n {
		s, c := math.Sincos(2 * math.Pi * float64(i) / float64(n))
		f.window = append(f.window, 0.5-0.5*c)
		f.cos, f.sin = append(f.cos, c), append(f.sin, s)
	}
	return f
}

// bins is the number of frequencies in a spectrum.
func (f *fourier) bins() int { return f.n/2 + 1 }

// spectrum returns the magnitudes and phases of x's short-time spectrum, as
// torch.stft has it by default, with a frame centered on each hop'th sample,
// from the first, and x extended by reflection.  A row is a frame's
// magnitudes, and then its phases.
func (f *fourier) spectrum(x []float64, hop int) (rows int, out []float32) {
	bins := f.bins()
	rows = len(x)/hop + 1
	out = make([]float32, rows*2*bins)
	frame := make([]float64, f.n)
	for r := range rows {
		for i := range frame {
			at := r*hop - f.n/2 + i
			if at < 0 {
				at = -at
			}
			if at >= len(x) {
				at = 2*(len(x)-1) - at
			}
			frame[i] = x[at] * f.window[i]
		}
		row := out[r*2*bins:][:2*bins]
		for k := range bins {
			var re, im float64
			for i, v := range frame {
				re += v * f.cos[i*k%f.n]
				im -= v * f.sin[i*k%f.n]
			}
			if k == 0 || 2*k == f.n {
				im = 0 // exactly, so that the phase of a negative re is π
			}
			row[k] = float32(math.Hypot(re, im))
			row[bins+k] = float32(math.Atan2(im, re))
		}
	}
	return rows, out
}

// inverse is the inverse of spectrum, as torch.istft.
func (f *fourier) inverse(spec []float32, hop int) []float32 {
	bins := f.bins()
	rows := len(spec) / (2 * bins)
	sum := make([]float64, (rows-1)*hop+f.n)
	weight := make([]float64, len(sum))
	for r := range rows {
		row := spec[r*2*bins:][:2*bins]
		at := r * hop
		for k := range bins {
			mag := float64(row[k]) / float64(f.n)
			im, re := math.Sincos(float64(row[bins+k]))
			re, im = re*mag, im*mag
			if k == 0 || 2*k == f.n {
				im = 0
			} else {
				re, im = 2*re, 2*im // with the negative frequency
			}
			for i := range f.n {
				sum[at+i] += f.window[i] * (re*f.cos[i*k%f.n] - im*f.sin[i*k%f.n])
			}
		}
		for i, w := range f.window {
			weight[at+i] += w * w
		}
	}
	out := make([]float32, (rows-1)*hop)
	for i := range out {
		out[i] = float32(sum[i+f.n/2] / weight[i+f.n/2])
	}
	return out
}
