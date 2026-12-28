package kokoro

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/conv"
)

// The model's layers.  Every sequence is (T, C), unlike PyTorch's (1, C, T),
// and the style s is (1, StyleDim).

func scalar(v float32) *autograd.Value {
	return autograd.Concrete(&array.AF32{V: []float32{v}, Shape: []int{}})
}

func (w *weights) linear(name string, x *autograd.Value, out int) *autograd.Value {
	in := x.Shape[len(x.Shape)-1]
	return autograd.Linear(x, w.get(name+".weight", out, in), w.get(name+".bias", out))
}

func (w *weights) layerNorm(x *autograd.Value, weight, bias string, eps float32) *autograd.Value {
	c := x.Shape[len(x.Shape)-1]
	return autograd.LayerNorm(x, w.get(weight, c), w.get(bias, c), eps)
}

// leakyReLU is x where it's positive, and slope*x elsewhere.
func leakyReLU(x *autograd.Value, slope float32) *autograd.Value {
	return autograd.Add(autograd.Mul(autograd.ReLUValue(x), scalar(1-slope)), autograd.Mul(x, scalar(slope)))
}

// convOpts are the options of a conv1d that aren't its usual ones.
type convOpts struct {
	stride, pad, dilation int
	plain                 bool // no weight normalization
	noBias                bool
}

// conv1d is a Conv1d with out channels and a kernel of k steps.  Its zero
// options are a stride and dilation of 1, and no padding.
func (w *weights) conv1d(name string, x *autograd.Value, out, k int, o convOpts) *autograd.Value {
	T, C := x.Shape[0], x.Shape[1]
	kernel := w.conv(name, !o.plain, out, C, k)
	bias := autograd.Zeros(out)
	if !o.noBias {
		bias = w.get(name+".bias", out)
	}
	stride, d := max(o.stride, 1), max(o.dilation, 1)
	if d == 1 {
		y := autograd.Conv2D(autograd.Reshape(x, 1, T, 1, C), kernel, bias, conv.Params{StrideH: stride, StrideW: 1, PadH: o.pad})
		return autograd.Reshape(y, y.Shape[1], out)
	}
	// A dilated convolution takes every dth step.  Laid out in rows of d,
	// those are a column, so it's an ordinary convolution down the columns.
	if stride != 1 || o.pad%d != 0 {
		panic(fmt.Sprintf("conv1d: dilation %d with stride %d and padding %d isn't supported", d, stride, o.pad))
	}
	rows := (T + d - 1) / d
	if n := rows*d - T; n > 0 {
		x = autograd.Concat(0, x, autograd.Zeros(n, C))
	}
	y := autograd.Conv2D(autograd.Reshape(x, 1, rows, d, C), kernel, bias, conv.Params{StrideH: 1, StrideW: 1, PadH: o.pad / d})
	steps := y.Shape[1] * d
	y = autograd.Reshape(y, steps, out)
	if want := T + 2*o.pad - d*(k-1); want != steps {
		y = autograd.Slice(y, 0, 0, want)
	}
	return y
}

// convTranspose1d is a weight-normalized ConvTranspose1d.
func (w *weights) convTranspose1d(name string, x *autograd.Value, out, k, stride, pad int) *autograd.Value {
	T, C := x.Shape[0], x.Shape[1]
	y := autograd.ConvTranspose2D(autograd.Reshape(x, 1, T, 1, C), w.conv(name, true, C, out, k), w.get(name+".bias", out),
		conv.Params{StrideH: stride, StrideW: 1, PadH: pad}, 0, 0)
	return autograd.Reshape(y, y.Shape[1], out)
}

// upsample2x repeats each step.
func upsample2x(x *autograd.Value) *autograd.Value {
	return interleave(x, x)
}

// interleave alternates the steps of a and b.
func interleave(a, b *autograd.Value) *autograd.Value {
	T, C := a.Shape[0], a.Shape[1]
	return autograd.Reshape(autograd.Concat(1, a, b), 2*T, C)
}

// depthwiseUpsample2x is a weight-normalized ConvTranspose1d that doesn't mix
// channels, with a kernel of 3, a stride of 2, and padding and output padding
// of 1.  Each input step t adds the kernel to output steps 2t-1, 2t and 2t+1.
func (w *weights) depthwiseUpsample2x(name string, x *autograd.Value) *autograd.Value {
	T, C := x.Shape[0], x.Shape[1]
	kernel := w.leaf(name+".weight", func() *array.AF32 {
		v := w.weightNorm(name, C, 1, 3)
		out := array.MakeAF32(3, C)
		for c := range C {
			for k := range 3 {
				out.V[k*C+c] = v.V[c*3+k]
			}
		}
		return out
	})
	k := func(i int) *autograd.Value { return autograd.Reshape(autograd.Slice(kernel, 0, i, 1), C) }
	after := autograd.Zeros(1, C)
	if T > 1 {
		after = autograd.Concat(0, autograd.Slice(x, 0, 1, T-1), after)
	}
	even := autograd.Mul(x, k(1))
	odd := autograd.Add(autograd.Mul(x, k(2)), autograd.Mul(after, k(0)))
	return autograd.Add(interleave(even, odd), w.get(name+".bias", C))
}

// biLSTM is a bidirectional LSTM with out/2 units in each direction.
func (w *weights) biLSTM(name string, x *autograd.Value, out int) *autograd.Value {
	in, h := x.Shape[1], out/2
	var ys []*autograd.Value
	for _, suffix := range []string{"_l0", "_l0_reverse"} {
		bias := w.leaf(name+".bias"+suffix, func() *array.AF32 {
			b, hh := w.read(name+".bias_ih"+suffix, 4*h), w.read(name+".bias_hh"+suffix, 4*h)
			for i, v := range hh.V {
				b.V[i] += v
			}
			return b
		})
		ys = append(ys, autograd.LSTM(x, w.get(name+".weight_ih"+suffix, 4*h, in), w.get(name+".weight_hh"+suffix, 4*h, h), bias, suffix != "_l0"))
	}
	return autograd.Concat(1, ys...)
}

// styled scales and shifts x's channels by amounts that depend on the style.
func (w *weights) styled(name string, x, s *autograd.Value) *autograd.Value {
	C := x.Shape[1]
	h := autograd.Reshape(w.linear(name+".fc", s, 2*C), 2, C)
	gamma := autograd.Reshape(autograd.Slice(h, 0, 0, 1), C)
	beta := autograd.Reshape(autograd.Slice(h, 0, 1, 1), C)
	return autograd.Add(autograd.Mul(x, autograd.Add(gamma, scalar(1))), beta)
}

const normEps = 1e-5

// adaIN normalizes each channel over time, and then styles it.
func (w *weights) adaIN(name string, x, s *autograd.Value) *autograd.Value {
	x = autograd.Permute(autograd.Normalize(autograd.Permute(x, 1, 0), normEps, true), 1, 0)
	return w.styled(name, x, s)
}

// adaLayerNorm normalizes each step over its channels, and then styles them.
func (w *weights) adaLayerNorm(name string, x, s *autograd.Value) *autograd.Value {
	return w.styled(name, autograd.Normalize(x, normEps, true), s)
}

// snake is the activation x + sin²(αx)/α, with an α for each channel.
func (w *weights) snake(name string, x *autograd.Value) *autograd.Value {
	C := x.Shape[1]
	load := func() *array.AF32 { return array.AF32Reshape(w.read(name, 1, C, 1), C) }
	alpha := w.leaf(name, load)
	inverse := w.leaf(name+" inverse", func() *array.AF32 {
		a := load()
		for i, v := range a.V {
			a.V[i] = 1 / v
		}
		return a
	})
	sin := autograd.Activate(act.Sin, autograd.Mul(x, alpha))
	return autograd.Add(x, autograd.Mul(autograd.Mul(sin, sin), inverse))
}

// resBlock is AdainResBlk1d: a residual block of two convolutions, that also
// doubles the steps if upsample is set.
func (w *weights) resBlock(name string, x, s *autograd.Value, out int, upsample bool) *autograd.Value {
	y := leakyReLU(w.adaIN(name+".norm1", x, s), 0.2)
	if upsample {
		y = w.depthwiseUpsample2x(name+".pool", y)
	}
	y = w.conv1d(name+".conv1", y, out, 3, convOpts{pad: 1})
	y = leakyReLU(w.adaIN(name+".norm2", y, s), 0.2)
	y = w.conv1d(name+".conv2", y, out, 3, convOpts{pad: 1})

	if upsample {
		x = upsample2x(x)
	}
	if x.Shape[1] != out {
		x = w.conv1d(name+".conv1x1", x, out, 1, convOpts{noBias: true})
	}
	return autograd.Mul(autograd.Add(y, x), scalar(0.70710678))
}

// snakeBlock is AdaINResBlock1: residual pairs of convolutions, the first of
// each pair dilated.
func (w *weights) snakeBlock(name string, x, s *autograd.Value, k int, dilations []int) *autograd.Value {
	C := x.Shape[1]
	for i, d := range dilations {
		y := w.adaIN(fmt.Sprintf("%s.adain1.%d", name, i), x, s)
		y = w.snake(fmt.Sprintf("%s.alpha1.%d", name, i), y)
		y = w.conv1d(fmt.Sprintf("%s.convs1.%d", name, i), y, C, k, convOpts{pad: d * (k - 1) / 2, dilation: d})
		y = w.adaIN(fmt.Sprintf("%s.adain2.%d", name, i), y, s)
		y = w.snake(fmt.Sprintf("%s.alpha2.%d", name, i), y)
		y = w.conv1d(fmt.Sprintf("%s.convs2.%d", name, i), y, C, k, convOpts{pad: (k - 1) / 2})
		x = autograd.Add(y, x)
	}
	return x
}
