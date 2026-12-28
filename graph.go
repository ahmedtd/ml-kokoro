package kokoro

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// The model runs as three graphs.  The number of frames depends on the first
// one's result, and the third's input is computed on the host from the
// second's (see source.go).

// encode is the first graph.  Given T token IDs, it returns
//   - d (T, HiddenDim+StyleDim), what the prosody is predicted from;
//   - text (T, HiddenDim), what the sounds are decoded from; and
//   - durations (T, MaxDuration), logits whose sigmoids' sum is the token's
//     length in frames.
func (m *Model) encode(ids []int, style *autograd.Value) (d, text, durations *autograd.Value) {
	c, w := m.Config, m.w
	idv := array.MakeAF32(len(ids))
	for i, id := range ids {
		idv.V[i] = float32(id)
	}
	tokens := autograd.Concrete(idv)
	T := len(ids)

	d = w.linear("bert_encoder.module", m.bert(tokens), c.HiddenDim)
	styles := autograd.EmbeddingFrom(autograd.Zeros(T), style) // repeated T times
	d = autograd.Concat(1, d, styles)
	for i := range c.Layers {
		p := "predictor.module.text_encoder.lstms."
		d = w.biLSTM(fmt.Sprint(p, 2*i), d, c.HiddenDim)
		d = w.adaLayerNorm(fmt.Sprint(p, 2*i+1), d, style)
		d = autograd.Concat(1, d, styles)
	}
	durations = w.linear("predictor.module.duration_proj.linear_layer", w.biLSTM("predictor.module.lstm", d, c.HiddenDim), c.MaxDuration)

	text = autograd.EmbeddingFrom(tokens, w.get("text_encoder.module.embedding.weight", c.Tokens, c.HiddenDim))
	k := c.TextEncoderKernelSize
	for i := range c.Layers {
		p := fmt.Sprintf("text_encoder.module.cnn.%d", i)
		text = w.conv1d(p+".0", text, c.HiddenDim, k, convOpts{pad: (k - 1) / 2})
		text = leakyReLU(w.layerNorm(text, p+".1.gamma", p+".1.beta", normEps), 0.2)
	}
	text = w.biLSTM("text_encoder.module.lstm", text, c.HiddenDim)
	return d, text, durations
}

// bert is the ALBERT encoder: BERT whose layers all have the same weights.
func (m *Model) bert(tokens *autograd.Value) *autograd.Value {
	const eps = 1e-12
	c, w := m.Config.BERT, m.w
	T := tokens.Shape[0]
	embeddings := w.get("bert.module.embeddings.word_embeddings.weight", m.Config.Tokens, w.embeddingSize())
	E := embeddings.Shape[1]
	positions := w.get("bert.module.embeddings.position_embeddings.weight", c.MaxPositions, E)
	types := w.get("bert.module.embeddings.token_type_embeddings.weight", 2, E)

	x := autograd.Add(autograd.EmbeddingFrom(tokens, embeddings), autograd.Slice(positions, 0, 0, T))
	x = autograd.Add(x, autograd.Reshape(autograd.Slice(types, 0, 0, 1), E))
	x = w.layerNorm(x, "bert.module.embeddings.LayerNorm.weight", "bert.module.embeddings.LayerNorm.bias", eps)
	x = w.linear("bert.module.encoder.embedding_hidden_mapping_in", x, c.HiddenSize)

	const p = "bert.module.encoder.albert_layer_groups.0.albert_layers.0."
	scale := float32(1 / math.Sqrt(float64(c.HiddenSize/c.Heads)))
	for range c.Layers {
		in := func(name string) *autograd.Value {
			return autograd.Reshape(w.linear(p+"attention."+name, x, c.HiddenSize), 1, T, c.HiddenSize)
		}
		y := autograd.Attention(in("query"), in("key"), in("value"), c.Heads, scale, nil)
		y = w.linear(p+"attention.dense", autograd.Reshape(y, T, c.HiddenSize), c.HiddenSize)
		x = w.layerNorm(autograd.Add(x, y), p+"attention.LayerNorm.weight", p+"attention.LayerNorm.bias", eps)
		y = autograd.Activate(act.GELUTanh, w.linear(p+"ffn", x, c.Intermediate))
		y = w.linear(p+"ffn_output", y, c.HiddenSize)
		x = w.layerNorm(autograd.Add(y, x), p+"full_layer_layer_norm.weight", p+"full_layer_layer_norm.bias", eps)
	}
	return x
}

// embeddingSize is the width of ALBERT's embeddings, which the config leaves
// out since it's ALBERT's default.
func (w *weights) embeddingSize() int { return 128 }

// prosody is the second graph.  frames holds the index of the token that each
// of F frames belongs to, and d and text are encode's.  It returns
//   - f0 (2F, 1), the pitch in Hz;
//   - energy (2F, 1); and
//   - x (2F, UpsampleInitialChannel), the generator's input.
func (m *Model) prosody(frames []float32, d, text, style, voice *autograd.Value) (f0, energy, x *autograd.Value) {
	c, w := m.Config, m.w
	H := c.HiddenDim
	at := autograd.Concrete(&array.AF32{V: frames, Shape: []int{len(frames)}})

	shared := w.biLSTM("predictor.module.shared", autograd.EmbeddingFrom(at, d), H)
	curve := func(name string) *autograd.Value {
		p := "predictor.module." + name
		y := w.resBlock(p+".0", shared, style, H, false)
		y = w.resBlock(p+".1", y, style, H/2, true)
		y = w.resBlock(p+".2", y, style, H/2, false)
		return w.conv1d(p+"_proj", y, 1, 1, convOpts{plain: true})
	}
	f0, energy = curve("F0"), curve("N")

	const p = "decoder.module."
	asr := autograd.EmbeddingFrom(at, text)
	down := convOpts{stride: 2, pad: 1}
	f, n := w.conv1d(p+"F0_conv", f0, 1, 3, down), w.conv1d(p+"N_conv", energy, 1, 3, down)
	x = w.resBlock(p+"encode", autograd.Concat(1, asr, f, n), voice, 1024, false)
	res := w.conv1d(p+"asr_res.0", asr, 64, 1, convOpts{})
	for i := range 4 {
		out := 1024
		if i == 3 {
			out = c.Generator.UpsampleInitialChannel
		}
		x = w.resBlock(fmt.Sprintf("%sdecode.%d", p, i), autograd.Concat(1, x, res, f, n), voice, out, i == 3)
	}
	return f0, energy, x
}

// generate is the third graph.  x is prosody's, and har (N, FFTSize+2) the
// spectrum of the source (see source).  It returns the log magnitudes and
// (before a sine) phases of the spectrum of the audio, of the same shape.
func (m *Model) generate(x, har, voice *autograd.Value) *autograd.Value {
	g, w := m.Config.Generator, m.w
	const p = "decoder.module.generator."
	C := g.UpsampleInitialChannel
	for i, rate := range g.UpsampleRates {
		C /= 2
		last := i == len(g.UpsampleRates)-1
		var src *autograd.Value
		name := fmt.Sprintf("%snoise_convs.%d", p, i)
		k := 11
		if last {
			src = w.conv1d(name, har, C, 1, convOpts{plain: true})
		} else {
			k = 7
			r := 1
			for _, next := range g.UpsampleRates[i+1:] {
				r *= next
			}
			src = w.conv1d(name, har, C, 2*r, convOpts{plain: true, stride: r, pad: (r + 1) / 2})
		}
		src = w.snakeBlock(fmt.Sprintf("%snoise_res.%d", p, i), src, voice, k, []int{1, 3, 5})

		ks := g.UpsampleKernelSizes[i]
		x = w.convTranspose1d(fmt.Sprintf("%sups.%d", p, i), leakyReLU(x, 0.1), C, ks, rate, (ks-rate)/2)
		if last {
			// Pad the start by reflection.
			x = autograd.Concat(0, autograd.Slice(x, 0, 1, 1), x)
		}
		x = autograd.Add(x, src)

		var sum *autograd.Value
		for j, k := range g.ResblockKernelSizes {
			y := w.snakeBlock(fmt.Sprintf("%sresblocks.%d", p, i*len(g.ResblockKernelSizes)+j), x, voice, k, g.ResblockDilationSizes[j])
			if sum == nil {
				sum = y
			} else {
				sum = autograd.Add(sum, y)
			}
		}
		x = autograd.Mul(sum, scalar(1/float32(len(g.ResblockKernelSizes))))
	}
	return w.conv1d(p+"conv_post", leakyReLU(x, 0.01), g.FFTSize+2, 7, convOpts{pad: 3})
}
