package g2p

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/act"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// GuesserRepo is the name on Hugging Face of the model that OpenGuesser reads.
const GuesserRepo = "PeterReid/graphemes_to_phonemes_en_us"

// NetGuesser is a small BART, a transformer that writes a word's phonemes
// given its letters.  It must not be used concurrently.
type NetGuesser struct {
	net     *net
	w       map[string]*autograd.Value
	size    int // of the hidden states
	context int // the most tokens of a word, or of phonemes
	letters map[rune]int
	symbols []rune
	cache   map[string]string
}

const (
	startToken   = 1
	endToken     = 2
	unknownToken = 3 // and those before it are special
)

// OpenGuesser loads the model in dir, which has config.json and
// model.safetensors, as downloaded from GuesserRepo.
func OpenGuesser(acc toolbox.Accelerator, dir string) (*NetGuesser, error) {
	b, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var c struct {
		ModelType     string `json:"model_type"`
		Size          int    `json:"d_model"`
		FFN           int    `json:"encoder_ffn_dim"`
		DecoderFFN    int    `json:"decoder_ffn_dim"`
		Heads         int    `json:"encoder_attention_heads"`
		DecoderHeads  int    `json:"decoder_attention_heads"`
		Layers        int    `json:"encoder_layers"`
		DecoderLayers int    `json:"decoder_layers"`
		Activation    string `json:"activation_function"`
		Context       int    `json:"max_position_embeddings"`
		Vocab         int    `json:"vocab_size"`
		Graphemes     string `json:"grapheme_chars"`
		Phonemes      string `json:"phoneme_chars"`
	}
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("%s/config.json: %w", dir, err)
	}
	if c.ModelType != "bart" || c.Activation != "gelu" || c.Heads != 1 || c.DecoderHeads != 1 || c.Layers != 1 || c.DecoderLayers != 1 ||
		c.Size <= 0 || c.FFN <= 0 || c.DecoderFFN <= 0 || c.Context < 3 || c.Vocab <= unknownToken {
		return nil, fmt.Errorf("%s: this isn't a kind of model that's supported", dir)
	}
	fh, err := os.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	f, err := array.OpenSafeTensors(fh)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", fh.Name(), err)
	}

	g := &NetGuesser{size: c.Size, context: c.Context, w: map[string]*autograd.Value{}, letters: map[rune]int{}, symbols: []rune(c.Phonemes), cache: map[string]string{}}
	for i, r := range []rune(c.Graphemes) {
		g.letters[r] = i
	}
	if len([]rune(c.Graphemes)) > c.Vocab {
		return nil, fmt.Errorf("%s: there are more letters than tokens", dir)
	}
	var weights []*autograd.Value
	get := func(name string, shape ...int) {
		if err != nil {
			return
		}
		var a *array.AF32
		if a, err = f.ReadAF32(name); err != nil {
			return
		}
		if name == "final_logits_bias" && len(a.V) == c.Vocab {
			a = array.AF32Reshape(a, c.Vocab)
		}
		if !slices.Equal(a.Shape, shape) {
			err = fmt.Errorf("tensor %s has shape %v, want %v", name, a.Shape, shape)
			return
		}
		g.w[name] = autograd.Concrete(a)
		weights = append(weights, g.w[name])
	}
	norm := func(name string) { get(name+".weight", c.Size); get(name+".bias", c.Size) }
	linear := func(name string, in, out int) { get(name+".weight", out, in); get(name+".bias", out) }
	get("model.shared.weight", c.Vocab, c.Size)
	get("final_logits_bias", c.Vocab)
	for _, side := range []struct {
		name      string
		attention []string
		ffn       int
	}{{"encoder", []string{"self_attn"}, c.FFN}, {"decoder", []string{"self_attn", "encoder_attn"}, c.DecoderFFN}} {
		p := "model." + side.name
		get(p+".embed_positions.weight", c.Context+positionOffset, c.Size)
		norm(p + ".layernorm_embedding")
		p += ".layers.0."
		for _, a := range side.attention {
			for _, proj := range []string{"q_proj", "k_proj", "v_proj", "out_proj"} {
				linear(p+a+"."+proj, c.Size, c.Size)
			}
			norm(p + a + "_layer_norm")
		}
		linear(p+"fc1", c.Size, side.ffn)
		linear(p+"fc2", side.ffn, c.Size)
		norm(p + "final_layer_norm")
	}
	if err != nil {
		return nil, fmt.Errorf("%s: %w", fh.Name(), err)
	}
	if g.net, err = newNet(acc, weights); err != nil {
		return nil, err
	}
	return g, nil
}

// Close frees the model's memory on the accelerator.
func (g *NetGuesser) Close() { g.net.close() }

// positionOffset is how far BART's position embeddings are from the start of
// their table.
const positionOffset = 2

func (g *NetGuesser) linear(name string, x *autograd.Value) *autograd.Value {
	return autograd.Linear(x, g.w[name+".weight"], g.w[name+".bias"])
}

func (g *NetGuesser) norm(name string, x *autograd.Value) *autograd.Value {
	return autograd.LayerNorm(x, g.w[name+".weight"], g.w[name+".bias"], 1e-5)
}

func (g *NetGuesser) embed(side string, tokens []int) *autograd.Value {
	ids := array.MakeAF32(len(tokens))
	for i, t := range tokens {
		ids.V[i] = float32(t)
	}
	x := autograd.EmbeddingFrom(autograd.Concrete(ids), g.w["model.shared.weight"])
	x = autograd.Add(x, autograd.Slice(g.w["model."+side+".embed_positions.weight"], 0, positionOffset, len(tokens)))
	return g.norm("model."+side+".layernorm_embedding", x)
}

// attend adds to x its attention to y.
func (g *NetGuesser) attend(name string, x, y, mask *autograd.Value) *autograd.Value {
	in := func(proj string, v *autograd.Value) *autograd.Value {
		return autograd.Reshape(g.linear(name+"."+proj, v), 1, v.Shape[0], g.size)
	}
	h := autograd.Attention(in("q_proj", x), in("k_proj", y), in("v_proj", y), 1, float32(1/math.Sqrt(float64(g.size))), mask)
	h = g.linear(name+".out_proj", autograd.Reshape(h, x.Shape[0], g.size))
	return g.norm(name+"_layer_norm", autograd.Add(x, h))
}

func (g *NetGuesser) feedForward(name string, x *autograd.Value) *autograd.Value {
	h := g.linear(name+"fc2", autograd.Activate(act.GELU, g.linear(name+"fc1", x)))
	return g.norm(name+"final_layer_norm", autograd.Add(x, h))
}

// Guess returns a word's phonemes.
//
// misaki stops after 18 of them, and this doesn't.
func (g *NetGuesser) Guess(word string) (string, error) {
	if ps, ok := g.cache[word]; ok {
		return ps, nil
	}
	var out strings.Builder
	// The model can only read so many letters.
	for part := range slices.Chunk([]rune(word), g.context-2) {
		ps, err := g.guess(part)
		if err != nil {
			return "", err
		}
		out.WriteString(ps)
	}
	if len(g.cache) >= 1<<16 {
		clear(g.cache)
	}
	g.cache[word] = out.String()
	return out.String(), nil
}

func (g *NetGuesser) guess(word []rune) (string, error) {
	in := []int{startToken}
	for _, r := range word {
		t, ok := g.letters[r]
		if !ok {
			t = unknownToken
		}
		in = append(in, t)
	}
	in = append(in, endToken)
	x := g.embed("encoder", in)
	x = g.attend("model.encoder.layers.0.self_attn", x, x, nil)
	encoded, err := g.net.eval(g.feedForward("model.encoder.layers.0.", x))
	if err != nil {
		return "", err
	}

	var ps []rune
	out := []int{startToken}
	for len(out) < g.context {
		const p = "model.decoder.layers.0."
		x := g.embed("decoder", out)
		x = g.attend(p+"self_attn", x, x, autograd.CausalMask(len(out)))
		x = g.attend(p+"encoder_attn", x, autograd.Concrete(encoded), nil)
		x = autograd.Slice(g.feedForward(p, x), 0, len(out)-1, 1)
		logits, err := g.net.eval(autograd.Linear(x, g.w["model.shared.weight"], g.w["final_logits_bias"]))
		if err != nil {
			return "", err
		}
		next := argmax(logits.V)
		if next == endToken {
			break
		}
		out = append(out, next)
		if next > unknownToken && next < len(g.symbols) {
			ps = append(ps, g.symbols[next])
		}
	}
	return string(ps), nil
}
