package g2p

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// TaggerRepo is the name on Hugging Face of the model that OpenTagger reads.
const TaggerRepo = "spacy/en_core_web_sm"

// NetTagger is the tokenizer and the tagger of one of spaCy's small English
// models.  The tagger is a convolutional network over features of each word.
// It must not be used concurrently.
type NetTagger struct {
	tok    *tokenizer
	net    *net
	labels []string

	embeds []hashEmbed // of each of features
	mix    maxout
	layers []maxout
	w, b   *autograd.Value
}

// hashEmbed is a table of vectors.  A feature's vector is the sum of four of
// them, picked by hashes of it.
type hashEmbed struct {
	table *array.AF32
	seed  uint32
}

// maxout is a linear layer with maxoutPieces times as many outputs, of which
// it takes the largest of each group, and then normalizes them.
type maxout struct {
	w, b        [maxoutPieces]*autograd.Value
	scale, bias *autograd.Value
}

const (
	maxoutPieces = 3
	// tagPad is how many zero vectors are put before and after the text.
	tagPad = 4
)

// features are what the network knows about a word.
var features = []string{"NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE"}

func (p *piece) features() [6]uint64 {
	rs := []rune(p.text)
	f := [6]uint64{
		stringID(p.norm),
		stringID(string(rs[:1])),
		stringID(string(rs[max(0, len(rs)-3):])),
		stringID(shape(p.text)),
	}
	if p.space {
		f[4] = 1
	}
	return f
}

// OpenTagger loads the model in dir, as downloaded from TaggerRepo.  A model
// that pip installed is the directory en_core_web_sm-VERSION in the package.
func OpenTagger(acc toolbox.Accelerator, dir string) (*NetTagger, error) {
	t, err := openTagger(acc, dir)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	return t, nil
}

func openTagger(acc toolbox.Accelerator, dir string) (*NetTagger, error) {
	files := map[string][]byte{}
	for _, name := range []string{"tokenizer", "vocab/lookups.bin", "tok2vec/model", "tagger/model", "tagger/cfg"} {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return nil, err
		}
		files[name] = b
	}
	t := &NetTagger{}
	var err error
	if t.tok, err = newTokenizer(files["tokenizer"], files["vocab/lookups.bin"]); err != nil {
		return nil, fmt.Errorf("tokenizer: %w", err)
	}
	var cfg struct {
		Labels []string `json:"labels"`
	}
	if err := json.Unmarshal(files["tagger/cfg"], &cfg); err != nil {
		return nil, fmt.Errorf("tagger/cfg: %w", err)
	}
	t.labels = cfg.Labels

	var weights []*autograd.Value
	leaf := func(a *array.AF32) *autograd.Value {
		v := autograd.Concrete(a)
		weights = append(weights, v)
		return v
	}
	nodes, err := thincNodes(files["tok2vec/model"])
	if err != nil {
		return nil, fmt.Errorf("tok2vec/model: %w", err)
	}
	var embeds, maxouts, norms []thincNode
	for _, n := range nodes {
		switch n.name {
		case "extract_features":
			if columns, _ := n.attrs["columns"].([]any); fmt.Sprint(columns) != fmt.Sprint(features) {
				return nil, fmt.Errorf("the features are %v, want %v", columns, features)
			}
		case "hashembed":
			embeds = append(embeds, n)
		case "maxout":
			maxouts = append(maxouts, n)
		case "layernorm":
			norms = append(norms, n)
		}
	}
	if len(embeds) != len(features) || len(maxouts) != 1+tagPad || len(norms) != len(maxouts) {
		return nil, errors.New("tok2vec/model: this isn't a kind of model that's supported")
	}
	width := 0
	for i, n := range embeds {
		e, err := n.param("E", 0, width)
		if err != nil {
			return nil, err
		}
		width = e.Shape[1]
		seed, ok := n.attrs["seed"].(uint64)
		if column, _ := n.attrs["column"].(uint64); !ok || column != uint64(i) {
			return nil, errors.New("tok2vec/model: invalid hashembed")
		}
		t.embeds = append(t.embeds, hashEmbed{e, uint32(seed)})
	}
	for i := range maxouts {
		in := 3 * width
		if i == 0 {
			in = len(features) * width
		}
		w, err1 := maxouts[i].param("W", width, maxoutPieces, in)
		b, err2 := maxouts[i].param("b", width, maxoutPieces)
		scale, err3 := norms[i].param("G", width)
		bias, err4 := norms[i].param("b", width)
		if err := errors.Join(err1, err2, err3, err4); err != nil {
			return nil, fmt.Errorf("tok2vec/model: %w", err)
		}
		m := maxout{scale: leaf(scale), bias: leaf(bias)}
		for p := range maxoutPieces {
			wp, bp := array.MakeAF32(width, in), array.MakeAF32(width)
			for o := range width {
				copy(wp.V[o*in:][:in], w.V[(o*maxoutPieces+p)*in:])
				bp.V[o] = b.V[o*maxoutPieces+p]
			}
			m.w[p], m.b[p] = leaf(wp), leaf(bp)
		}
		if i == 0 {
			t.mix = m
		} else {
			t.layers = append(t.layers, m)
		}
	}
	if nodes, err = thincNodes(files["tagger/model"]); err != nil {
		return nil, fmt.Errorf("tagger/model: %w", err)
	}
	for _, n := range nodes {
		if n.name != "softmax" {
			continue
		}
		w, err1 := n.param("W", len(t.labels), width)
		b, err2 := n.param("b", len(t.labels))
		if err := errors.Join(err1, err2); err != nil {
			return nil, fmt.Errorf("tagger/model: %w", err)
		}
		t.w, t.b = leaf(w), leaf(b)
	}
	if t.w == nil {
		return nil, errors.New("tagger/model: there's no softmax")
	}
	t.net, err = newNet(acc, weights)
	return t, err
}

// Close frees the model's memory on the accelerator.
func (t *NetTagger) Close() { t.net.close() }

// thincNode is a layer of a model of spaCy's thinc library.
type thincNode struct {
	name          string
	attrs, params map[any]any
}

func thincNodes(b []byte) ([]thincNode, error) {
	v, err := decodeMsgpack(b)
	if err != nil {
		return nil, err
	}
	m, _ := v.(map[any]any)
	nodes, _ := m["nodes"].([]any)
	attrs, _ := m["attrs"].([]any)
	params, _ := m["params"].([]any)
	if len(nodes) == 0 || len(attrs) != len(nodes) || len(params) != len(nodes) {
		return nil, errors.New("invalid model")
	}
	var out []thincNode
	for i := range nodes {
		node, _ := nodes[i].(map[any]any)
		n := thincNode{attrs: map[any]any{}}
		n.name, _ = node["name"].(string)
		n.params, _ = params[i].(map[any]any)
		as, _ := attrs[i].(map[any]any)
		for k, v := range as {
			b, ok := v.([]byte) // itself encoded
			if !ok {
				return nil, errors.New("invalid attributes")
			}
			// Some, that aren't needed, are of other types.
			n.attrs[k], _ = decodeMsgpack(b)
		}
		out = append(out, n)
	}
	return out, nil
}

// param returns a parameter, which must have the given shape, where 0 is any
// size.
func (n *thincNode) param(name string, shape ...int) (*array.AF32, error) {
	a, err := numpyArray(n.params[name])
	if err != nil {
		return nil, fmt.Errorf("%s's %s: %w", n.name, name, err)
	}
	if !slices.EqualFunc(a.Shape, shape, func(got, want int) bool { return got > 0 && (want == 0 || got == want) }) {
		return nil, fmt.Errorf("%s's %s has shape %v, want %v", n.name, name, a.Shape, shape)
	}
	return a, nil
}

// Tag splits text into words, and finds their parts of speech.
func (t *NetTagger) Tag(text string) ([]Word, error) {
	pieces, err := t.tok.tokenize(text)
	if err != nil || len(pieces) == 0 {
		return nil, err
	}
	scores, err := t.net.eval(t.scores(pieces))
	if err != nil {
		return nil, err
	}
	words := make([]Word, len(pieces))
	for i, p := range pieces {
		tag := t.labels[argmax(scores.V[i*len(t.labels):][:len(t.labels)])]
		words[i] = Word{Text: p.text, Tag: tag, Space: p.space}
	}
	return words, nil
}

// scores returns the score of each label for each word.
func (t *NetTagger) scores(pieces []piece) *autograd.Value {
	T, width := len(pieces), t.embeds[0].table.Shape[1]
	in := array.MakeAF32(T, len(features)*width)
	for i := range pieces {
		for j, id := range pieces[i].features() {
			e := t.embeds[j]
			out := in.V[(i*len(features)+j)*width:][:width]
			for _, h := range hash4(id, e.seed) {
				for k, v := range e.table.V[int(h%uint32(e.table.Shape[0]))*width:][:width] {
					out[k] += v
				}
			}
		}
	}
	x := t.mix.apply(autograd.Concrete(in))
	x = autograd.Concat(0, autograd.Zeros(tagPad, width), x, autograd.Zeros(tagPad, width))
	n := T + 2*tagPad
	for _, layer := range t.layers {
		edge := autograd.Zeros(1, width)
		before := autograd.Concat(0, edge, autograd.Slice(x, 0, 0, n-1))
		after := autograd.Concat(0, autograd.Slice(x, 0, 1, n-1), edge)
		x = autograd.Add(x, layer.apply(autograd.Concat(1, before, x, after)))
	}
	return autograd.Linear(autograd.Slice(x, 0, tagPad, T), t.w, t.b)
}

func (m *maxout) apply(x *autograd.Value) *autograd.Value {
	y := autograd.Linear(x, m.w[0], m.b[0])
	for p := 1; p < maxoutPieces; p++ {
		// max(y, z) is z + relu(y-z).
		z := autograd.Linear(x, m.w[p], m.b[p])
		y = autograd.Add(z, autograd.ReLUValue(autograd.Add(y, autograd.Mul(z, scalar(-1)))))
	}
	return autograd.LayerNorm(y, m.scale, m.bias, 1e-8)
}
