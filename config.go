package kokoro

import (
	"encoding/json"
	"fmt"
	"os"
	"unicode/utf8"
)

// Config is a model's config.json.
type Config struct {
	HiddenDim             int            `json:"hidden_dim"`
	Layers                int            `json:"n_layer"`
	Tokens                int            `json:"n_token"`
	StyleDim              int            `json:"style_dim"`
	MaxDuration           int            `json:"max_dur"` // of a token, in frames
	TextEncoderKernelSize int            `json:"text_encoder_kernel_size"`
	Vocab                 map[string]int `json:"vocab"` // phonemes' token IDs

	Generator struct {
		UpsampleKernelSizes    []int   `json:"upsample_kernel_sizes"`
		UpsampleRates          []int   `json:"upsample_rates"`
		HopSize                int     `json:"gen_istft_hop_size"`
		FFTSize                int     `json:"gen_istft_n_fft"`
		ResblockDilationSizes  [][]int `json:"resblock_dilation_sizes"`
		ResblockKernelSizes    []int   `json:"resblock_kernel_sizes"`
		UpsampleInitialChannel int     `json:"upsample_initial_channel"`
	} `json:"istftnet"`

	// BERT is the ALBERT encoder of the phonemes.
	BERT struct {
		HiddenSize   int `json:"hidden_size"`
		Heads        int `json:"num_attention_heads"`
		Intermediate int `json:"intermediate_size"`
		MaxPositions int `json:"max_position_embeddings"`
		Layers       int `json:"num_hidden_layers"`
	} `json:"plbert"`
}

func loadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	c := &Config{}
	if err := json.Unmarshal(data, c); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	g := c.Generator
	if len(g.UpsampleRates) != 2 || len(g.UpsampleKernelSizes) != 2 || len(g.ResblockKernelSizes) == 0 ||
		len(g.ResblockKernelSizes) != len(g.ResblockDilationSizes) || g.HopSize < 1 || g.FFTSize < 2 ||
		c.BERT.Heads < 1 || len(c.Vocab) == 0 {
		return nil, fmt.Errorf("%s isn't the config of a supported Kokoro model", path)
	}
	return c, nil
}

// upsample is the number of audio samples for each value of the pitch curve.
func (c *Config) upsample() int {
	n := c.Generator.HopSize
	for _, r := range c.Generator.UpsampleRates {
		n *= r
	}
	return n
}

// Encode returns the token IDs of a string of phonemes, and the characters in
// it that aren't in the vocabulary, which it leaves out.
func (c *Config) Encode(phonemes string) (ids []int, unknown []rune) {
	for _, r := range phonemes {
		if id, ok := c.Vocab[string(r)]; ok {
			ids = append(ids, id)
		} else {
			unknown = append(unknown, r)
		}
	}
	return ids, unknown
}

// MaxPhonemes is the most tokens in one utterance: the model adds one at each
// end.
func (c *Config) MaxPhonemes() int { return c.BERT.MaxPositions - 2 }

func runes(s string) int { return utf8.RuneCountInString(s) }
