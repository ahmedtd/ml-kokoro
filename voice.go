package kokoro

import (
	"fmt"
)

// Voice is a voice: a style for each length of utterance.
type Voice struct {
	styles []float32
	n, dim int
}

// OpenVoice reads a voice, one of the .pt files in the model's voices
// directory.
func OpenVoice(path string) (*Voice, error) {
	f, fh, err := openTorch(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	a, err := f.ReadAF32("")
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(a.Shape) != 3 || a.Shape[1] != 1 {
		return nil, fmt.Errorf("%s has shape %v, want (lengths, 1, style)", path, a.Shape)
	}
	return &Voice{styles: a.V, n: a.Shape[0], dim: a.Shape[2]}, nil
}

// style returns the style for an utterance of n phonemes.
func (v *Voice) style(n int) ([]float32, error) {
	if n < 1 || n > v.n {
		return nil, fmt.Errorf("the voice has no style for %d phonemes, only for 1 to %d", n, v.n)
	}
	return v.styles[(n-1)*v.dim:][:v.dim], nil
}
