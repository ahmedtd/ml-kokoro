package kokoro

import (
	"iter"

	"github.com/ahmedtd/ml-kokoro/g2p"
)

// Speak speaks the tokens of a text, of any length.  It returns the audio in
// parts, as they're made, that follow each other without gaps.  It stops after
// an error.
func (m *Model) Speak(tokens []g2p.Token, voice *Voice, opts Options) iter.Seq2[[]float32, error] {
	return func(yield func([]float32, error) bool) {
		for _, chunk := range g2p.Chunks(tokens, m.Config.MaxPhonemes()) {
			ps := g2p.Phonemes(chunk)
			if ids, _ := m.Config.Encode(ps); len(ids) == 0 {
				continue
			}
			audio, err := m.Synthesize(ps, voice, opts)
			if !yield(audio, err) || err != nil {
				return
			}
		}
	}
}
