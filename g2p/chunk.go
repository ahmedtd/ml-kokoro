package g2p

import (
	"slices"
	"strings"
	"unicode/utf8"
)

// Chunks splits tokens so that each chunk has at most limit phonemes, as
// Phonemes returns them.  It prefers to split after the end of a sentence,
// then after a colon or semicolon, and then after a comma or dash.
func Chunks(tokens []Token, limit int) [][]Token {
	var chunks [][]Token
	var chunk []Token
	n := 0 // phonemes in chunk, with the space after it
	size := func(ts []Token) int {
		n := 0
		for _, t := range ts {
			n += utf8.RuneCountInString(t.Phonemes)
			if t.Space {
				n++
			}
		}
		return n
	}
	for _, t := range tokens {
		ps := []rune(t.Phonemes)
		for len(ps) > limit {
			// It isn't a word that anybody could say, so split it anywhere.
			part := t
			part.Phonemes, part.Space = string(ps[:limit]), false
			if len(chunk) > 0 {
				chunks = append(chunks, chunk)
			}
			chunks = append(chunks, []Token{part})
			chunk, n = nil, 0
			ps = ps[limit:]
			t.Text, t.Phonemes = "", string(ps)
		}
		if n+len(ps) > limit {
			at := splitAt(chunk, func(rest []Token) bool { return size(rest)+len(ps) <= limit })
			chunks = append(chunks, slices.Clip(chunk[:at]))
			chunk = slices.Clone(chunk[at:])
			n = size(chunk)
		}
		chunk = append(chunk, t)
		n += size([]Token{t})
	}
	if len(chunk) > 0 {
		chunks = append(chunks, chunk)
	}
	return chunks
}

// splitAt returns the best place to split tokens, such that fits is true of
// those after it.
func splitAt(tokens []Token, fits func([]Token) bool) int {
	for _, marks := range []string{"!.?…", ":;", ",—"} {
		for i, t := range slices.Backward(tokens) {
			if utf8.RuneCountInString(t.Phonemes) != 1 || !strings.Contains(marks, t.Phonemes) {
				continue
			}
			i++
			if i < len(tokens) && (tokens[i].Phonemes == ")" || tokens[i].Phonemes == "”") {
				i++
			}
			if fits(tokens[i:]) {
				return i
			}
			break
		}
	}
	return len(tokens)
}
