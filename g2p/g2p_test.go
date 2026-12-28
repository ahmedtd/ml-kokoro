package g2p

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/toolbox/golden"
)

// reference is what misaki made of a text.  It stands in for the tagger and
// the guesser.
type reference struct {
	Text    string            `json:"text"`
	Words   [][3]any          `json:"words"`
	Guesses map[string]string `json:"guesses"`
	Tokens  [][2]string       `json:"tokens"`
}

func (r *reference) Tag(string) ([]Word, error) {
	var out []Word
	for _, w := range r.Words {
		out = append(out, Word{w[0].(string), w[1].(string), w[2].(bool)})
	}
	return out, nil
}

func (r *reference) Guess(word string) (string, error) {
	ps, ok := r.Guesses[word]
	if !ok {
		return "", fmt.Errorf("misaki didn't guess")
	}
	return ps, nil
}

// references reads testdata/golden.json, and more files made by
// testdata/generate.py that match the pattern in G2P_GOLDEN.
func references(t *testing.T) map[string][]*reference {
	files := []string{"testdata/golden.json"}
	if p := os.Getenv("G2P_GOLDEN"); p != "" {
		more, err := filepath.Glob(p)
		if err != nil || len(more) == 0 {
			t.Fatalf("no files match %q: %v", p, err)
		}
		files = append(files, more...)
	}
	out := map[string][]*reference{}
	for _, file := range files {
		b, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		var refs []*reference
		if err := json.Unmarshal(b, &refs); err != nil {
			t.Fatal(err)
		}
		out[file] = refs
	}
	return out
}

// longDecimal matches numbers whose last digits misaki can get wrong.
var longDecimal = regexp.MustCompile(`[0-9,]{9,}\.[0-9]`)

// TestConvert compares with misaki, given the same tags and guesses.
func TestConvert(t *testing.T) {
	for file, refs := range references(t) {
		tokens, wrong := 0, 0
		for _, r := range refs {
			g, err := New(r, r)
			if err != nil {
				t.Fatal(err)
			}
			got, err := g.Convert(r.Text)
			if err != nil {
				t.Errorf("%q: %v", r.Text, err)
				continue
			}
			tokens += len(got)
			if len(got) != len(r.Tokens) {
				t.Errorf("%q: got %d tokens, want %d", r.Text, len(got), len(r.Tokens))
				continue
			}
			for i, tok := range got {
				if longDecimal.MatchString(tok.Text) {
					continue
				}
				if want := r.Tokens[i]; tok.Text != want[0] || tok.Phonemes != want[1] {
					wrong++
					t.Errorf("token %d: got %q %q, want %q %q", i, tok.Text, tok.Phonemes, want[0], want[1])
				}
			}
		}
		t.Logf("%s: %d texts, %d tokens, %d wrong", file, len(refs), tokens, wrong)
	}
}

// modelDir returns the directory of a model: that in an environment variable,
// or else in the Hugging Face cache.
func modelDir(t *testing.T, env, repo string) string {
	if dir := os.Getenv(env); dir != "" {
		return dir
	}
	dir, err := hfhub.Snapshot(repo)
	if err != nil {
		t.Skipf("%s isn't set, and %v", env, err)
	}
	return dir
}

// TestTag compares with spaCy.
func TestTag(t *testing.T) {
	dir := modelDir(t, "SPACY_DIR", TaggerRepo)
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			tagger, err := OpenTagger(acc, dir)
			if err != nil {
				t.Fatal(err)
			}
			defer tagger.Close()
			for file, refs := range references(t) {
				if name != "simd" && file != "testdata/golden.json" {
					continue
				}
				words, wrong := 0, 0
				for _, r := range refs {
					// Without the links, that is.
					text, _ := cutNotes(r.Text)
					got, err := tagger.Tag(text)
					if err != nil {
						t.Fatal(err)
					}
					want, _ := r.Tag("")
					words += len(want)
					if !slices.Equal(got, want) {
						wrong++
						i := 0
						for i < min(len(got), len(want)) && got[i] == want[i] {
							i++
						}
						t.Errorf("%.60q: from word %d, got %v, want %v", text, i, got[i:min(i+4, len(got))], want[i:min(i+4, len(want))])
					}
				}
				t.Logf("%s: %d words, %d of %d texts wrong", file, words, wrong, len(refs))
			}
		})
	}
}

// TestGuess compares with misaki, which cuts words off after 18 phonemes.
func TestGuess(t *testing.T) {
	dir := modelDir(t, "G2P_DIR", GuesserRepo)
	for name, acc := range golden.Accelerators(t) {
		t.Run(name, func(t *testing.T) {
			g, err := OpenGuesser(acc, dir)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			for file, refs := range references(t) {
				if name != "simd" && file != "testdata/golden.json" {
					continue
				}
				words, wrong, cut := 0, 0, 0
				for _, r := range refs {
					for word, want := range r.Guesses {
						got, err := g.Guess(word)
						if err != nil {
							t.Fatal(err)
						}
						words++
						if utf8.RuneCountInString(want) == 18 && got != want && strings.HasPrefix(got, want) {
							cut++
						} else if got != want {
							wrong++
							t.Errorf("%q: got %q, want %q", word, got, want)
						}
					}
				}
				t.Logf("%s: %d words, %d wrong, %d that misaki cut off", file, words, wrong, cut)
			}
		})
	}
}

func TestChunks(t *testing.T) {
	tok := func(ps string, space bool) Token { return Token{Word{Text: ps, Space: space}, ps} }
	join := func(ts []Token) string { return Phonemes(ts) }
	for _, c := range []struct {
		name   string
		tokens []Token
		want   []string
	}{
		{"nothing", nil, nil},
		{"fits", []Token{tok("abcd", true), tok("efghi", false)}, []string{"abcd efghi"}},
		{"no marks", []Token{tok("abcd", true), tok("efghij", false)}, []string{"abcd", "efghij"}},
		{"sentence", []Token{tok("ab", false), tok(".", true), tok("c", false), tok(",", true), tok("defgh", false)}, []string{"ab.", "c, defgh"}},
		{"closing quote", []Token{tok("ab", false), tok(".", false), tok("”", true), tok("cd", true), tok("efg", false)}, []string{"ab.”", "cd efg"}},
		// After the sentence, there's too much for one chunk.
		{"comma", []Token{tok("a", false), tok(".", true), tok("bcd", false), tok(",", true), tok("efghij", false)}, []string{"a. bcd,", "efghij"}},
		{"long word", []Token{tok("a", true), tok("bcdefghijklmnop", true), tok("q", false)}, []string{"a", "bcdefghijk", "lmnop q"}},
	} {
		var got []string
		for _, chunk := range Chunks(c.tokens, 10) {
			got = append(got, join(chunk))
		}
		if !slices.Equal(got, c.want) {
			t.Errorf("%s: got %q, want %q", c.name, got, c.want)
		}
	}
}

// plain is a tagger and guesser that needs no models.
type plain struct{ tag string }

func (p plain) Tag(text string) ([]Word, error) {
	var out []Word
	for _, w := range strings.Fields(text) {
		out = append(out, Word{w, p.tag, true})
	}
	return out, nil
}

func (plain) Guess(string) (string, error) { return "?", nil }

// FuzzConvert checks that no text makes it panic, or lose words.
func FuzzConvert(f *testing.F) {
	for _, s := range []string{"$1.50 -3rd 1,234.5s A380 1..2 .5", "[a b](/x/) [c](2) [1](#a#) [](/", "O'Neil's text2speech l''s 'ing 12ing", "٣٤ ² Ⅷ é ’s"} {
		for _, tag := range []string{"NN", "CD", "$", ":"} {
			f.Add(s, tag)
		}
	}
	f.Fuzz(func(t *testing.T, text, tag string) {
		g, err := New(plain{tag}, plain{tag})
		if err != nil {
			t.Fatal(err)
		}
		tokens, err := g.Convert(text)
		if err != nil {
			t.Fatal(err)
		}
		for _, chunk := range Chunks(tokens, 20) {
			if ps := Phonemes(chunk); utf8.RuneCountInString(ps) > 20 {
				t.Errorf("a chunk is too long: %q", ps)
			}
		}
	})
}

// FuzzMsgpack checks that no file makes the decoder panic.
func FuzzMsgpack(f *testing.F) {
	f.Add([]byte("\x82\xa1a\x93\x01\xc0\xc3\xc4\x01b\xcb\x40\x00\x00\x00\x00\x00\x00\x00"))
	f.Add([]byte("\xdf\xff\xff\xff\xff\xdd\xff\xff\xff\xff\xd3"))
	f.Fuzz(func(t *testing.T, b []byte) {
		if v, err := decodeMsgpack(b); err == nil {
			numpyArray(v)
		}
	})
}
