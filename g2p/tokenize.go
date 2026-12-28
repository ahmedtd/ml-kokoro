package g2p

import (
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"github.com/dlclark/regexp2"
)

// piece is a word as spaCy's tokenizer splits them.
type piece struct {
	text  string
	norm  string // its normal form: "not" for "n't"
	space bool   // whether a space follows it
}

// tokenizer is spaCy's: rules, that are regular expressions, for what to split
// off the start, end and middle of a word, and exceptions to them.
type tokenizer struct {
	prefix, suffix, infix, url *regexp2.Regexp
	exceptions                 map[string][]piece
	// split has the exceptions that the rules would split, by what they'd be
	// split into, joined by zero bytes.
	split    map[string]string
	maxSplit int               // the most that any of those are split into
	norms    map[uint64]string // by the hash of the word
	cache    map[string][]piece
}

// spaCy's names for attributes, in exceptions.
const (
	attrOrth = 65
	attrNorm = 67
)

// newTokenizer makes a tokenizer from the contents of spaCy's files tokenizer
// and vocab/lookups.bin.
func newTokenizer(data, lookups []byte) (*tokenizer, error) {
	v, err := decodeMsgpack(data)
	if err != nil {
		return nil, err
	}
	m, _ := v.(map[any]any)
	t := &tokenizer{exceptions: map[string][]piece{}, split: map[string]string{}, norms: map[uint64]string{}, cache: map[string][]piece{}}
	for _, r := range []struct {
		name string
		re   **regexp2.Regexp
	}{{"prefix_search", &t.prefix}, {"suffix_search", &t.suffix}, {"infix_finditer", &t.infix}, {"url_match", &t.url}} {
		s, ok := m[r.name].(string)
		if !ok {
			return nil, fmt.Errorf("there's no %s", r.name)
		}
		if *r.re, err = compilePython(s); err != nil {
			return nil, fmt.Errorf("%s: %w", r.name, err)
		}
	}
	if m["token_match"] != nil {
		return nil, errors.New("token_match isn't supported")
	}

	if v, err = decodeMsgpack(lookups); err != nil {
		return nil, fmt.Errorf("lookups: %w", err)
	}
	tables, _ := v.(map[any]any)
	norms, ok := tables["lexeme_norm"].(map[any]any)
	if !ok {
		return nil, errors.New("lookups: there's no lexeme_norm")
	}
	for k, v := range norms {
		id, ok1 := k.(uint64)
		s, ok2 := v.(string)
		if !ok1 || !ok2 {
			return nil, errors.New("lookups: invalid lexeme_norm")
		}
		t.norms[id] = s
	}

	exceptions, ok := m["exceptions"].(map[any]any)
	if !ok {
		return nil, errors.New("there are no exceptions")
	}
	for k, v := range exceptions {
		word, _ := k.(string)
		parts, _ := v.([]any)
		var pieces []piece
		joined := ""
		for _, part := range parts {
			attrs, _ := part.(map[any]any)
			text, ok := attrs[uint64(attrOrth)].(string)
			if !ok {
				return nil, fmt.Errorf("invalid exception %q", word)
			}
			norm, ok := attrs[uint64(attrNorm)].(string)
			if !ok {
				norm = t.norm(text)
			}
			pieces = append(pieces, piece{text: text, norm: norm})
			joined += text
		}
		if word == "" || joined != word {
			return nil, fmt.Errorf("invalid exception %q", word)
		}
		t.exceptions[word] = pieces
	}
	for word := range t.exceptions {
		if strings.TrimSpace(word) == "" {
			continue
		}
		pieces, err := t.affixes(word, false)
		if err != nil {
			return nil, err
		}
		_, prefixed, err1 := find(t.prefix, []rune(word))
		_, suffixed, err2 := find(t.suffix, []rune(word))
		_, infixed, err3 := find(t.infix, []rune(word))
		if err := errors.Join(err1, err2, err3); err != nil {
			return nil, err
		}
		if prefixed || suffixed || infixed {
			t.split[key(pieces)] = word
			t.maxSplit = max(t.maxSplit, len(pieces))
		}
	}
	return t, nil
}

func key(pieces []piece) string {
	var b strings.Builder
	for _, p := range pieces {
		b.WriteString(p.text)
		b.WriteByte(0)
	}
	return b.String()
}

var longEscape = regexp.MustCompile(`\\U[0-9A-Fa-f]{8}`)

// compilePython compiles one of Python's regular expressions.
func compilePython(s string) (*regexp2.Regexp, error) {
	s = strings.TrimPrefix(s, "(?u)") // Unicode, which is the default
	s = longEscape.ReplaceAllStringFunc(s, func(e string) string {
		r, _ := strconv.ParseUint(e[2:], 16, 32)
		return string(rune(r))
	})
	return regexp2.Compile(s, regexp2.None)
}

// find returns where the first match is.
func find(re *regexp2.Regexp, s []rune) (span [2]int, ok bool, err error) {
	m, err := re.FindRunesMatch(s)
	if m == nil || err != nil {
		return span, false, err
	}
	return [2]int{m.Index, m.Index + m.Length}, true, nil
}

// norm returns a word's normal form, such as "color" for "colour".
func (t *tokenizer) norm(word string) string {
	if n, ok := t.norms[stringID(word)]; ok {
		return n
	}
	if n, ok := baseNorms[word]; ok {
		return n
	}
	return strings.ToLower(word)
}

// baseNorms are the normal forms of punctuation, from spaCy's source.
var baseNorms = map[string]string{
	"'s":   "'s",
	"'S":   "'s",
	"’s":   "'s",
	"’S":   "'s",
	"’":    "'",
	"‘":    "'",
	"´":    "'",
	"`":    "'",
	"”":    "\"",
	"“":    "\"",
	"''":   "\"",
	"``":   "\"",
	"´´":   "\"",
	"„":    "\"",
	"»":    "\"",
	"«":    "\"",
	"‘‘":   "\"",
	"’’":   "\"",
	"？":    "?",
	"！":    "!",
	"，":    ",",
	"；":    ";",
	"：":    ":",
	"。":    ".",
	"।":    ".",
	"…":    "...",
	"—":    "-",
	"–":    "-",
	"--":   "-",
	"---":  "-",
	"——":   "-",
	"€":    "$",
	"£":    "$",
	"¥":    "$",
	"฿":    "$",
	"US$":  "$",
	"C$":   "$",
	"A$":   "$",
	"₺":    "$",
	"₹":    "$",
	"৳":    "$",
	"₩":    "$",
	"Mex$": "$",
	"₣":    "$",
	"E£":   "$",
}

// tokenize splits text, in which any space counts as a single one.
func (t *tokenizer) tokenize(text string) ([]piece, error) {
	var out []piece
	for _, word := range strings.Fields(text) {
		pieces, ok := t.cache[word]
		if !ok {
			var err error
			if pieces, err = t.affixes(word, true); err != nil {
				return nil, fmt.Errorf("while splitting %q: %w", word, err)
			}
			if len(t.cache) >= 1<<16 {
				clear(t.cache)
			}
			t.cache[word] = pieces
		}
		out = append(out, pieces...)
		out[len(out)-1].space = true
	}
	if len(out) > 0 {
		out[len(out)-1].space = false
	}
	return t.join(out), nil
}

// affixes splits a word.
func (t *tokenizer) affixes(word string, exceptions bool) ([]piece, error) {
	excepted := func(s []rune) bool { return exceptions && t.exceptions[string(s)] != nil }
	if excepted([]rune(word)) {
		return slices.Clone(t.exceptions[word]), nil
	}
	var out, suffixes []piece
	add := func(to *[]piece, s []rune) {
		*to = append(*to, piece{text: string(s), norm: t.norm(string(s))})
	}
	s := []rune(word)
	for last := 0; len(s) > 0 && len(s) != last && !excepted(s); {
		last = len(s)
		span, _, err := find(t.prefix, s)
		if err != nil {
			return nil, err
		}
		pre := span[1] - span[0]
		if pre > 0 && excepted(s[pre:]) {
			add(&out, s[:pre])
			s = s[pre:]
			break
		}
		if span, _, err = find(t.suffix, s[pre:]); err != nil {
			return nil, err
		}
		suf := span[1] - span[0]
		end := len(s) - suf
		if suf > 0 && excepted(s[:end]) {
			add(&suffixes, s[end:])
			s = s[:end]
			break
		}
		if pre > 0 {
			add(&out, s[:pre])
		}
		if suf > 0 {
			add(&suffixes, s[end:])
		}
		s = s[pre:end]
	}

	if len(s) > 0 {
		url, err := t.url.MatchRunes(s)
		if err != nil {
			return nil, err
		}
		switch {
		case excepted(s):
			out = append(out, t.exceptions[string(s)]...)
		case url:
			add(&out, s)
		default:
			start := 0
			m, err := t.infix.FindRunesMatch(s)
			for ; m != nil && err == nil; m, err = t.infix.FindNextMatch(m) {
				if m.Index == 0 {
					continue
				}
				if m.Index > start {
					add(&out, s[start:m.Index])
				}
				if m.Length > 0 {
					add(&out, s[m.Index:m.Index+m.Length])
				}
				start = m.Index + m.Length
			}
			if err != nil {
				return nil, err
			}
			if start < len(s) {
				add(&out, s[start:])
			}
		}
	}
	slices.Reverse(suffixes)
	return append(out, suffixes...), nil
}

// join puts back together exceptions that were split, such as by punctuation
// around them.  The longest are preferred, and then the first.
func (t *tokenizer) join(pieces []piece) []piece {
	type match struct{ start, end int }
	var matches []match
	for i := range pieces {
		for n := 1; n <= t.maxSplit && i+n <= len(pieces); n++ {
			if _, ok := t.split[key(pieces[i:i+n])]; ok {
				matches = append(matches, match{i, i + n})
			}
		}
	}
	if len(matches) == 0 {
		return pieces
	}
	slices.SortStableFunc(matches, func(a, b match) int { return (b.end - b.start) - (a.end - a.start) })
	seen := make([]bool, len(pieces))
	ends := map[int]int{}
	for _, m := range matches {
		if !seen[m.start] && !seen[m.end-1] {
			ends[m.start] = m.end
		}
		for i := m.start; i < m.end; i++ {
			seen[i] = true
		}
	}
	var out []piece
	for i := 0; i < len(pieces); {
		end, ok := ends[i]
		if !ok {
			out = append(out, pieces[i])
			i++
			continue
		}
		// The pieces only make the exception if there are no spaces in them.
		text := ""
		for j, p := range pieces[i:end] {
			text += p.text
			if p.space && i+j < end-1 {
				text += " "
			}
		}
		if e, ok := t.exceptions[text]; ok {
			out = append(out, e...)
			out[len(out)-1].space = pieces[end-1].space
		} else {
			out = append(out, pieces[i:end]...)
		}
		i = end
	}
	return out
}

// shape returns what a word looks like: "Xxxxx" for "Hello", and "d.dd" for
// "3.50".  Runs of the same are cut to 4.
func shape(word string) string {
	rs := []rune(word)
	if len(rs) >= 100 {
		return "LONG"
	}
	var out []rune
	var last rune
	run := 0
	for _, r := range rs {
		switch {
		case unicode.IsUpper(r):
			r = 'X'
		case unicode.IsLetter(r):
			r = 'x'
		case isDigit(r):
			r = 'd'
		}
		if r == last {
			run++
		} else {
			run, last = 0, r
		}
		if run < 4 {
			out = append(out, r)
		}
	}
	return string(out)
}

// isDigit is Python's str.isdigit, which includes superscripts and so on.
func isDigit(r rune) bool {
	switch {
	case unicode.IsDigit(r), r == '²', r == '³', r == '¹', r == '⁰', r >= '⁴' && r <= '⁹', r >= '₀' && r <= '₉',
		r >= '①' && r <= '⑨', r >= '⑴' && r <= '⑼', r >= '⒈' && r <= '⒐':
		return true
	}
	return false
}

//go:embed data/spacy_symbols.txt
var symbolList string

// symbolIDs are the strings that spaCy has fixed IDs for.
var symbolIDs = func() map[string]uint64 {
	ids := map[string]uint64{}
	for line := range strings.Lines(symbolList) {
		id, name, _ := strings.Cut(strings.TrimSpace(line), " ")
		n, err := strconv.ParseUint(id, 10, 64)
		if err != nil {
			panic(err)
		}
		ids[name] = n
	}
	return ids
}()

// stringID returns spaCy's ID of a string: other than for symbols, its
// MurmurHash64A.
func stringID(s string) uint64 {
	if s == "" {
		return 0
	}
	if id, ok := symbolIDs[s]; ok {
		return id
	}
	const m, r, seed = 0xc6a4a7935bd1e995, 47, 1
	h := seed ^ uint64(len(s))*m
	b := []byte(s)
	for ; len(b) >= 8; b = b[8:] {
		k := binary.LittleEndian.Uint64(b) * m
		k ^= k >> r
		h = (h ^ k*m) * m
	}
	if len(b) > 0 {
		var tail [8]byte
		copy(tail[:], b)
		h = (h ^ binary.LittleEndian.Uint64(tail[:])) * m
	}
	h ^= h >> r
	h *= m
	return h ^ h>>r
}

// hash4 returns four hashes of an ID, as thinc's HashEmbed has them.
func hash4(id uint64, seed uint32) [4]uint32 {
	fmix := func(h uint64) uint64 {
		h = (h ^ h>>33) * 0xff51afd7ed558ccd
		h = (h ^ h>>33) * 0xc4ceb9fe1a85ec53
		return h ^ h>>33
	}
	h1 := bits.RotateLeft64(id*0x87c37b91114253d5, 31) * 0x4cf5ad432745937f
	h1 ^= uint64(seed) ^ 8
	h2 := uint64(seed) ^ 8
	h1 += h2
	h2 += h1
	h1, h2 = fmix(h1), fmix(h2)
	h1 += h2
	h2 += h1
	return [4]uint32{uint32(h1), uint32(h1 >> 32), uint32(h2), uint32(h2 >> 32)}
}
