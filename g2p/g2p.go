// Package g2p converts English text to the phonemes that Kokoro speaks
// (graphemes to phonemes).  It's a port of the American English part of misaki
// (https://github.com/hexgrad/misaki), whose dictionaries it uses.
package g2p

import (
	"cmp"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/dlclark/regexp2"
)

// Word is a word or punctuation mark of a text.
type Word struct {
	Text string
	// Tag is its part of speech, a Penn Treebank tag, as spaCy has them.
	Tag string
	// Space is whether a space follows it.
	Space bool
}

// Token is a word, or a few joined without spaces, with its pronunciation.
type Token struct {
	Word
	Phonemes string
}

// Tagger splits text into words, as spaCy's English models do.
type Tagger interface {
	Tag(text string) ([]Word, error)
}

// Guesser pronounces words that aren't in the dictionaries.
type Guesser interface {
	Guess(word string) (string, error)
}

// G2P converts text to phonemes.
type G2P struct {
	tagger  Tagger
	guesser Guesser
	lex     *lexicon
}

// New returns a G2P.
func New(tagger Tagger, guesser Guesser) (*G2P, error) {
	lex, err := loadLexicon()
	if err != nil {
		return nil, err
	}
	return &G2P{tagger, guesser, lex}, nil
}

// Open returns a G2P that uses the models in two directories: see OpenTagger
// and OpenGuesser.  They're so small that a GPU doesn't help.  The function it
// returns frees them.
func Open(acc toolbox.Accelerator, taggerDir, guesserDir string) (*G2P, func(), error) {
	tagger, err := OpenTagger(acc, taggerDir)
	if err != nil {
		return nil, nil, err
	}
	guesser, err := OpenGuesser(acc, guesserDir)
	if err != nil {
		tagger.Close()
		return nil, nil, err
	}
	closeAll := func() {
		tagger.Close()
		guesser.Close()
	}
	g, err := New(tagger, guesser)
	if err != nil {
		closeAll()
		return nil, nil, err
	}
	return g, closeAll, nil
}

// token is a Token being worked on, or a part of one.
type token struct {
	Token
	done     bool   // Phonemes has been set, though maybe to nothing
	head     bool   // it's the start of a word
	alias    string // what to read instead of Text
	stress   level
	currency string // the symbol before a number
	flags    string // see lexicon.number
	prespace bool   // say it as a separate word from the one before
}

func (t *token) set(ps string) { t.Phonemes, t.done = ps, true }

const (
	puncts    = `;:,.!?—…"“”`
	nonQuotes = ";:,.!?—…"
	// junk is what can be left out inside a word.
	junk = "',-._‘’/"
)

// only reports whether s has only characters in set.
func only(s, set string) bool { return strings.Trim(s, set) == "" }

// Convert returns the text's tokens.  Phonemes joins their phonemes.
//
// The text can have some of Markdown's links, to change how words are read:
//   - [Kokoro](/kˈOkəɹO/) gives a word's phonemes;
//   - [word](2) changes its stress, from -2 to 2, in steps of a half between
//     -1 and 1; and
//   - [120](#a#) changes how a number is read: a says "a hundred" for "one
//     hundred", & says "hundred and", and n says "hundred n".
func (g *G2P) Convert(text string) ([]Token, error) {
	// misaki treats a second space as a word, and guesses how to say it.
	text = strings.Join(strings.Fields(text), " ")
	text, notes := cutNotes(text)
	words, err := g.tagger.Tag(text)
	if err != nil {
		return nil, err
	}
	tokens := make([]*token, len(words))
	for i, w := range words {
		tokens[i] = &token{Token: Token{Word: w}, head: true}
	}
	annotate(tokens, notes)
	tokens = foldNotes(tokens)

	groups := split(tokens)
	// Pronunciations depend on the words after them, so go backward.
	var ctx context
	for _, group := range slices.Backward(groups) {
		if err := g.pronounce(group, &ctx); err != nil {
			return nil, err
		}
	}
	out := make([]Token, len(groups))
	for i, group := range groups {
		out[i] = merge(group).Token
		// Kokoro's symbols for American English's flap and glottal stop.
		out[i].Phonemes = strings.NewReplacer("ɾ", "T", "ʔ", "t").Replace(out[i].Phonemes)
	}
	return out, nil
}

// Paragraphs splits a text at its empty lines.
func Paragraphs(text string) []string {
	return paragraphRE.Split(strings.TrimSpace(text), -1)
}

var paragraphRE = regexp.MustCompile(`\n\s*\n`)

// Text returns the text of tokens.
func Text(tokens []Token) string {
	var b strings.Builder
	for _, t := range tokens {
		b.WriteString(t.Text)
		if t.Space {
			b.WriteByte(' ')
		}
	}
	return strings.TrimSpace(b.String())
}

// Phonemes returns the phonemes of tokens, as Kokoro speaks them.
func Phonemes(tokens []Token) string {
	var b strings.Builder
	for _, t := range tokens {
		b.WriteString(t.Phonemes)
		if t.Space {
			b.WriteByte(' ')
		}
	}
	return strings.TrimSpace(b.String())
}

// note is what a link says about its text, which is from start to end in the
// whole text, not counting spaces.
type note struct {
	start, end int
	value      string
}

var linkRE = regexp.MustCompile(`\[([^\]]+)\]\(([^)]*)\)`)

// cutNotes replaces links by their text.
func cutNotes(text string) (string, []note) {
	var b strings.Builder
	var notes []note
	last, at := 0, 0
	write := func(s string) {
		b.WriteString(s)
		at += letters(s)
	}
	for _, m := range linkRE.FindAllStringSubmatchIndex(text, -1) {
		write(text[last:m[0]])
		start := at
		write(text[m[2]:m[3]])
		notes = append(notes, note{start, at, text[m[4]:m[5]]})
		last = m[1]
	}
	write(text[last:])
	return b.String(), notes
}

// letters counts the characters of s other than spaces.
func letters(s string) int {
	n := 0
	for _, r := range s {
		if !unicode.IsSpace(r) {
			n++
		}
	}
	return n
}

// annotate applies notes to the tokens they're about.
func annotate(tokens []*token, notes []note) {
	if len(notes) == 0 {
		return
	}
	enclosed := func(s, by string) (string, bool) {
		return strings.Trim(s, by), len(s) > 1 && strings.HasPrefix(s, by) && strings.HasSuffix(s, by)
	}
	at := 0
	for _, t := range tokens {
		start := at
		at += letters(t.Text)
		for _, n := range notes {
			if at <= n.start || start >= n.end {
				continue
			}
			if ps, ok := enclosed(n.value, "/"); ok {
				// The first token says it all, and the rest are joined to it.
				t.head = start <= n.start
				if !t.head {
					ps = ""
				}
				t.set(ps)
			} else if flags, ok := enclosed(n.value, "#"); ok {
				t.flags = flags
			} else if v, err := strconv.Atoi(n.value); err == nil {
				t.stress = level(new(float64))
				*t.stress = float64(v)
			} else if v := strings.TrimPrefix(n.value, "+"); v == "0.5" || v == "-0.5" {
				f, _ := strconv.ParseFloat(v, 64)
				t.stress = &f
			}
		}
	}
}

// foldNotes joins the tokens of a link into one.
func foldNotes(tokens []*token) []*token {
	var out []*token
	for _, t := range tokens {
		if !t.head && len(out) > 0 {
			out[len(out)-1] = merge([]*token{out[len(out)-1], t})
		} else {
			out = append(out, t)
		}
	}
	return out
}

// merge joins tokens, which aren't changed.
func merge(ts []*token) *token {
	if len(ts) == 1 {
		return ts[0]
	}
	first, last := ts[0], ts[len(ts)-1]
	out := &token{head: first.head, prespace: first.prespace}
	out.Space = last.Space
	most := 0
	stresses := map[float64]bool{}
	var flags []rune
	for i, t := range ts {
		out.Text += t.Text
		if t.Space && i < len(ts)-1 {
			out.Text += " "
		}
		// The tag is that of the longest, with capitals counting twice.
		n := 0
		for _, r := range t.Text {
			n++
			if unicode.ToLower(r) != r {
				n++
			}
		}
		if i == 0 || n > most {
			most, out.Tag = n, t.Tag
		}
		if t.stress != nil {
			stresses[*t.stress] = true
			out.stress = t.stress
		}
		out.currency = max(out.currency, t.currency)
		flags = append(flags, []rune(t.flags)...)
		if t.prespace && t.Phonemes != "" && out.Phonemes != "" && !strings.HasSuffix(out.Phonemes, " ") {
			out.Phonemes += " "
		}
		out.Phonemes += t.Phonemes
	}
	if len(stresses) > 1 {
		out.stress = nil
	}
	slices.Sort(flags)
	out.flags = string(slices.Compact(flags))
	out.done = true
	return out
}

// partRE matches the parts of a word, such as of camelCase, or of numbers and
// letters.
var partRE = regexp2.MustCompile(`^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$`, regexp2.None)

func splitWord(word string) ([]string, error) {
	var parts []string
	m, err := partRE.FindStringMatch(word)
	for ; m != nil && err == nil; m, err = partRE.FindNextMatch(m) {
		parts = append(parts, m.String())
	}
	return parts, err
}

// tagPhonemes are the phonemes of punctuation by its tag, which has both
// kinds of quotation mark for the straight one.
var tagPhonemes = map[string]string{"-LRB-": "(", "-RRB-": ")", "``": "“", `""`: "”", "''": "”"}

func isPunctTag(tag string) bool {
	switch tag {
	case ".", ",", "-LRB-", "-RRB-", "``", `""`, "''", ":", "$", "#", "NFP":
		return true
	}
	return false
}

// split splits tokens into their parts, and groups those that make up a word:
// that have no spaces between them.  It pronounces punctuation.
func split(tokens []*token) [][]*token {
	var groups [][]*token
	open := false // more parts can join the last group
	currency := ""
	for i, t := range tokens {
		parts := []*token{t}
		if !t.done {
			texts, err := splitWord(t.Text)
			if err == nil && len(texts) > 0 {
				parts = nil
				for _, text := range texts {
					parts = append(parts, &token{Token: Token{Word: Word{Text: text, Tag: t.Tag}}, head: true, flags: t.flags, stress: t.stress})
				}
				parts[len(parts)-1].Space = t.Space
			}
		}
		for j, p := range parts {
			switch {
			case p.done:
			case p.Tag == "$" && currencies[p.Text] != [2]string{}:
				currency = p.Text
				p.set("")
			case p.Tag == ":" && (p.Text == "-" || p.Text == "–"):
				p.set("—")
			case isPunctTag(p.Tag) && strings.Trim(strings.ToLower(p.Text), "abcdefghijklmnopqrstuvwxyz") != "":
				ps, ok := tagPhonemes[p.Tag]
				if !ok {
					ps = strings.Map(func(r rune) rune {
						if strings.ContainsRune(puncts, r) {
							return r
						}
						return -1
					}, p.Text)
				}
				p.set(ps)
			case currency != "":
				if p.Tag != "CD" {
					currency = ""
				} else if j == len(parts)-1 && (i == len(tokens)-1 || tokens[i+1].Tag != "CD") {
					p.currency = currency
				}
			case 0 < j && j < len(parts)-1 && p.Text == "2" && unicode.IsLetter(lastRune(parts[j-1].Text)) && isAlpha(firstRune(parts[j+1].Text)):
				p.alias = "to" // as in "text2speech"
			}
			if p.done || p.alias != "" {
				groups = append(groups, []*token{p})
				open = false
				continue
			}
			if open {
				p.head = false
				groups[len(groups)-1] = append(groups[len(groups)-1], p)
			} else {
				groups = append(groups, []*token{p})
			}
			open = !p.Space
		}
	}
	return groups
}

func firstRune(s string) string { _, n := utf8.DecodeRuneInString(s); return s[:n] }

// see updates ctx with a word that has been pronounced.
func (ctx *context) see(t *token, ps string) {
	ctx.beforeTo = t.Text == "to" || t.Text == "To" || t.Text == "TO" && (t.Tag == "TO" || t.Tag == "IN")
	for _, r := range ps {
		switch {
		case strings.ContainsRune(nonQuotes, r):
			ctx.next = pause
		case strings.ContainsRune(vowels, r):
			ctx.next = vowel
		case strings.ContainsRune(consonants, r):
			ctx.next = consonant
		default:
			continue
		}
		return
	}
}

// guess asks the guesser.
func (g *G2P) guess(word string) (string, error) {
	ps, err := g.guesser.Guess(word)
	if err != nil {
		return "", fmt.Errorf("while guessing how to say %q: %w", word, err)
	}
	return ps, nil
}

// pronounce sets the phonemes of a group, and updates ctx.
func (g *G2P) pronounce(group []*token, ctx *context) error {
	if len(group) == 1 {
		t := group[0]
		if !t.done {
			ps := g.lex.pronounce(t, *ctx)
			if ps == "" {
				var err error
				if ps, err = g.guess(t.Text); err != nil {
					return err
				}
			}
			t.set(ps)
		}
		ctx.see(t, t.Phonemes)
		return nil
	}
	// From the end, find the most parts that make a word together.  misaki
	// tries any number of them, which takes too long for what isn't a word.
	const most = 32
	for left, right := 0, len(group); left < right; {
		left = max(left, right-most)
		t := merge(group[left:right])
		if ps := g.lex.pronounce(t, *ctx); ps != "" {
			group[left].set(ps)
			for _, p := range group[left+1 : right] {
				p.set("")
			}
			ctx.see(t, ps)
			left, right = 0, left
			continue
		}
		if left+1 < right {
			left++
			continue
		}
		right--
		left = 0
		if p := group[right]; only(p.Text, junk) {
			p.set("")
			continue
		}
		// There's a part that can't be pronounced, so guess all of it.
		ps, err := g.guess(merge(group).Text)
		if err != nil {
			return err
		}
		for _, p := range group {
			p.set("")
		}
		group[0].set(ps)
		return nil
	}
	resolve(group)
	return nil
}

// resolve decides how the parts of a word that were pronounced separately go
// together: as words, or as one with a single main stress.
func resolve(group []*token) {
	kinds := map[int]bool{}
	apart := false
	for i, t := range group {
		apart = apart || t.Space && i < len(group)-1 || strings.Contains(t.Text, "/")
		for _, r := range t.Text {
			switch {
			case strings.ContainsRune(junk, r):
			case unicode.IsLetter(r):
				kinds[0] = true
			case r >= '0' && r <= '9':
				kinds[1] = true
			default:
				kinds[2] = true
			}
		}
	}
	if apart || len(kinds) > 1 {
		for _, t := range group[1:] {
			t.prespace = true
		}
		return
	}
	type part struct {
		stressed, weight int
		t                *token
	}
	var parts []part
	stressed := 0
	for _, t := range group {
		if t.Phonemes == "" {
			continue
		}
		p := part{t: t}
		if strings.Contains(t.Phonemes, primaryStress) {
			p.stressed = 1
			stressed++
		}
		for _, r := range t.Phonemes {
			p.weight++
			if strings.ContainsRune("AIOQWYʤʧ", r) {
				p.weight++
			}
		}
		parts = append(parts, p)
	}
	weaken := func(p part) { p.t.Phonemes = applyStress(p.t.Phonemes, at(-0.5)) }
	if len(parts) == 2 && utf8.RuneCountInString(parts[0].t.Text) == 1 {
		weaken(parts[1])
		return
	}
	if len(parts) < 2 || stressed <= (len(parts)+1)/2 {
		return
	}
	slices.SortStableFunc(parts, func(a, b part) int {
		return cmp.Or(cmp.Compare(a.stressed, b.stressed), cmp.Compare(a.weight, b.weight))
	})
	for _, p := range parts[:len(parts)/2] {
		weaken(p)
	}
}
