package g2p

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

// The dictionaries are misaki's: gold has been checked, and silver hasn't.

//go:embed data/us_gold.json.gz
var usGold []byte

//go:embed data/us_silver.json.gz
var usSilver []byte

// entry is a word's pronunciations.
type entry struct {
	phonemes string // by default
	// byTag are those for some parts of speech, or "None", the end of a
	// phrase.  An empty one means that the word is spelled out.
	byTag map[string]string
}

func (e *entry) UnmarshalJSON(b []byte) error {
	if b[0] == '"' {
		return json.Unmarshal(b, &e.phonemes)
	}
	if err := json.Unmarshal(b, &e.byTag); err != nil { // null leaves ""
		return err
	}
	e.phonemes = e.byTag["DEFAULT"]
	return nil
}

type dictionary map[string]entry

func loadDictionary(gz []byte) (dictionary, error) {
	r, err := gzip.NewReader(bytes.NewReader(gz))
	if err != nil {
		return nil, err
	}
	var d dictionary
	if err := json.NewDecoder(r).Decode(&d); err != nil {
		return nil, err
	}
	return d, nil
}

// get looks a word up.  A word that's only in the dictionary in lower case is
// also found capitalized, and the other way around.
func (d dictionary) get(word string) (entry, bool) {
	if e, ok := d[word]; ok {
		return e, true
	}
	if utf8.RuneCountInString(word) < 2 {
		return entry{}, false
	}
	lower := strings.ToLower(word)
	other := lower
	if word == lower {
		other = capitalize(lower)
	} else if word != capitalize(lower) {
		return entry{}, false
	}
	e, ok := d[other]
	return e, ok
}

func (d dictionary) has(word string) bool {
	_, ok := d.get(word)
	return ok
}

func capitalize(lower string) string {
	r, n := utf8.DecodeRuneInString(lower)
	return string(unicode.ToUpper(r)) + lower[n:]
}

// lexicon pronounces words that are in the dictionaries, or are made from
// those that are, and numbers.
type lexicon struct {
	gold, silver dictionary
}

var loadLexicon = sync.OnceValues(func() (*lexicon, error) {
	gold, err := loadDictionary(usGold)
	if err != nil {
		return nil, fmt.Errorf("us_gold: %w", err)
	}
	silver, err := loadDictionary(usSilver)
	if err != nil {
		return nil, fmt.Errorf("us_silver: %w", err)
	}
	return &lexicon{gold, silver}, nil
})

const (
	primaryStress   = "ˈ"
	secondaryStress = "ˌ"

	vowels     = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ"
	consonants = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ"
	// flapVowels are what comes before a t that's flapped before -ed or
	// -ing, as in "waiting".
	flapVowels = "AIOWYiuæɑəɛɪɹʊʌ"
)

// level is how much to stress a word, from -2, not at all, to 2; nil leaves
// it as it is in the dictionary.
type level = *float64

func at(v float64) level { return &v }

func applyStress(ps string, s level) string {
	if s == nil {
		return ps
	}
	hasPrimary, hasSecondary := strings.Contains(ps, primaryStress), strings.Contains(ps, secondaryStress)
	add := func(mark string) string {
		if i := strings.IndexAny(ps, vowels); i >= 0 {
			return ps[:i] + mark + ps[i:]
		}
		return ps
	}
	switch v := *s; {
	case v < -1:
		return strings.NewReplacer(primaryStress, "", secondaryStress, "").Replace(ps)
	case v == -1 || (v == 0 || v == -0.5) && hasPrimary:
		return strings.ReplaceAll(strings.ReplaceAll(ps, secondaryStress, ""), primaryStress, secondaryStress)
	case (v == 0 || v == 0.5 || v == 1) && !hasPrimary && !hasSecondary:
		return add(secondaryStress)
	case v >= 1 && !hasPrimary && hasSecondary:
		return strings.ReplaceAll(ps, secondaryStress, primaryStress)
	case v > 1 && !hasPrimary && !hasSecondary:
		return add(primaryStress)
	}
	return ps
}

// context is what a word's pronunciation depends on in the words after it.
type context struct {
	// next is the kind of sound that comes next.
	next sound
	// beforeTo is whether the next word is "to".
	beforeTo bool
}

type sound int

const (
	pause sound = iota // the end, or punctuation
	vowel
	consonant
)

// The methods below return "" for words they can't pronounce.

// spell pronounces a word's letters.
func (l *lexicon) spell(word string) string {
	var b strings.Builder
	for _, r := range word {
		if !unicode.IsLetter(r) {
			continue
		}
		e, ok := l.gold.get(strings.ToUpper(string(r)))
		if !ok {
			return ""
		}
		b.WriteString(e.phonemes)
	}
	ps := applyStress(b.String(), at(0))
	// Stress the last letter.
	if i := strings.LastIndex(ps, secondaryStress); i >= 0 {
		ps = ps[:i] + primaryStress + ps[i+len(secondaryStress):]
	}
	return ps
}

var symbols = map[string]string{"%": "percent", "&": "and", "+": "plus", "@": "at"}

// special pronounces symbols, abbreviations, and the short words that depend
// on what comes next.
func (l *lexicon) special(word, tag string, s level, ctx context) string {
	noun := strings.HasPrefix(tag, "NN")
	if tag == "ADD" { // an address
		switch word {
		case ".":
			return l.lookup("dot", "", at(-0.5), &ctx)
		case "/":
			return l.lookup("slash", "", at(-0.5), &ctx)
		}
	}
	if name, ok := symbols[word]; ok {
		return l.lookup(name, "", nil, &ctx)
	}
	if strings.Contains(strings.Trim(word, "."), ".") && isAlpha(strings.ReplaceAll(word, ".", "")) {
		longest := 0
		for _, part := range strings.Split(word, ".") {
			longest = max(longest, utf8.RuneCountInString(part))
		}
		if longest < 3 {
			return l.spell(word)
		}
	}
	switch word {
	case "a", "A":
		if tag == "DT" {
			return "ɐ"
		}
		return "ˈA"
	case "am", "Am", "AM":
		if noun {
			return l.spell(word)
		}
		if ctx.next == pause || word != "am" || s != nil && *s > 0 {
			return l.gold["am"].phonemes
		}
		return "ɐm"
	case "an", "An", "AN":
		if word == "AN" && noun {
			return l.spell(word)
		}
		return "ɐn"
	case "I":
		if tag == "PRP" {
			return secondaryStress + "I"
		}
	case "by", "By", "BY":
		if parentTag(tag) == "ADV" {
			return "bˈI"
		}
	case "to", "To", "TO":
		if word == "TO" && tag != "TO" && tag != "IN" {
			break
		}
		switch ctx.next {
		case vowel:
			return "tʊ"
		case consonant:
			return "tə"
		}
		return l.gold["to"].phonemes
	case "in", "In", "IN":
		if word == "IN" && tag == "NNP" {
			break
		}
		if ctx.next == pause || tag != "IN" {
			return primaryStress + "ɪn"
		}
		return "ɪn"
	case "the", "The", "THE":
		if word == "THE" && tag != "DT" {
			break
		}
		if ctx.next == vowel {
			return "ði"
		}
		return "ðə"
	case "used", "Used", "USED":
		if (tag == "VBD" || tag == "JJ") && ctx.beforeTo {
			return l.gold["used"].byTag["VBD"]
		}
		return l.gold["used"].phonemes
	}
	if lower := strings.ToLower(word); tag == "IN" && (lower == "vs" || lower == "vs.") {
		return l.lookup("versus", "", nil, &ctx)
	}
	return ""
}

// parentTag returns the part of speech, as the dictionaries have it, of a Penn
// Treebank tag.
func parentTag(tag string) string {
	for _, p := range []struct{ prefix, parent string }{
		{"VB", "VERB"}, {"NN", "NOUN"}, {"ADV", "ADV"}, {"RB", "ADV"}, {"ADJ", "ADJ"}, {"JJ", "ADJ"},
	} {
		if strings.HasPrefix(tag, p.prefix) {
			return p.parent
		}
	}
	return tag
}

// known reports whether lookup can pronounce a word.
func (l *lexicon) known(word string) bool {
	if l.gold.has(word) || symbols[word] != "" || l.silver.has(word) {
		return true
	}
	if !isAlpha(word) || !isLexical(word) {
		return false
	}
	return len(word) == 1 || word == strings.ToUpper(word) && l.gold.has(strings.ToLower(word)) ||
		word[1:] == strings.ToUpper(word[1:])
}

// lookup pronounces a word that's in the dictionaries, or else spells it.  ctx
// may be nil.
func (l *lexicon) lookup(word, tag string, s level, ctx *context) string {
	name := false
	if word == strings.ToUpper(word) && !l.gold.has(word) {
		word = strings.ToLower(word)
		name = tag == "NNP"
	}
	e, ok := l.gold.get(word)
	if !ok && !name {
		e, _ = l.silver.get(word)
	}
	ps := e.phonemes
	if e.byTag != nil {
		if _, ok := e.byTag["None"]; ok && ctx != nil && ctx.next == pause {
			tag = "None"
		} else if _, ok := e.byTag[tag]; !ok {
			tag = parentTag(tag)
		}
		if p, ok := e.byTag[tag]; ok {
			ps = p
		}
	}
	if ps == "" || name && !strings.Contains(ps, primaryStress) {
		if spelled := l.spell(word); spelled != "" {
			return spelled
		}
	}
	return applyStress(ps, s)
}

// The endings -s, -ed and -ing, given the phonemes of what they're added to.
// See Wiktionary's pages for each.

func lastRune(s string) rune { r, _ := utf8.DecodeLastRuneInString(s); return r }

func addS(stem string) string {
	switch last := lastRune(stem); {
	case stem == "":
		return ""
	case strings.ContainsRune("ptkfθ", last):
		return stem + "s"
	case strings.ContainsRune("szʃʒʧʤ", last):
		return stem + "ᵻz"
	}
	return stem + "z"
}

// flapped returns stem without its final t, if that is flapped before an
// ending that starts with a vowel.
func flapped(stem string) (string, bool) {
	rest, ok := strings.CutSuffix(stem, "t")
	return rest, ok && rest != "" && strings.ContainsRune(flapVowels, lastRune(rest))
}

func addED(stem string) string {
	switch last := lastRune(stem); {
	case stem == "":
		return ""
	case strings.ContainsRune("pkfθʃsʧ", last):
		return stem + "t"
	case last == 'd':
		return stem + "ᵻd"
	case last != 't':
		return stem + "d"
	case stem == "t":
		return stem + "ɪd"
	}
	if rest, ok := flapped(stem); ok {
		return rest + "ɾᵻd"
	}
	return stem + "ᵻd"
}

func addING(stem string) string {
	if stem == "" {
		return ""
	}
	if rest, ok := flapped(stem); ok {
		return rest + "ɾɪŋ"
	}
	return stem + "ɪŋ"
}

func (l *lexicon) wordS(word, tag string, s level, ctx *context) string {
	n := utf8.RuneCountInString(word)
	if n < 3 || !strings.HasSuffix(word, "s") {
		return ""
	}
	var stem string
	b := len(word)
	switch {
	case !strings.HasSuffix(word, "ss") && l.known(word[:b-1]):
		stem = word[:b-1]
	case (strings.HasSuffix(word, "'s") || n > 4 && strings.HasSuffix(word, "es") && !strings.HasSuffix(word, "ies")) && l.known(word[:b-2]):
		stem = word[:b-2]
	case n > 4 && strings.HasSuffix(word, "ies") && l.known(word[:b-3]+"y"):
		stem = word[:b-3] + "y"
	default:
		return ""
	}
	return addS(l.lookup(stem, tag, s, ctx))
}

func (l *lexicon) wordED(word, tag string, s level, ctx *context) string {
	n := utf8.RuneCountInString(word)
	if n < 4 || !strings.HasSuffix(word, "d") {
		return ""
	}
	var stem string
	b := len(word)
	switch {
	case !strings.HasSuffix(word, "dd") && l.known(word[:b-1]):
		stem = word[:b-1]
	case n > 4 && strings.HasSuffix(word, "ed") && !strings.HasSuffix(word, "eed") && l.known(word[:b-2]):
		stem = word[:b-2]
	default:
		return ""
	}
	return addED(l.lookup(stem, tag, s, ctx))
}

func (l *lexicon) wordING(word, tag string, s level, ctx *context) string {
	n := utf8.RuneCountInString(word)
	stem, ok := strings.CutSuffix(word, "ing")
	if n < 5 || !ok {
		return ""
	}
	switch b := len(stem); {
	case n > 5 && l.known(stem):
	case l.known(stem + "e"):
		stem += "e"
	case n > 5 && (strings.HasSuffix(stem, "ck") || stem[b-1] == stem[b-2] && strings.IndexByte("bcdgklmnprstvxz", stem[b-1]) >= 0) && l.known(stem[:b-1]):
		stem = stem[:b-1] // as in "running" or "picnicking"
	default:
		return ""
	}
	return addING(l.lookup(stem, tag, s, ctx))
}

// word pronounces a word that isn't a number.
func (l *lexicon) word(word, tag string, s level, ctx context) string {
	if ps := l.special(word, tag, s, ctx); ps != "" {
		return ps
	}
	n := utf8.RuneCountInString(word)
	lower := strings.ToLower(word)
	_, first := utf8.DecodeRuneInString(word)
	rest := word[first:]
	if n > 1 && word != lower && isAlpha(strings.ReplaceAll(word, "'", "")) && (tag != "NNP" || n > 7) &&
		!l.gold.has(word) && !l.silver.has(word) && (word == strings.ToUpper(word) || rest == strings.ToLower(rest)) &&
		(l.gold.has(lower) || l.silver.has(lower) || l.wordS(lower, tag, s, &ctx) != "" ||
			l.wordED(lower, tag, s, &ctx) != "" || l.wordING(lower, tag, s, &ctx) != "") {
		word = lower
	}
	if l.known(word) {
		return l.lookup(word, tag, s, &ctx)
	}
	if stem, ok := strings.CutSuffix(word, "s'"); ok && l.known(stem+"'s") {
		return l.lookup(stem+"'s", tag, s, &ctx)
	}
	if stem, ok := strings.CutSuffix(word, "'"); ok && l.known(stem) {
		return l.lookup(stem, tag, s, &ctx)
	}
	if ps := l.wordS(word, tag, s, &ctx); ps != "" {
		return ps
	}
	if ps := l.wordED(word, tag, s, &ctx); ps != "" {
		return ps
	}
	if s == nil {
		s = at(0.5)
	}
	return l.wordING(word, tag, s, &ctx)
}

// currencies are the names of each currency's unit, and hundredths of it.
var currencies = map[string][2]string{
	"$": {"dollar", "cent"},
	"£": {"pound", "pence"},
	"€": {"euro", "cent"},
}

func isOrdinalSuffix(s string) bool { return s == "st" || s == "nd" || s == "rd" || s == "th" }

// number pronounces a number, which may have a suffix, as in "1980s".  head is
// whether it starts a word: otherwise, as in "A380", it's read in pairs of
// digits.  The flags are characters that change how it's read: "&" says "and"
// where British English does, "n" shortens that to "n", and "a" says "a
// hundred" for "one hundred".
func (l *lexicon) number(word, currency string, head bool, flags string) string {
	digits := strings.TrimRight(word, "abcdefghijklmnopqrstuvwxyz'")
	suffix := word[len(digits):]
	word = digits
	var parts []string
	failed := false
	add := func(ps string) {
		failed = failed || ps == ""
		parts = append(parts, ps)
	}
	has := func(flag string) bool { return strings.Contains(flags, flag) }
	// say adds the words of a number's name.
	say := func(name string, first bool) {
		words := strings.FieldsFunc(name, func(r rune) bool { return r < 'a' || r > 'z' })
		for i, w := range words {
			switch {
			case w == "and" && !has("&"):
				if has("n") && len(parts) > 0 {
					parts[len(parts)-1] += "ən"
				}
			case first && i == 0 && len(words) > 1 && w == "one" && has("a"):
				add("ə")
			case w == "point":
				add(l.lookup(w, "", at(-2), nil))
			default:
				add(l.lookup(w, "", nil, nil))
			}
		}
	}
	each := func(digits string) {
		for i := range len(digits) {
			say(cardinal(digits[i:i+1]), false)
		}
	}

	if rest, ok := strings.CutPrefix(word, "-"); ok {
		add(l.lookup("minus", "", nil, nil))
		word = rest
	}
	bare := strings.ReplaceAll(word, ",", "")
	points := strings.Count(word, ".")
	units, isCurrency := currencies[currency]
	if _, cents, ok := strings.Cut(word, "."); isCurrency && ok && (points > 1 || len(cents) > 2) {
		isCurrency = false
	}
	switch {
	case isDigits(word) && isOrdinalSuffix(suffix):
		say(ordinal(word), true)
	case len(parts) == 0 && len(word) == 4 && currencies[currency] == [2]string{} && isDigits(word):
		say(year(word), true)
	case !head && points == 0:
		switch {
		case bare[0] == '0' || len(bare) > 3:
			each(bare)
		case len(bare) == 3 && bare[1:] != "00":
			say(cardinal(bare[:1]), true)
			if bare[1] == '0' {
				add(l.lookup("O", "", at(-2), nil))
				say(cardinal(bare[2:]), false)
			} else {
				say(cardinal(bare[1:]), false)
			}
		default:
			say(cardinal(bare), true)
		}
	case points > 1 || !head:
		for i, num := range strings.Split(bare, ".") {
			switch {
			case num == "":
			case num[0] == '0' || len(num) != 2 && strings.Trim(num[1:], "0") != "":
				each(num)
			default:
				say(cardinal(num), i == 0)
			}
		}
	case isCurrency:
		whole, cents, _ := strings.Cut(bare, ".")
		amounts := []string{strings.TrimLeft(whole, "0"), strings.TrimLeft(cents, "0")}
		said := false
		for i, amount := range amounts {
			// Leave out zeros, other than of dollars if there are no cents.
			if amount == "" && (i == 1 || amounts[1] != "") {
				continue
			}
			if said {
				add(l.lookup("and", "", nil, nil))
			}
			say(cardinal(amount), !said)
			if unit := units[i]; amount == "1" || unit == "pence" {
				add(l.lookup(unit, "", nil, nil))
			} else {
				add(l.wordS(unit+"s", "", nil, nil))
			}
			said = true
		}
	case points == 0 && isOrdinalSuffix(suffix):
		say(ordinal(bare), true)
	case points == 0:
		say(cardinal(bare), true)
	case bare[0] == '.':
		say("point", true)
		each(bare[1:])
	default:
		say(decimal(bare), true)
	}
	if len(parts) == 0 || failed {
		return ""
	}
	ps := strings.Join(parts, " ")
	switch suffix {
	case "s", "'s":
		return addS(ps)
	case "ed", "'d":
		return addED(ps)
	case "ing":
		return addING(ps)
	}
	return ps
}

// isNumber reports whether number can pronounce a word.
func isNumber(word string, head bool) bool {
	if !strings.ContainsAny(word, "0123456789") {
		return false
	}
	for _, s := range []string{"ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s"} {
		if rest, ok := strings.CutSuffix(word, s); ok {
			word = rest
			break
		}
	}
	if head {
		word = strings.TrimPrefix(word, "-")
	}
	return strings.Trim(word, "0123456789,.") == "" || strings.IndexFunc(word, func(r rune) bool {
		return !strings.ContainsRune("0123456789,.", r)
	}) < 0
}

// pronounce returns a token's phonemes, or "" if it's unknown.
func (l *lexicon) pronounce(t *token, ctx context) string {
	word := t.Text
	if t.alias != "" {
		word = t.alias
	}
	word = strings.NewReplacer("‘", "'", "’", "'").Replace(word)
	word = strings.Map(asciiDigit, norm.NFKC.String(word))

	var s level
	if word != strings.ToLower(word) {
		s = at(0.5)
		if word == strings.ToUpper(word) {
			s = at(2)
		}
	}
	ps := l.word(word, t.Tag, s, ctx)
	if ps != "" {
		if units, ok := currencies[t.currency]; ok {
			ps += " " + l.wordS(units[0]+"s", "", nil, nil)
		}
	} else if isNumber(word, t.head) {
		ps = l.number(word, t.currency, t.head, t.flags)
	}
	return applyStress(ps, t.stress)
}

// asciiDigit converts a decimal digit in any script.
func asciiDigit(r rune) rune {
	if r < utf8.RuneSelf || !unicode.IsDigit(r) {
		return r
	}
	// Each script's digits are 10 characters in a row.
	for _, rg := range unicode.Nd.R16 {
		if rune(rg.Lo) <= r && r <= rune(rg.Hi) {
			return '0' + (r-rune(rg.Lo))%10
		}
	}
	for _, rg := range unicode.Nd.R32 {
		if rune(rg.Lo) <= r && r <= rune(rg.Hi) {
			return '0' + (r-rune(rg.Lo))%10
		}
	}
	return r
}

func isAlpha(s string) bool {
	return s != "" && strings.IndexFunc(s, func(r rune) bool { return !unicode.IsLetter(r) }) < 0
}

func isDigits(s string) bool {
	return s != "" && strings.Trim(s, "0123456789") == ""
}

// isLexical reports whether s has only characters that are in the
// dictionaries' words.
func isLexical(s string) bool {
	for _, r := range s {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r == '\'' || r == '-') {
			return false
		}
	}
	return true
}
