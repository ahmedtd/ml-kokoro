package g2p

import (
	"strconv"
	"strings"
)

// The names of numbers, in English.  They're the same as those of Python's
// num2words library, which misaki uses.

var (
	smallNumbers = strings.Fields("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen")
	tens         = strings.Fields("- - twenty thirty forty fifty sixty seventy eighty ninety")
	// thousands are the names of the powers of 1000.
	thousands = append([]string{"", "thousand"}, strings.Fields("million billion trillion quadrillion quintillion sextillion septillion octillion nonillion decillion undecillion duodecillion tredecillion quattuordecillion quindecillion sexdecillion septdecillion octodecillion novemdecillion vigintillion")...)

	ordinals = map[string]string{
		"one": "first", "two": "second", "three": "third", "five": "fifth",
		"eight": "eighth", "nine": "ninth", "twelve": "twelfth",
	}
)

// below1000 names a number less than 1000.
func below1000(n int) string {
	switch {
	case n < 20:
		return smallNumbers[n]
	case n < 100:
		s := tens[n/10]
		if n%10 != 0 {
			s += "-" + smallNumbers[n%10]
		}
		return s
	}
	s := smallNumbers[n/100] + " hundred"
	if n%100 != 0 {
		s += " and " + below1000(n%100)
	}
	return s
}

// cardinal names a number, given its decimal digits, such as "one thousand,
// two hundred and five".  Numbers too large to have a name are named digit by
// digit.
func cardinal(digits string) string {
	digits = strings.TrimLeft(digits, "0")
	if digits == "" {
		return smallNumbers[0]
	}
	if len(digits) > 3*len(thousands) {
		var out []string
		for _, d := range digits {
			out = append(out, smallNumbers[d-'0'])
		}
		return strings.Join(out, " ")
	}
	var s string
	for len(digits) > 0 {
		n := (len(digits) - 1) / 3 * 3 // digits after this group
		group, _ := strconv.Atoi(digits[:len(digits)-n])
		digits = digits[len(digits)-n:]
		if group == 0 {
			continue
		}
		if s != "" {
			if n == 0 && group < 100 {
				s += " and "
			} else {
				s += ", "
			}
		}
		s += below1000(group)
		if n > 0 {
			s += " " + thousands[n/3]
		}
	}
	return s
}

// ordinal names a number's position, such as "twenty-first".
func ordinal(digits string) string {
	s := cardinal(digits)
	i := strings.LastIndexAny(s, " -") + 1
	last := s[i:]
	if o, ok := ordinals[last]; ok {
		return s[:i] + o
	}
	if strings.HasSuffix(last, "y") {
		last = last[:len(last)-1] + "ie"
	}
	return s[:i] + last + "th"
}

// year names a year of four digits, such as "nineteen eighty-four".
func year(digits string) string {
	n, _ := strconv.Atoi(digits)
	high, low := n/100, n%100
	if high == 0 || high%10 == 0 && low < 10 {
		return cardinal(digits)
	}
	s := below1000(high) + " "
	switch {
	case low == 0:
		return s + "hundred"
	case low < 10:
		return s + "oh-" + below1000(low)
	}
	return s + below1000(low)
}

// decimal names a number with a decimal point, such as "three point five".
// Zeros at the end aren't said, so 3.50 is the same as 3.5, and 3.0 as 3.
//
// misaki rounds numbers to a float64, and isn't exact about their last digits.
func decimal(s string) string {
	whole, frac, _ := strings.Cut(s, ".")
	name := cardinal(whole)
	frac = strings.TrimRight(frac, "0")
	if frac != "" {
		name += " point"
	}
	for _, d := range frac {
		name += " " + smallNumbers[d-'0']
	}
	return name
}
