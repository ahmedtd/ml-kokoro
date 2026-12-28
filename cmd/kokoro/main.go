// Command kokoro speaks English text into a WAV file, with the Kokoro
// text-to-speech model:
//
//	hf download hexgrad/Kokoro-82M
//	hf download spacy/en_core_web_sm
//	hf download PeterReid/graphemes_to_phonemes_en_us
//	kokoro -o hello.wav 'Hello world!'
//
// Without arguments, it reads the text from standard input.  Paragraphs are
// separated by empty lines.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	kokoro "github.com/ahmedtd/ml-kokoro"
	"github.com/ahmedtd/ml-kokoro/g2p"
	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/toolbox/accel"
	"github.com/ahmedtd/ml/toolbox/simdops"
)

// paragraphRE matches what's between paragraphs.
var paragraphRE = regexp.MustCompile(`\n\s*\n`)

func main() {
	log.SetFlags(0)
	log.SetPrefix("kokoro: ")
	model := flag.String("model", kokoro.Repo, "the model: a directory, or a Hugging Face model in its cache")
	voice := flag.String("voice", "af_heart", "the voice: one of the model's, or a .pt file")
	speed := flag.Float64("speed", 1, "the speed of the speech")
	out := flag.String("o", "out.wav", "the WAV file to write")
	phonemes := flag.Bool("phonemes", false, "speak phonemes, instead of text; for example, 'həlˈO wˈɜɹld!'")
	tagger := flag.String("tagger", g2p.TaggerRepo, "the spaCy model that finds parts of speech, like -model")
	guesser := flag.String("guesser", g2p.GuesserRepo, "the model that pronounces unknown words, like -model")
	accelerator := accel.Flag(nil)
	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(), "usage: kokoro [flags] [text]\n")
		flag.PrintDefaults()
	}
	flag.Parse()
	text := strings.Join(flag.Args(), " ")
	if flag.NArg() == 0 {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			log.Fatal(err)
		}
		text = string(b)
	}
	tokens, err := read(text, *phonemes, *tagger, *guesser)
	if err != nil {
		log.Fatal(err)
	}
	if err := run(*model, *voice, *accelerator, *out, tokens, *speed); err != nil {
		log.Fatal(err)
	}
}

// read finds how to pronounce each paragraph of a text, which may be phonemes
// already.
func read(text string, phonemes bool, taggerName, guesserName string) ([][]g2p.Token, error) {
	paragraphs := paragraphRE.Split(text, -1)
	var out [][]g2p.Token
	if phonemes {
		for _, p := range paragraphs {
			var tokens []g2p.Token
			for _, ps := range strings.Fields(p) {
				tokens = append(tokens, g2p.Token{Word: g2p.Word{Space: true}, Phonemes: ps})
			}
			out = append(out, tokens)
		}
		return out, nil
	}
	start := time.Now()
	taggerDir, err := hfhub.Resolve(taggerName)
	if err != nil {
		return nil, err
	}
	guesserDir, err := hfhub.Resolve(guesserName)
	if err != nil {
		return nil, err
	}
	// These are so small that a GPU doesn't help.
	acc := &simdops.Accelerator{}
	tagger, err := g2p.OpenTagger(acc, taggerDir)
	if err != nil {
		return nil, err
	}
	defer tagger.Close()
	guesser, err := g2p.OpenGuesser(acc, guesserDir)
	if err != nil {
		return nil, err
	}
	defer guesser.Close()
	g, err := g2p.New(tagger, guesser)
	if err != nil {
		return nil, err
	}
	loaded := time.Now()
	words := 0
	for _, p := range paragraphs {
		tokens, err := g.Convert(p)
		if err != nil {
			return nil, err
		}
		words += len(tokens)
		out = append(out, tokens)
	}
	log.Printf("read %d words in %.2fs, after loading in %.2fs", words, time.Since(loaded).Seconds(), loaded.Sub(start).Seconds())
	return out, nil
}

func run(model, voice, accelerator, out string, paragraphs [][]g2p.Token, speed float64) error {
	dir, err := hfhub.Resolve(model)
	if err != nil {
		return err
	}
	if !strings.HasSuffix(voice, ".pt") {
		voice = filepath.Join(dir, "voices", voice+".pt")
	}
	v, err := kokoro.OpenVoice(voice)
	if err != nil {
		return err
	}
	acc, closeAcc, desc, err := accel.Open(accelerator, log.Printf)
	if err != nil {
		return err
	}
	defer closeAcc()
	start := time.Now()
	m, err := kokoro.Open(acc, dir)
	if err != nil {
		return err
	}
	defer m.Close()
	log.Printf("loaded on %s in %.2fs", desc, time.Since(start).Seconds())

	start = time.Now()
	var audio []float32
	for _, tokens := range paragraphs {
		phonemes := g2p.Phonemes(tokens)
		log.Printf("phonemes: %s", phonemes)
		if _, unknown := m.Config.Encode(phonemes); len(unknown) > 0 {
			log.Printf("leaving out what isn't a phoneme: %q", string(unknown))
		}
		for part, err := range m.Speak(tokens, v, kokoro.Options{Speed: speed}) {
			if err != nil {
				return err
			}
			audio = append(audio, part...)
		}
	}
	if len(audio) == 0 {
		return errors.New("there's nothing to say")
	}
	log.Printf("spoke %.2fs in %.2fs", float64(len(audio))/kokoro.SampleRate, time.Since(start).Seconds())

	f, err := os.Create(out)
	if err != nil {
		return err
	}
	if err := kokoro.WriteWAV(f, audio); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
