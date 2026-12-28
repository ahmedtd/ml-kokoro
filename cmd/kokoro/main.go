// Command kokoro speaks phonemes into a WAV file, with the Kokoro
// text-to-speech model:
//
//	hf download hexgrad/Kokoro-82M
//	kokoro -o hello.wav 'həlˈO wˈɜɹld!'
package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	kokoro "github.com/ahmedtd/ml-kokoro"
	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/toolbox/accel"
)

func main() {
	log.SetFlags(0)
	log.SetPrefix("kokoro: ")
	model := flag.String("model", kokoro.Repo, "the model: a directory, or a Hugging Face model in its cache")
	voice := flag.String("voice", "af_heart", "the voice: one of the model's, or a .pt file")
	speed := flag.Float64("speed", 1, "the speed of the speech")
	out := flag.String("o", "out.wav", "the WAV file to write")
	accelerator := accel.Flag(nil)
	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(), "usage: kokoro [flags] phonemes\n")
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() != 1 {
		flag.Usage()
		os.Exit(2)
	}
	if err := run(*model, *voice, *accelerator, *out, flag.Arg(0), *speed); err != nil {
		log.Fatal(err)
	}
}

func run(model, voice, accelerator, out, phonemes string, speed float64) error {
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

	if _, unknown := m.Config.Encode(phonemes); len(unknown) > 0 {
		log.Printf("leaving out what isn't a phoneme: %q", string(unknown))
	}
	start = time.Now()
	audio, err := m.Synthesize(phonemes, v, kokoro.Options{Speed: speed})
	if err != nil {
		return err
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
