// Command kokoro-web serves a web page that speaks the text you type, with the
// Kokoro text-to-speech model.  See the README for the models it needs.
package main

import (
	"context"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	kokoro "github.com/ahmedtd/ml-kokoro"
	"github.com/ahmedtd/ml-kokoro/g2p"
	"github.com/ahmedtd/ml/models/hfhub"
	"github.com/ahmedtd/ml/toolbox/accel"
	"github.com/ahmedtd/ml/toolbox/simdops"
)

func main() {
	log.SetFlags(0)
	log.SetPrefix("kokoro-web: ")
	listen := flag.String("listen", "127.0.0.1:8080", "the address to serve on")
	staticDir := flag.String("static-dir", "", "serve the page from this directory, instead of the copy in the binary, to edit it")
	model := flag.String("model", kokoro.Repo, "the model: a directory, or a Hugging Face model in its cache")
	tagger := flag.String("tagger", g2p.TaggerRepo, "the spaCy model that finds parts of speech, like -model")
	guesser := flag.String("guesser", g2p.GuesserRepo, "the model that pronounces unknown words, like -model")
	accelerator := accel.Flag(nil)
	flag.Parse()
	if flag.NArg() > 0 {
		flag.Usage()
		os.Exit(2)
	}
	if err := run(*listen, *staticDir, *model, *tagger, *guesser, *accelerator); err != nil {
		log.Fatal(err)
	}
}

func run(listen, staticDir, modelName, taggerName, guesserName, accelerator string) error {
	var dirs [3]string
	for i, name := range []string{modelName, taggerName, guesserName} {
		dir, err := hfhub.Resolve(name)
		if err != nil {
			return err
		}
		dirs[i] = dir
	}
	g, closeG2P, err := g2p.Open(&simdops.Accelerator{}, dirs[1], dirs[2])
	if err != nil {
		return err
	}
	defer closeG2P()
	acc, closeAcc, desc, err := accel.Open(accelerator, log.Printf)
	if err != nil {
		return err
	}
	defer closeAcc()
	m, err := kokoro.Open(acc, dirs[0])
	if err != nil {
		return err
	}
	defer m.Close()
	voices, err := openVoices(filepath.Join(dirs[0], "voices"))
	if err != nil {
		return err
	}

	var files fs.FS = static()
	if staticDir != "" {
		files = os.DirFS(staticDir)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	eng := &engine{g: g, model: m, voices: voices}
	// The models can't be closed while a request uses them.
	defer eng.mu.Lock()
	server := &http.Server{
		Addr:              listen,
		Handler:           newHandler(files, eng),
		ReadHeaderTimeout: 10 * time.Second,
		// Stop speaking when the server is stopped.
		BaseContext: func(net.Listener) context.Context { return ctx },
	}
	served := make(chan error, 1)
	go func() { served <- server.ListenAndServe() }()
	log.Printf("running on %s; open http://%s", desc, listen)
	select {
	case err := <-served:
		return err
	case <-ctx.Done():
	}
	stopCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := server.Shutdown(stopCtx); err != nil {
		return server.Close()
	}
	return nil
}

// openVoices reads the American voices in a directory.  package g2p only has
// American pronunciations.
func openVoices(dir string) (map[string]*kokoro.Voice, error) {
	paths, err := filepath.Glob(filepath.Join(dir, "a[fm]_*.pt"))
	if err != nil {
		return nil, err
	}
	voices := map[string]*kokoro.Voice{}
	for _, path := range paths {
		v, err := kokoro.OpenVoice(path)
		if err != nil {
			return nil, err
		}
		voices[strings.TrimSuffix(filepath.Base(path), ".pt")] = v
	}
	if len(voices) == 0 {
		return nil, fmt.Errorf("there are no American voices in %s", dir)
	}
	return voices, nil
}
