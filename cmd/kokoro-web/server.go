package main

import (
	"context"
	"embed"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io/fs"
	"log"
	"maps"
	"math"
	"mime"
	"net/http"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"

	kokoro "github.com/ahmedtd/ml-kokoro"
	"github.com/ahmedtd/ml-kokoro/g2p"
)

//go:embed static
var staticFS embed.FS

func static() fs.FS {
	files, err := fs.Sub(staticFS, "static")
	if err != nil {
		panic(err)
	}
	return files
}

// request is the body of a request to speak.
type request struct {
	Text  string  `json:"text"`
	Voice string  `json:"voice"`
	Speed float64 `json:"speed"`
}

const (
	maxText  = 20000 // characters
	minSpeed = 0.5
	maxSpeed = 2
)

// passage is a part of the speech.  A response is one or more of these, each a
// line of JSON, sent as soon as it's ready.
type passage struct {
	Text     string `json:"text,omitempty"`
	Phonemes string `json:"phonemes,omitempty"`
	// Audio is 16-bit little-endian samples; in JSON, that's in base64.
	Audio []byte `json:"audio,omitempty"`
	// Error is why the speech ends early.
	Error string `json:"error,omitempty"`
}

// speaker is what the handler needs from an engine.
type speaker interface {
	voiceNames() []string
	// speak calls send for each passage, until ctx is done.
	speak(ctx context.Context, r request, send func(passage) error) error
}

// engine speaks with the real models, for one request at a time.
type engine struct {
	mu     sync.Mutex // guards g and model
	g      *g2p.G2P
	model  *kokoro.Model
	voices map[string]*kokoro.Voice
}

func (e *engine) voiceNames() []string { return slices.Sorted(maps.Keys(e.voices)) }

func (e *engine) speak(ctx context.Context, r request, send func(passage) error) error {
	for _, paragraph := range g2p.Paragraphs(r.Text) {
		e.mu.Lock()
		if err := ctx.Err(); err != nil {
			e.mu.Unlock()
			return err
		}
		tokens, err := e.g.Convert(paragraph)
		e.mu.Unlock()
		if err != nil {
			return err
		}
		for _, chunk := range g2p.Chunks(tokens, e.model.Config.MaxPhonemes()) {
			p := passage{Text: g2p.Text(chunk), Phonemes: g2p.Phonemes(chunk)}
			if ids, _ := e.model.Config.Encode(p.Phonemes); len(ids) == 0 {
				continue
			}
			e.mu.Lock()
			err := ctx.Err()
			var audio []float32
			if err == nil {
				audio, err = e.model.Synthesize(p.Phonemes, e.voices[r.Voice], kokoro.Options{Speed: r.Speed})
			}
			e.mu.Unlock()
			if err != nil {
				return err
			}
			p.Audio = samples(audio)
			if err := send(p); err != nil {
				return err
			}
		}
	}
	return nil
}

// samples converts audio to 16-bit samples.
func samples(audio []float32) []byte {
	b := make([]byte, 0, 2*len(audio))
	for _, v := range audio {
		b = binary.LittleEndian.AppendUint16(b, uint16(int16(math.Round(32767*float64(min(max(v, -1), 1))))))
	}
	return b
}

func newHandler(files fs.FS, s speaker) http.Handler {
	mux := http.NewServeMux()
	page := http.FileServerFS(files)
	mux.HandleFunc("GET /", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-cache")
		page.ServeHTTP(w, r)
	})
	mux.HandleFunc("GET /api/config", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{
			"voices": s.voiceNames(), "sampleRate": kokoro.SampleRate,
			"maxText": maxText, "minSpeed": minSpeed, "maxSpeed": maxSpeed,
		})
	})
	mux.HandleFunc("POST /api/speak", func(w http.ResponseWriter, r *http.Request) { serveSpeak(w, r, s) })
	return mux
}

func serveSpeak(w http.ResponseWriter, r *http.Request, s speaker) {
	// Browsers don't let other sites' pages send this type.
	if t, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); t != "application/json" {
		http.Error(w, "The request has to be JSON.", http.StatusUnsupportedMediaType)
		return
	}
	var req request
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 8*maxText)).Decode(&req); err != nil {
		http.Error(w, "The request isn't valid.", http.StatusBadRequest)
		return
	}
	problem := ""
	switch {
	case strings.TrimSpace(req.Text) == "":
		problem = "There's no text."
	case utf8.RuneCountInString(req.Text) > maxText:
		problem = fmt.Sprintf("The text is too long. The most is %d characters.", maxText)
	case !slices.Contains(s.voiceNames(), req.Voice):
		problem = "There's no such voice."
	case !(req.Speed >= minSpeed && req.Speed <= maxSpeed):
		problem = fmt.Sprintf("The speed has to be from %v to %v.", minSpeed, maxSpeed)
	}
	if problem != "" {
		http.Error(w, problem, http.StatusBadRequest)
		return
	}

	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("Cache-Control", "no-store")
	enc, rc := json.NewEncoder(w), http.NewResponseController(w)
	sent := false
	send := func(p passage) error {
		sent = true
		if err := enc.Encode(p); err != nil {
			return err
		}
		return rc.Flush()
	}
	err := s.speak(r.Context(), req, send)
	if r.Context().Err() != nil {
		// They've gone, or the server is stopping.  Break the connection, so
		// that it doesn't look like the end of the speech.
		panic(http.ErrAbortHandler)
	}
	if err != nil {
		log.Printf("while speaking: %v", err)
		send(passage{Error: "Something went wrong while speaking. The server's log has the details."})
	} else if !sent {
		send(passage{Error: "There's nothing in the text that can be spoken."})
	}
}
