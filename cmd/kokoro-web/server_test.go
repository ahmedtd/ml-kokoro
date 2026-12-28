package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// fake speaks each word of the text as a passage.  The word "fail" fails.
type fake struct{}

func (fake) voiceNames() []string { return []string{"af_one", "am_two"} }

func (fake) speak(ctx context.Context, r request, send func(passage) error) error {
	for _, w := range strings.Fields(r.Text) {
		if w == "fail" {
			return errors.New("secret details")
		}
		if w == "..." {
			continue
		}
		if err := send(passage{Text: w, Phonemes: w, Audio: samples([]float32{0, 1, -2})}); err != nil {
			return err
		}
	}
	return nil
}

func TestSpeak(t *testing.T) {
	h := newHandler(static(), fake{})
	for _, c := range []struct {
		name, contentType, body string
		status                  int
		want                    string // passages, or an error
	}{
		{"speaks", "application/json; charset=utf-8", `{"text":"a b","voice":"af_one","speed":1}`, 200, "a b"},
		{"fails midway", "application/json", `{"text":"a fail b","voice":"af_one","speed":1}`, 200, "a !Something went wrong"},
		{"nothing to say", "application/json", `{"text":"...","voice":"af_one","speed":1}`, 200, "!There's nothing"},
		{"another site's form", "text/plain", `{"text":"a","voice":"af_one","speed":1}`, 415, "JSON"},
		{"not JSON", "application/json", `text`, 400, "valid"},
		{"no text", "application/json", `{"text":" ","voice":"af_one","speed":1}`, 400, "no text"},
		{"long text", "application/json", `{"text":"` + strings.Repeat("é", maxText+1) + `","voice":"af_one","speed":1}`, 400, "too long"},
		{"other voice", "application/json", `{"text":"a","voice":"../af_one","speed":1}`, 400, "voice"},
		{"no speed", "application/json", `{"text":"a","voice":"af_one"}`, 400, "speed"},
	} {
		t.Run(c.name, func(t *testing.T) {
			r := httptest.NewRequest("POST", "/api/speak", strings.NewReader(c.body))
			r.Header.Set("Content-Type", c.contentType)
			w := httptest.NewRecorder()
			h.ServeHTTP(w, r)
			got := w.Body.String()
			if w.Code != c.status {
				t.Fatalf("got status %d, want %d: %s", w.Code, c.status, got)
			}
			if c.status != http.StatusOK {
				if !strings.Contains(got, c.want) {
					t.Errorf("got %q, want something with %q", got, c.want)
				}
				return
			}
			var parts []string
			for line := range strings.Lines(got) {
				var p passage
				if err := json.Unmarshal([]byte(line), &p); err != nil {
					t.Fatal(err)
				}
				if p.Error != "" {
					parts = append(parts, "!"+p.Error)
					continue
				}
				parts = append(parts, p.Text)
				if want := []byte{0, 0, 0xff, 0x7f, 0x01, 0x80}; !bytes.Equal(p.Audio, want) {
					t.Errorf("got audio %x, want %x", p.Audio, want)
				}
			}
			if joined := strings.Join(parts, " "); !strings.HasPrefix(joined, c.want) {
				t.Errorf("got %q, want %q", joined, c.want)
			}
			if strings.Contains(got, "secret") {
				t.Error("the response has the details of an error")
			}
		})
	}
}

// TestStopped checks that a response that's cut short doesn't look complete.
func TestStopped(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	r := httptest.NewRequest("POST", "/api/speak", strings.NewReader(`{"text":"a","voice":"af_one","speed":1}`))
	r.Header.Set("Content-Type", "application/json")
	cancel()
	defer func() {
		if e := recover(); e != http.ErrAbortHandler {
			t.Errorf("got panic %v, want http.ErrAbortHandler", e)
		}
	}()
	newHandler(static(), fake{}).ServeHTTP(httptest.NewRecorder(), r.WithContext(ctx))
}

func TestStatic(t *testing.T) {
	h := newHandler(static(), fake{})
	for path, want := range map[string]string{
		"/": "text/html", "/app.js": "javascript", "/style.css": "text/css",
		"/vendor/react.production.min.js": "javascript", "/api/config": "application/json",
	} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("GET", path, nil))
		if got := w.Header().Get("Content-Type"); w.Code != 200 || !strings.Contains(got, want) {
			t.Errorf("%s: got %d, %q, want %q", path, w.Code, got, want)
		}
	}
}
