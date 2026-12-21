//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package vertex

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/provider/openai"
)

type staticSource struct{}

func (staticSource) Token(context.Context) (llm.Token, error) {
	return llm.Token{Value: "test-vertex-token-not-real"}, nil
}

func baseOptions(exts ...llm.ProviderExtension) llm.Options {
	if exts == nil {
		exts = []llm.ProviderExtension{Extension{Project: "p", Location: "l"}}
	}
	return llm.Options{TokenSource: staticSource{}, Extensions: exts}
}

func TestFindExtension(t *testing.T) {
	var nilPtr *Extension
	if findExtension(nil) != nil {
		t.Error("found an extension in nothing")
	}
	if findExtension([]llm.ProviderExtension{openai.Extension{}, nilPtr}) != nil {
		t.Error("found an extension among a foreign one and a nil pointer")
	}
	if e := findExtension([]llm.ProviderExtension{&Extension{Project: "ptr"}}); e == nil || e.Project != "ptr" {
		t.Errorf("pointer extension: %+v", e)
	}
	if e := findExtension([]llm.ProviderExtension{Extension{Project: "val"}}); e == nil || e.Project != "val" {
		t.Errorf("value extension: %+v", e)
	}
}

func TestChatExtensions(t *testing.T) {
	var nilOpenAI *openai.Extension
	exts := []llm.ProviderExtension{nil, nilOpenAI, (*Extension)(nil), Extension{}}
	got := chatExtensions(exts)
	if len(got) != len(exts)+1 {
		t.Fatalf("got %d extensions, want %d", len(got), len(exts)+1)
	}
	if first, ok := got[0].(openai.Extension); !ok || first.ResponsesAPI == nil || *first.ResponsesAPI {
		t.Errorf("first extension = %#v, want openai.Extension with ResponsesAPI false", got[0])
	}

	// A caller's extension without ResponsesAPI is copied, with the
	// copy defaulted to false and the original left alone.
	caller := &openai.Extension{ExtraBody: map[string]any{"k": "v"}}
	got = chatExtensions([]llm.ProviderExtension{caller})
	first, ok := got[0].(openai.Extension)
	if !ok || first.ResponsesAPI == nil || *first.ResponsesAPI || first.ExtraBody["k"] != "v" {
		t.Errorf("first extension = %#v, want a copy of the caller's with ResponsesAPI false", got[0])
	}
	if caller.ResponsesAPI != nil {
		t.Error("caller's extension was modified")
	}

	// An explicit setting, true or false, is kept as the caller gave it.
	for _, want := range []bool{true, false} {
		in := []llm.ProviderExtension{openai.Extension{ResponsesAPI: llm.Bool(want)}}
		got = chatExtensions(in)
		if len(got) != 1 || *got[0].(openai.Extension).ResponsesAPI != want {
			t.Errorf("ResponsesAPI %v: got %#v", want, got)
		}
	}
}

// TestNewSkipsNilExtensions checks that nil entries and typed-nil
// pointers among the extensions do not panic.
func TestNewSkipsNilExtensions(t *testing.T) {
	c, err := New(baseOptions(nil, (*openai.Extension)(nil), (*Extension)(nil), Extension{Project: "p", Location: "l"}))
	if err != nil {
		t.Fatal(err)
	}
	if c.Provider() != "vertex" {
		t.Errorf("Provider = %q", c.Provider())
	}
}

// TestNewExtraBodyOnlyExtensionStaysOnChatCompletions checks that a
// caller's openai.Extension that leaves ResponsesAPI unset does not let
// a rejection reroute chat to /responses.
func TestNewExtraBodyOnlyExtensionStaysOnChatCompletions(t *testing.T) {
	var mu sync.Mutex
	var paths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		paths = append(paths, r.URL.Path)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"This model is only supported in v1/responses and not in v1/chat/completions.","type":"invalid_request_error"}}`))
	}))
	t.Cleanup(srv.Close)
	opts := baseOptions(Extension{Project: "p", Location: "l"}, openai.Extension{ExtraBody: map[string]any{"k": "v"}})
	opts.BaseURL = srv.URL
	opts.Model = "google/gemini-2.5-flash"
	opts.Retry = llm.RetryConfig{Disabled: true}
	c, err := New(opts)
	if err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if _, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}}); err == nil {
			t.Fatal("want error")
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if len(paths) != 2 {
		t.Fatalf("requests = %q, want two", paths)
	}
	for _, p := range paths {
		if strings.HasSuffix(p, "/responses") {
			t.Errorf("unexpected request to %s", p)
		}
	}
}

// TestPingReturnsContextError checks that Ping reports an ended
// context as itself, not as an authentication failure.
func TestPingReturnsContextError(t *testing.T) {
	opts := baseOptions()
	opts.TokenSource = llm.TokenSourceFunc(func(ctx context.Context) (llm.Token, error) {
		<-ctx.Done()
		return llm.Token{}, ctx.Err()
	})
	c, err := New(opts)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err = c.Ping(ctx)
	if !errors.Is(err, context.Canceled) || errors.Is(err, llm.ErrAuthentication) {
		t.Errorf("err = %v, want context.Canceled", err)
	}
}

// TestEmbedEarlierTokenRedactedInError checks that an embedding error
// is scrubbed of the token its own request carried, even after another
// request has moved the client on to a newer token.
func TestEmbedEarlierTokenRedactedInError(t *testing.T) {
	const (
		tok1 = "test-vertex-token-not-real-1111111111111111AbCd"
		tok2 = "test-vertex-token-not-real-2222222222222222AbCd"
	)
	arrived, unblock := make(chan struct{}), make(chan struct{})
	release := sync.OnceFunc(func() { close(unblock) })
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		tok := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		if tok == tok1 {
			close(arrived)
			<-unblock
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"Invalid token ` + tok + ` supplied"}}`))
	}))
	t.Cleanup(srv.Close)
	t.Cleanup(release) // runs before srv.Close, which waits for the handler

	// The first token expires inside the refresh margin, so the second
	// request fetches tok2 whilst the first is still in flight.
	var calls atomic.Int32
	opts := baseOptions()
	opts.TokenSource = llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		if calls.Add(1) == 1 {
			return llm.Token{Value: tok1, Expiry: time.Now().Add(time.Minute)}, nil
		}
		return llm.Token{Value: tok2, Expiry: time.Now().Add(time.Hour)}, nil
	})
	opts.BaseURL = srv.URL
	opts.Model = "text-embedding-005"
	opts.Retry = llm.RetryConfig{Disabled: true}
	c, err := New(opts)
	if err != nil {
		t.Fatal(err)
	}

	errc := make(chan error, 1)
	go func() {
		_, embedErr := c.Embed(context.Background(), "x")
		errc <- embedErr
	}()
	// The first request either reaches the handler or fails before it.
	select {
	case <-arrived:
	case early := <-errc:
		t.Fatalf("first request ended before reaching the server: %v", early)
	}
	if _, err = c.Embed(context.Background(), "y"); err == nil || strings.Contains(err.Error(), tok2) {
		t.Fatalf("second request error = %v", err)
	}
	release()
	err = <-errc
	if err == nil {
		t.Fatal("first request succeeded, want an error")
	}
	if strings.Contains(err.Error(), tok1) {
		t.Errorf("error leaks the token its request carried: %q", err)
	}
}

func TestNewAcceptsPointerExtension(t *testing.T) {
	c, err := New(baseOptions(&Extension{Project: "p", Location: "l"}))
	if err != nil {
		t.Fatal(err)
	}
	if c.Provider() != "vertex" {
		t.Errorf("Provider = %q", c.Provider())
	}
}

func TestNewRejectsBadBaseURL(t *testing.T) {
	opts := baseOptions()
	opts.BaseURL = "ftp://example.invalid"
	if _, err := New(opts); err == nil || !strings.Contains(err.Error(), "base URL") {
		t.Errorf("err = %v", err)
	}
}

func TestNewCallerOpenAIExtensionWins(t *testing.T) {
	var path atomic.Value
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path.Store(r.URL.Path)
		w.WriteHeader(http.StatusBadRequest)
	}))
	t.Cleanup(srv.Close)
	opts := baseOptions(Extension{Project: "p", Location: "l"}, openai.Extension{ResponsesAPI: llm.Bool(true)})
	opts.BaseURL = srv.URL
	opts.Model = "gpt-5"
	opts.Retry = llm.RetryConfig{Disabled: true}
	c, err := New(opts)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	if p, _ := path.Load().(string); !strings.HasSuffix(p, "/responses") {
		t.Errorf("path = %q, want the caller's ResponsesAPI setting to reach /responses", p)
	}
}

func TestNewFindsApplicationDefaultCredentials(t *testing.T) {
	// An authorized-user file is parsed without any network access; the
	// token is never requested.
	dir := t.TempDir()
	file := filepath.Join(dir, "adc.json")
	const creds = `{"type":"authorized_user","client_id":"test-client-id.example.invalid","client_secret":"test-secret-not-real","refresh_token":"test-refresh-token-not-real"}`
	if err := os.WriteFile(file, []byte(creds), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", file)
	opts := baseOptions()
	opts.TokenSource = nil
	if _, err := New(opts); err != nil {
		t.Fatal(err)
	}
}

func TestNewMissingApplicationDefaultCredentials(t *testing.T) {
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", filepath.Join(t.TempDir(), "missing.json"))
	opts := baseOptions()
	opts.TokenSource = nil
	_, err := New(opts)
	if !errors.Is(err, llm.ErrAuthentication) || !strings.Contains(err.Error(), "credentials: ") {
		t.Fatalf("err = %v, want ErrAuthentication", err)
	}
}

func TestNewOnRetryHookIsCalled(t *testing.T) {
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if attempts.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"predictions":[{"embeddings":{"values":[1],"statistics":{"token_count":1}}}]}`))
	}))
	t.Cleanup(srv.Close)
	var retries atomic.Int32
	opts := baseOptions()
	opts.BaseURL = srv.URL
	opts.Model = "text-embedding-005"
	opts.Retry = llm.RetryConfig{MaxRetries: 2, InitialBackoff: time.Millisecond, MaxBackoff: time.Millisecond}
	opts.OnRetry = func(llm.RetryEvent) { retries.Add(1) }
	c, err := New(opts)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Embed(context.Background(), "a"); err != nil {
		t.Fatal(err)
	}
	if retries.Load() != 1 {
		t.Errorf("OnRetry called %d times, want 1", retries.Load())
	}
}
