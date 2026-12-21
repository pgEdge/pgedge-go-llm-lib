//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package openai

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

// tokenServer records the Authorization header of every request and
// answers each path with a minimal valid body.
type tokenServer struct {
	*httptest.Server
	mu      sync.Mutex
	auths   []string
	hits    atomic.Int32
	status  int
	errBody string
}

func newTokenServer(t *testing.T) *tokenServer {
	t.Helper()
	ts := &tokenServer{}
	ts.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ts.hits.Add(1)
		ts.mu.Lock()
		ts.auths = append(ts.auths, r.Header.Get("Authorization"))
		ts.mu.Unlock()
		if ts.status != 0 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(ts.status)
			_, _ = w.Write([]byte(ts.errBody))
			return
		}
		switch {
		case strings.HasSuffix(r.URL.Path, "/chat/completions"):
			reqBody, _ := io.ReadAll(r.Body)
			if strings.Contains(string(reqBody), `"stream":true`) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
					"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`))
		case strings.HasSuffix(r.URL.Path, "/embeddings"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"embedding":[0.1,0.2],"index":0}]}`))
		case strings.HasSuffix(r.URL.Path, "/models"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"m1"}]}`))
		}
	}))
	t.Cleanup(ts.Close)
	return ts
}

func (ts *tokenServer) authHeaders() []string {
	ts.mu.Lock()
	defer ts.mu.Unlock()
	return append([]string(nil), ts.auths...)
}

func staticSource(v string) llm.TokenSource {
	return llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		return llm.Token{Value: v, Expiry: time.Now().Add(time.Hour)}, nil
	})
}

func newTokenClient(t *testing.T, ts *tokenServer, src llm.TokenSource) llm.Client {
	t.Helper()
	c, err := New(llm.Options{
		TokenSource: src,
		Model:       "gpt-4o",
		BaseURL:     ts.URL,
		Retry:       llm.RetryConfig{Disabled: true},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return c
}

func TestTokenSourceSentAsBearer(t *testing.T) {
	ts := newTokenServer(t)
	c := newTokenClient(t, ts, staticSource("tok"))
	ctx := context.Background()

	if _, err := c.Chat(ctx, llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}}); err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if _, err := c.Embed(ctx, "hello"); err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if _, err := c.ListModels(ctx); err != nil {
		t.Fatalf("ListModels: %v", err)
	}

	got := ts.authHeaders()
	if len(got) != 3 {
		t.Fatalf("got %d requests, want 3", len(got))
	}
	for i, a := range got {
		if a != "Bearer tok" {
			t.Errorf("request %d Authorization = %q, want %q", i, a, "Bearer tok")
		}
	}
}

func TestChatStreamWithTokenSource(t *testing.T) {
	ts := newTokenServer(t)
	c := newTokenClient(t, ts, staticSource("tok"))

	stream, err := c.ChatStream(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	if err != nil {
		t.Fatalf("ChatStream: %v", err)
	}
	var text string
	for ch := range stream.Chunks {
		text += ch.Text
	}
	if text != "hi" {
		t.Errorf("streamed text = %q, want %q", text, "hi")
	}
	got := ts.authHeaders()
	if len(got) != 1 || got[0] != "Bearer tok" {
		t.Errorf("Authorization headers = %v, want [Bearer tok]", got)
	}
}

func TestTokenSourceAndAPIKeyRejected(t *testing.T) {
	_, err := New(llm.Options{APIKey: "k", TokenSource: staticSource("tok"), Model: "gpt-4o"})
	if !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("err = %v, want ErrInvalidRequest", err)
	}
	if !strings.Contains(err.Error(), "set either APIKey or TokenSource, not both") {
		t.Errorf("err = %q", err)
	}
}

func TestTokenSourceErrorIsAuthentication(t *testing.T) {
	ts := newTokenServer(t)
	src := llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		return llm.Token{}, errors.New("metadata service unreachable")
	})
	c := newTokenClient(t, ts, src)

	_, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	if !errors.Is(err, llm.ErrAuthentication) {
		t.Fatalf("err = %v, want ErrAuthentication", err)
	}
	var pe *llm.ProviderError
	if !errors.As(err, &pe) || pe.Provider != "openai" {
		t.Errorf("provider error = %+v, want Provider openai", pe)
	}
	if !strings.Contains(err.Error(), "metadata service unreachable") {
		t.Errorf("err = %q, want it to contain the cause", err)
	}
	if n := ts.hits.Load(); n != 0 {
		t.Errorf("server was hit %d times, want 0", n)
	}
}

func TestTokenSourceRefreshAcrossExpiry(t *testing.T) {
	ts := newTokenServer(t)
	var calls atomic.Int32
	// The first token expires inside the five-minute refresh margin,
	// so the caching wrapper fetches again on the next request.
	src := llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		if calls.Add(1) == 1 {
			return llm.Token{Value: "tok1", Expiry: time.Now().Add(time.Minute)}, nil
		}
		return llm.Token{Value: "tok2", Expiry: time.Now().Add(time.Hour)}, nil
	})
	c := newTokenClient(t, ts, src)

	for i := 0; i < 2; i++ {
		if _, err := c.ListModels(context.Background()); err != nil {
			t.Fatalf("ListModels %d: %v", i, err)
		}
	}
	got := ts.authHeaders()
	if len(got) != 2 || got[0] != "Bearer tok1" || got[1] != "Bearer tok2" {
		t.Errorf("Authorization headers = %v, want [Bearer tok1 Bearer tok2]", got)
	}
}

func TestTokenSourceRedactedInError(t *testing.T) {
	const tok = "test-access-token-not-real-0000000000000000AbCd"
	ts := newTokenServer(t)
	ts.status = http.StatusUnauthorized
	ts.errBody = `{"error":{"message":"Invalid token ` + tok + ` supplied"}}`
	c := newTokenClient(t, ts, staticSource(tok))

	_, err := c.ListModels(context.Background())
	if !errors.Is(err, llm.ErrAuthentication) {
		t.Fatalf("err = %v, want ErrAuthentication", err)
	}
	if strings.Contains(err.Error(), tok) {
		t.Errorf("error leaks the token: %q", err)
	}
}

func TestDecideTokenSourceErrorIsAuthentication(t *testing.T) {
	ts := newTokenServer(t)
	src := llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		return llm.Token{}, errors.New("metadata service unreachable")
	})
	c := newTokenClient(t, ts, src)

	_, err := c.Decide(context.Background(), llm.DecisionRequest{
		Input:     "x",
		Questions: []llm.DecisionQuestion{{Name: "urgent", Kind: llm.DecisionYesNo, Instructions: "Is this urgent?"}},
	})
	if !errors.Is(err, llm.ErrAuthentication) {
		t.Fatalf("err = %v, want ErrAuthentication", err)
	}
	var pe *llm.ProviderError
	if !errors.As(err, &pe) || pe.Provider != "openai" {
		t.Errorf("provider error = %+v, want Provider openai", pe)
	}
	if !strings.Contains(err.Error(), "credentials: metadata service unreachable") {
		t.Errorf("err = %q, want credentials prefix and cause", err)
	}
	if n := ts.hits.Load(); n != 0 {
		t.Errorf("server was hit %d times, want 0", n)
	}
}

// TestTokenSourceCancelledFetchMatchesAPIKeyPath checks that a request
// whose context ends whilst its token is being fetched fails as a
// cancelled request does with an API key, not as bad credentials.
func TestTokenSourceCancelledFetchMatchesAPIKeyPath(t *testing.T) {
	ts := newTokenServer(t)
	req := llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}}

	keyClient, err := New(llm.Options{APIKey: "fake-key", Model: "gpt-4o", BaseURL: ts.URL, Retry: llm.RetryConfig{Disabled: true}})
	if err != nil {
		t.Fatal(err)
	}
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	_, keyErr := keyClient.Chat(cancelled, req)

	started := make(chan struct{})
	src := llm.TokenSourceFunc(func(ctx context.Context) (llm.Token, error) {
		close(started)
		<-ctx.Done()
		return llm.Token{}, errors.New("fetch abandoned")
	})
	tokClient := newTokenClient(t, ts, src)
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-started
		cancel()
	}()
	_, tokErr := tokClient.Chat(ctx, req)

	for name, err := range map[string]error{"api key": keyErr, "token source": tokErr} {
		if !errors.Is(err, context.Canceled) {
			t.Errorf("%s: err = %v, want context.Canceled", name, err)
		}
		if errors.Is(err, llm.ErrAuthentication) {
			t.Errorf("%s: err = %v, reported as an authentication failure", name, err)
		}
	}
	if n := ts.hits.Load(); n != 0 {
		t.Errorf("server was hit %d times, want 0", n)
	}
}

// TestTokenSourceEarlierTokenRedactedInError checks that an error is
// scrubbed of the token its own request carried, even after another
// request has moved the client on to a newer token.
func TestTokenSourceEarlierTokenRedactedInError(t *testing.T) {
	const (
		tok1 = "test-access-token-not-real-1111111111111111AbCd"
		tok2 = "test-access-token-not-real-2222222222222222AbCd"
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
	src := llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		if calls.Add(1) == 1 {
			return llm.Token{Value: tok1, Expiry: time.Now().Add(time.Minute)}, nil
		}
		return llm.Token{Value: tok2, Expiry: time.Now().Add(time.Hour)}, nil
	})
	c := newTokenClient(t, &tokenServer{Server: srv}, src)

	errc := make(chan error, 1)
	go func() {
		_, err := c.ListModels(context.Background())
		errc <- err
	}()
	// The first request either reaches the handler or fails before it.
	select {
	case <-arrived:
	case err := <-errc:
		t.Fatalf("first request ended before reaching the server: %v", err)
	}
	if _, err := c.ListModels(context.Background()); err == nil || strings.Contains(err.Error(), tok2) {
		t.Fatalf("second request error = %v", err)
	}
	release()
	err := <-errc
	if err == nil {
		t.Fatal("first request succeeded, want an error")
	}
	if strings.Contains(err.Error(), tok1) {
		t.Errorf("error leaks the token its request carried: %q", err)
	}
}
