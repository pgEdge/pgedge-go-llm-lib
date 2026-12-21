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

func TestHasOpenAIExtension(t *testing.T) {
	if hasOpenAIExtension([]llm.ProviderExtension{Extension{}}) {
		t.Error("reported an openai extension that is absent")
	}
	if !hasOpenAIExtension([]llm.ProviderExtension{Extension{}, openai.Extension{}}) {
		t.Error("missed the openai extension")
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
