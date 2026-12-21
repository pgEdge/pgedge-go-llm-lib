//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package tokenauth

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
)

func retryCfg() httpclient.RetryConfig {
	return httpclient.RetryConfig{MaxRetries: 3, InitialBackoff: time.Millisecond, MaxBackoff: 2 * time.Millisecond}
}

func TestBearerTransportFetchesPerAttempt(t *testing.T) {
	var n atomic.Int32
	src := llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		return llm.Token{Value: "t" + strconv.Itoa(int(n.Add(1)))}, nil
	})
	var mu sync.Mutex
	var auths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		auths = append(auths, r.Header.Get("Authorization"))
		first := len(auths) == 1
		mu.Unlock()
		if first {
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	}))
	defer srv.Close()

	client := httpclient.New(nil, nil, retryCfg(), 0, 0, httpclient.WithInnerTransport(Transport(src)))
	resp, err := client.Get(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if got := strings.Join(auths, ","); got != "Bearer t1,Bearer t2" {
		t.Errorf("Authorization headers = %q", got)
	}
}

func TestBearerTransportDoesNotMutateCallerRequest(t *testing.T) {
	src := llm.TokenSourceFunc(func(context.Context) (llm.Token, error) { return llm.Token{Value: "x"}, nil })
	rt := Transport(src)(roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: http.NoBody}, nil
	}))
	req, _ := http.NewRequest(http.MethodGet, "https://example.invalid/", nil)
	if _, err := rt.RoundTrip(req); err != nil {
		t.Fatal(err)
	}
	if req.Header.Get("Authorization") != "" {
		t.Error("caller's request was mutated")
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestBearerTransport401Invalidates(t *testing.T) {
	var fetches atomic.Int32
	src := llm.CachingTokenSource(llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		return llm.Token{Value: "t" + strconv.Itoa(int(fetches.Add(1)))}, nil
	}))
	if _, ok := src.(interface{ Invalidate(string) }); !ok {
		t.Fatal("caching source lacks Invalidate")
	}
	var status atomic.Int32
	status.Store(http.StatusUnauthorized)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(int(status.Load()))
	}))
	defer srv.Close()

	client := httpclient.New(nil, nil, retryCfg(), 0, 0, httpclient.WithInnerTransport(Transport(src)))
	get := func() {
		resp, err := client.Get(srv.URL)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
	}
	get()
	status.Store(http.StatusOK)
	get() // refetches because the 401 invalidated the cache
	get() // cached now
	if fetches.Load() != 2 {
		t.Errorf("fetches = %d, want 2", fetches.Load())
	}
}

func TestProviderErrorFromCredentialFailure(t *testing.T) {
	src := llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		return llm.Token{}, errors.New("boom")
	})
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { hits.Add(1) }))
	defer srv.Close()

	client := httpclient.New(nil, nil, retryCfg(), 0, 0, httpclient.WithInnerTransport(Transport(src)))
	_, _, err := httpclient.DoJSON(context.Background(), client, http.MethodPost, srv.URL, nil, map[string]string{"a": "b"}, nil)
	if err == nil {
		t.Fatal("expected error")
	}
	pe, ok := ProviderError(err, "openai")
	if !ok {
		t.Fatalf("not a credential error: %v", err)
	}
	if !errors.Is(pe, llm.ErrAuthentication) || pe.Provider != "openai" || !strings.Contains(pe.Message, "credentials: boom") {
		t.Errorf("unexpected provider error: %+v", pe)
	}
	if hits.Load() != 0 {
		t.Error("request reached the server")
	}
	if _, ok := ProviderError(errors.New("other"), "openai"); ok {
		t.Error("non-credential error matched")
	}
}

// TestBearerTransportCancelledFetchIsContextError checks that a fetch
// cut short by the request's context returns the context's error, not
// a CredentialError, through the full retrying client.
func TestBearerTransportCancelledFetchIsContextError(t *testing.T) {
	started := make(chan struct{})
	src := llm.TokenSourceFunc(func(ctx context.Context) (llm.Token, error) {
		close(started)
		<-ctx.Done()
		return llm.Token{}, errors.New("fetch abandoned")
	})
	client := httpclient.New(nil, nil, retryCfg(), 0, 0, httpclient.WithInnerTransport(Transport(src)))
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-started
		cancel()
	}()
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, "https://example.invalid/", nil)
	_, err := client.Do(req)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	var ce *httpclient.CredentialError
	if errors.As(err, &ce) {
		t.Errorf("err = %v, reported as a credential failure", err)
	}
}

// TestRecordCollectsTokensSent checks that every token sent under a
// recording context is reported once, and that a context without a
// record reports none.
func TestRecordCollectsTokensSent(t *testing.T) {
	var n atomic.Int32
	src := llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		return llm.Token{Value: "t" + strconv.Itoa(int(n.Add(1)%2))}, nil
	})
	rt := Transport(src)(roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: http.NoBody}, nil
	}))

	ctx := WithRecord(context.Background())
	if WithRecord(ctx) != ctx {
		t.Error("WithRecord did not reuse the existing record")
	}
	for range 3 {
		req, _ := http.NewRequestWithContext(ctx, http.MethodGet, "https://example.invalid/", nil)
		if _, err := rt.RoundTrip(req); err != nil {
			t.Fatal(err)
		}
	}
	if got := strings.Join(Sent(ctx), ","); got != "t1,t0" {
		t.Errorf("Sent = %q, want \"t1,t0\"", got)
	}
	if got := Sent(context.Background()); got != nil {
		t.Errorf("Sent without a record = %q, want nil", got)
	}
}
