//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package httpclient

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestRetryDoesNotRetryCredentialError(t *testing.T) {
	var calls, retries int
	cfg := testRetryConfig()
	cfg.OnRetry = func(RetryEvent) { retries++ }
	cause := errors.New("boom")
	rt := &RetryTransport{
		Inner: roundTripFunc(func(*http.Request) (*http.Response, error) {
			calls++
			return nil, &CredentialError{Err: cause}
		}),
		Config: cfg,
	}
	req, _ := http.NewRequest(http.MethodGet, "https://example.invalid/", nil)
	_, err := rt.RoundTrip(req)

	var ce *CredentialError
	if !errors.As(err, &ce) {
		t.Fatalf("want CredentialError, got %v", err)
	}
	if calls != 1 || retries != 0 {
		t.Errorf("calls=%d retries=%d, want 1 and 0", calls, retries)
	}
	if ce.Error() != "credentials: boom" || !errors.Is(err, cause) {
		t.Errorf("unexpected error text or unwrap: %v", err)
	}
}

func TestWithInnerTransportRunsPerAttempt(t *testing.T) {
	var served atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if served.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	var wrapped atomic.Int32
	client := New(nil, nil, testRetryConfig(), 0, 0,
		WithInnerTransport(func(next http.RoundTripper) http.RoundTripper {
			return roundTripFunc(func(r *http.Request) (*http.Response, error) {
				wrapped.Add(1)
				return next.RoundTrip(r)
			})
		}))
	resp, err := client.Get(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || wrapped.Load() != 2 {
		t.Errorf("status=%d wrapper calls=%d, want 200 and 2", resp.StatusCode, wrapped.Load())
	}
}
