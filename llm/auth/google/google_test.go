//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package google

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"golang.org/x/oauth2"
	googleoauth "golang.org/x/oauth2/google"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

type errSource struct{ err error }

func (e errSource) Token() (*oauth2.Token, error) { return nil, e.err }

func TestGoogleFromOAuth2MapsToken(t *testing.T) {
	exp := time.Date(2030, 1, 2, 3, 4, 5, 0, time.UTC)
	ts := FromOAuth2(oauth2.StaticTokenSource(&oauth2.Token{AccessToken: "test-token", Expiry: exp}))
	tok, err := ts.Token(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if tok.Value != "test-token" || !tok.Expiry.Equal(exp) {
		t.Errorf("got %+v", tok)
	}
}

func TestGoogleFromOAuth2ErrorPrefixed(t *testing.T) {
	cause := errors.New("boom")
	_, err := FromOAuth2(errSource{cause}).Token(context.Background())
	if err == nil || !strings.HasPrefix(err.Error(), "google cloud credentials: ") {
		t.Fatalf("err = %v", err)
	}
	if !errors.Is(err, cause) {
		t.Error("cause not wrapped")
	}
}

func TestGoogleNewTokenSourceNoCredentials(t *testing.T) {
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", filepath.Join(t.TempDir(), "missing.json"))
	_, err := NewTokenSource(context.Background())
	if err == nil || !strings.HasPrefix(err.Error(), "google cloud credentials: ") {
		t.Fatalf("err = %v", err)
	}
}

func TestGoogleNewTokenSourceFindsCredentials(t *testing.T) {
	// An authorized-user file is parsed without any network access, and
	// no token is requested.
	file := filepath.Join(t.TempDir(), "adc.json")
	const creds = `{"type":"authorized_user","client_id":"test-client-id.example.invalid","client_secret":"test-secret-not-real","refresh_token":"test-refresh-token-not-real"}`
	if err := os.WriteFile(file, []byte(creds), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", file)
	ts, err := NewTokenSource(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ts == nil {
		t.Fatal("nil token source")
	}
}

// countingSource mints a new access token, valid for an hour, on each
// call.
type countingSource struct{ n *atomic.Int32 }

func (c countingSource) Token() (*oauth2.Token, error) {
	return &oauth2.Token{
		AccessToken: "test-access-" + strconv.Itoa(int(c.n.Add(1))),
		Expiry:      time.Now().Add(time.Hour),
	}, nil
}

// fakeFinder replaces findCredentials with one that returns, on each
// call, a caching oauth2 source over a shared countingSource, as ADC
// does for an authorized_user or service-account credential. It
// returns the number of lookups made.
func fakeFinder(t *testing.T, fail *atomic.Bool) *atomic.Int32 {
	t.Helper()
	var lookups, minted atomic.Int32
	orig := findCredentials
	findCredentials = func(context.Context, ...string) (*googleoauth.Credentials, error) {
		lookups.Add(1)
		if fail != nil && fail.Load() {
			return nil, errors.New("lookup failed")
		}
		return &googleoauth.Credentials{TokenSource: oauth2.ReuseTokenSource(nil, countingSource{&minted})}, nil
	}
	t.Cleanup(func() { findCredentials = orig })
	return &lookups
}

func mustToken(t *testing.T, ts llm.TokenSource) string {
	t.Helper()
	tok, err := ts.Token(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return tok.Value
}

// TestGoogleInvalidateRefreshesCachingSource checks that invalidating
// the token ADC handed out makes the next fetch mint a new one, even
// though the oauth2 source would otherwise return the cached token
// until it expires.
func TestGoogleInvalidateRefreshesCachingSource(t *testing.T) {
	lookups := fakeFinder(t, nil)
	adc, err := NewTokenSource(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	src := llm.CachingTokenSource(adc)
	inv := src.(interface{ Invalidate(string) })

	first := mustToken(t, src)
	inv.Invalidate("not-the-last-token")
	if got := mustToken(t, src); got != first {
		t.Fatalf("token after unrelated Invalidate = %q, want %q", got, first)
	}

	inv.Invalidate(first)
	second := mustToken(t, src)
	if second == first {
		t.Fatalf("token after Invalidate = %q, want a new one", second)
	}
	if n := lookups.Load(); n != 2 {
		t.Errorf("credential lookups = %d, want 2", n)
	}
	if got := mustToken(t, src); got != second {
		t.Errorf("token reused = %q, want %q", got, second)
	}
}

// TestGoogleInvalidateLookupFailureRetried checks that a failed lookup
// after Invalidate is reported, and tried again on the next fetch.
func TestGoogleInvalidateLookupFailureRetried(t *testing.T) {
	var fail atomic.Bool
	lookups := fakeFinder(t, &fail)
	adc, err := NewTokenSource(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	first := mustToken(t, adc)
	adc.(interface{ Invalidate(string) }).Invalidate(first)

	fail.Store(true)
	if _, err := adc.Token(context.Background()); err == nil || !strings.HasPrefix(err.Error(), "google cloud credentials: ") {
		t.Fatalf("err = %v", err)
	}
	fail.Store(false)
	if got := mustToken(t, adc); got == first {
		t.Errorf("token = %q, want a new one", got)
	}
	if n := lookups.Load(); n != 3 {
		t.Errorf("credential lookups = %d, want 3", n)
	}
}

func TestGoogleTokenErrorPrefixed(t *testing.T) {
	cause := errors.New("boom")
	orig := findCredentials
	findCredentials = func(context.Context, ...string) (*googleoauth.Credentials, error) {
		return &googleoauth.Credentials{TokenSource: errSource{cause}}, nil
	}
	t.Cleanup(func() { findCredentials = orig })
	adc, err := NewTokenSource(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	_, err = adc.Token(context.Background())
	if err == nil || !strings.HasPrefix(err.Error(), "google cloud credentials: ") || !errors.Is(err, cause) {
		t.Fatalf("err = %v", err)
	}
}
