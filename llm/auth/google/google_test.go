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
	"strings"
	"testing"
	"time"

	"golang.org/x/oauth2"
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
