//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

// Package google provides llm.TokenSource implementations backed by
// Google Application Default Credentials, for use with Vertex AI.
package google

import (
	"context"
	"fmt"
	"sync"

	"golang.org/x/oauth2"
	googleoauth "golang.org/x/oauth2/google"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

// Scope is the OAuth 2.0 scope for Google Cloud APIs.
const Scope = "https://www.googleapis.com/auth/cloud-platform"

// findCredentials locates Application Default Credentials; tests
// replace it.
var findCredentials = googleoauth.FindDefaultCredentials

// NewTokenSource finds Application Default Credentials with Scope and
// returns a token source for them. Errors are prefixed "google cloud
// credentials: ".
//
// ctx is kept and used again whenever the credentials are looked up,
// and the oauth2 package takes the HTTP client for its token requests
// from it (see oauth2.HTTPClient), so it should not be one that ends.
//
// The returned source has an Invalidate(stale string) method. When
// stale is the last token the source returned, the next fetch looks
// the credentials up again, so that a new access token is requested
// rather than the one the oauth2 package has cached until it expires.
func NewTokenSource(ctx context.Context) (llm.TokenSource, error) {
	ts, err := find(ctx)
	if err != nil {
		return nil, err
	}
	return &adcSource{ctx: ctx, ts: ts}, nil
}

// find looks up Application Default Credentials and returns their
// token source.
func find(ctx context.Context) (oauth2.TokenSource, error) {
	creds, err := findCredentials(ctx, Scope)
	if err != nil {
		return nil, fmt.Errorf("google cloud credentials: %w", err)
	}
	return creds.TokenSource, nil
}

// adcSource serves tokens from Application Default Credentials, and
// looks them up again after the token it last returned is invalidated.
type adcSource struct {
	ctx context.Context

	// fetchMu serialises fetches and guards ts.
	fetchMu sync.Mutex
	ts      oauth2.TokenSource

	// mu guards last and stale. It is never held across a fetch, so
	// Invalidate does not wait for one.
	mu    sync.Mutex
	last  string
	stale bool
}

// Token implements llm.TokenSource. The oauth2 token source does not
// take a context, so ctx is not used.
func (s *adcSource) Token(context.Context) (llm.Token, error) {
	s.fetchMu.Lock()
	defer s.fetchMu.Unlock()
	if err := s.rebuildIfStale(); err != nil {
		return llm.Token{}, err
	}
	t, err := s.ts.Token()
	if err != nil {
		return llm.Token{}, fmt.Errorf("google cloud credentials: %w", err)
	}
	s.mu.Lock()
	s.last = t.AccessToken
	s.mu.Unlock()
	return llm.Token{Value: t.AccessToken, Expiry: t.Expiry}, nil
}

// rebuildIfStale looks the credentials up again if the last token was
// invalidated. On failure the source stays stale, so the next fetch
// tries again. The caller holds fetchMu.
func (s *adcSource) rebuildIfStale() error {
	s.mu.Lock()
	stale := s.stale
	s.mu.Unlock()
	if !stale {
		return nil
	}
	ts, err := find(s.ctx)
	if err != nil {
		return err
	}
	s.ts = ts
	s.mu.Lock()
	s.stale = false
	s.mu.Unlock()
	return nil
}

// Invalidate marks the source stale if stale is the token it last
// returned, so that the next fetch requests a new token.
func (s *adcSource) Invalidate(stale string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if stale != "" && stale == s.last {
		s.stale = true
	}
}

// FromOAuth2 adapts an oauth2.TokenSource. Errors are prefixed "google
// cloud credentials: ".
//
// The adapted source has no Invalidate method, so it cannot be forced
// to refresh: if ts caches its token, as the oauth2 package's sources
// do, a token the server has rejected is returned again until it
// expires.
func FromOAuth2(ts oauth2.TokenSource) llm.TokenSource {
	return llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		t, err := ts.Token()
		if err != nil {
			return llm.Token{}, fmt.Errorf("google cloud credentials: %w", err)
		}
		return llm.Token{Value: t.AccessToken, Expiry: t.Expiry}, nil
	})
}
