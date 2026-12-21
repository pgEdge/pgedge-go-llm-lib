//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package llm

import (
	"context"
	"sync"
	"time"
)

// tokenRefreshMargin is how long before its expiry a cached token is
// refetched. A token already inside the margin is still returned for
// the request that fetched it, but is not reused.
const tokenRefreshMargin = 5 * time.Minute

// now is the clock used by the token cache; tests replace it.
var now = time.Now

// Token is a bearer credential and the time it stops being valid.
type Token struct {
	Value  string
	Expiry time.Time // zero: no known expiry
}

// TokenSource supplies bearer tokens for providers whose credentials
// expire.
type TokenSource interface {
	Token(ctx context.Context) (Token, error)
}

// TokenSourceFunc adapts a function to TokenSource.
type TokenSourceFunc func(ctx context.Context) (Token, error)

// Token calls f.
func (f TokenSourceFunc) Token(ctx context.Context) (Token, error) {
	return f(ctx)
}

// cachingTokenSource caches the token from an underlying source until
// shortly before it expires.
type cachingTokenSource struct {
	src TokenSource

	// mu is held for the whole of a fetch, so callers queued behind
	// one reuse its token rather than fetching again.
	mu     sync.Mutex
	cached Token
	valid  bool
}

// CachingTokenSource wraps src so that its token is reused until five
// minutes before it expires. A token with a zero Expiry is reused until
// Invalidate clears it. Concurrent callers share one fetch, and a
// failed fetch is returned to the caller and not cached. A nil src
// returns nil, and a source that is already caching is returned
// unchanged.
//
// The returned value also has an Invalidate(stale string) method, which
// discards the cached token if its Value equals stale; callers use it
// after a request made with that token is rejected with HTTP 401.
func CachingTokenSource(src TokenSource) TokenSource {
	if src == nil {
		return nil
	}
	if c, ok := src.(*cachingTokenSource); ok {
		return c
	}
	return &cachingTokenSource{src: src}
}

// Token returns the cached token, fetching a new one when there is none
// or it is within the refresh margin of its expiry.
func (c *cachingTokenSource) Token(ctx context.Context) (Token, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.valid && (c.cached.Expiry.IsZero() ||
		now().Before(c.cached.Expiry.Add(-tokenRefreshMargin))) {
		return c.cached, nil
	}

	tok, err := c.src.Token(ctx)
	if err != nil {
		c.cached, c.valid = Token{}, false
		return Token{}, err
	}
	c.cached, c.valid = tok, true
	return tok, nil
}

// Invalidate discards the cached token if its Value equals stale, so a
// token that has been replaced in the meantime is left alone.
func (c *cachingTokenSource) Invalidate(stale string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.valid && c.cached.Value == stale {
		c.cached, c.valid = Token{}, false
	}
}
