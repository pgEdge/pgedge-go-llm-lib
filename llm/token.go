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

	// sem is a one-slot semaphore held for the whole of a fetch, so
	// callers queued behind one reuse its token rather than fetching
	// again. It is a channel rather than a mutex so that a queued
	// caller can give up when its context ends, even if the fetch in
	// progress never returns.
	sem chan struct{}

	// mu guards cached and valid. It is only ever held briefly, never
	// across a fetch, so Invalidate cannot block behind one.
	mu     sync.Mutex
	cached Token
	valid  bool
}

// CachingTokenSource wraps src so that its token is reused until five
// minutes before it expires. A token with a zero Expiry is reused until
// Invalidate clears it. Concurrent callers share one fetch; a caller
// queued behind it returns ctx.Err() if its context ends first, and a
// failed fetch is returned to its caller and not cached, so the next
// caller in the queue tries the source again. A nil src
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
	return &cachingTokenSource{src: src, sem: make(chan struct{}, 1)}
}

// Token returns the cached token, fetching a new one when there is none
// or it is within the refresh margin of its expiry. A caller waiting
// for another caller's fetch to finish returns ctx.Err() if ctx ends
// first.
func (c *cachingTokenSource) Token(ctx context.Context) (Token, error) {
	if tok, ok := c.fresh(); ok {
		return tok, nil
	}

	select {
	case c.sem <- struct{}{}:
	case <-ctx.Done():
		return Token{}, ctx.Err()
	}
	defer func() { <-c.sem }()

	// The fetch this caller queued behind may have filled the cache. If
	// it failed instead, this caller tries the source itself.
	if tok, ok := c.fresh(); ok {
		return tok, nil
	}

	tok, err := c.src.Token(ctx)

	c.mu.Lock()
	defer c.mu.Unlock()
	if err != nil {
		c.cached, c.valid = Token{}, false
		return Token{}, err
	}
	c.cached, c.valid = tok, true
	return tok, nil
}

// fresh returns the cached token if there is one outside the refresh
// margin of its expiry.
func (c *cachingTokenSource) fresh() (Token, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.valid && (c.cached.Expiry.IsZero() ||
		now().Before(c.cached.Expiry.Add(-tokenRefreshMargin))) {
		return c.cached, true
	}
	return Token{}, false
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
