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
	// progress never returns. The goroutine running a fetch releases
	// it, not the caller that started the fetch.
	sem chan struct{}

	// mu guards cached and valid. It is only ever held briefly, never
	// across a fetch, so Invalidate cannot block behind one.
	mu     sync.Mutex
	cached Token
	valid  bool
}

// CachingTokenSource wraps src so that its token is reused until five
// minutes before it expires. A token with a zero Expiry is reused until
// Invalidate clears it. Concurrent callers share one fetch, and any
// caller, including the one that started the fetch, returns ctx.Err()
// if its context ends before a token is available. The fetch itself
// runs on until src returns, even when the caller that started it has
// given up, and no other fetch starts until it does; a token it
// obtains is cached for the next caller. A failed fetch is returned to
// its caller, if that caller is still waiting, and not cached, so the
// next caller tries the source again. A nil src returns nil, and a
// source that is already caching is returned unchanged.
//
// The returned value also has an Invalidate(stale string) method, which
// discards the cached token if its Value equals stale, and passes stale
// on to src's own Invalidate method when src has one, so that a source
// with a cache of its own can drop it too; callers use it after a
// request made with that token is rejected with HTTP 401.
func CachingTokenSource(src TokenSource) TokenSource {
	if src == nil {
		return nil
	}
	if c, ok := src.(*cachingTokenSource); ok {
		return c
	}
	return &cachingTokenSource{src: src, sem: make(chan struct{}, 1)}
}

// fetchResult carries the outcome of one fetch from the source.
type fetchResult struct {
	tok Token
	err error
}

// Token returns the cached token, fetching a new one when there is none
// or it is within the refresh margin of its expiry. A caller returns
// ctx.Err() if ctx ends before a token is available, whether it is
// waiting for its own fetch or for another caller's.
func (c *cachingTokenSource) Token(ctx context.Context) (Token, error) {
	if tok, ok := c.fresh(); ok {
		return tok, nil
	}

	select {
	case c.sem <- struct{}{}:
	case <-ctx.Done():
		return Token{}, ctx.Err()
	}

	// The fetch this caller queued behind may have filled the cache. If
	// it failed instead, this caller tries the source itself.
	if tok, ok := c.fresh(); ok {
		<-c.sem
		return tok, nil
	}

	// The fetch runs in its own goroutine, which keeps the slot until
	// src returns, so that this caller can stop waiting when ctx ends
	// even if src ignores ctx.
	done := make(chan fetchResult, 1)
	go c.fetch(ctx, done)
	select {
	case r := <-done:
		return r.tok, r.err
	case <-ctx.Done():
		return Token{}, ctx.Err()
	}
}

// fetch gets a token from the source, caches it if the fetch
// succeeded, reports the result on done and releases the fetch slot.
// done must have room for the result, as nobody may be left to
// receive it.
func (c *cachingTokenSource) fetch(ctx context.Context, done chan<- fetchResult) {
	defer func() { <-c.sem }()
	tok, err := c.src.Token(ctx)

	c.mu.Lock()
	if err != nil {
		c.cached, c.valid = Token{}, false
		tok = Token{}
	} else {
		c.cached, c.valid = tok, true
	}
	c.mu.Unlock()
	done <- fetchResult{tok: tok, err: err}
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
// token that has been replaced in the meantime is left alone. It then
// passes stale to the source's own Invalidate method, if it has one.
func (c *cachingTokenSource) Invalidate(stale string) {
	c.mu.Lock()
	if c.valid && c.cached.Value == stale {
		c.cached, c.valid = Token{}, false
	}
	c.mu.Unlock()
	if inv, ok := c.src.(interface{ Invalidate(string) }); ok {
		inv.Invalidate(stale)
	}
}
