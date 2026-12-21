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
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// setClock replaces the package clock for the duration of a test and
// returns a function that moves it.
func setClock(t *testing.T, start time.Time) func(time.Time) {
	t.Helper()
	var mu sync.Mutex
	cur := start
	orig := now
	now = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return cur
	}
	t.Cleanup(func() { now = orig })
	return func(v time.Time) {
		mu.Lock()
		defer mu.Unlock()
		cur = v
	}
}

func TestCachingTokenSourceReusesUntilMargin(t *testing.T) {
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	set := setClock(t, t0)
	var fetches int32
	src := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
		atomic.AddInt32(&fetches, 1)
		return Token{Value: "tok", Expiry: t0.Add(time.Hour)}, nil
	}))

	for _, at := range []time.Duration{0, 54 * time.Minute} {
		set(t0.Add(at))
		tok, err := src.Token(context.Background())
		if err != nil || tok.Value != "tok" {
			t.Fatalf("Token at +%v = %+v, %v", at, tok, err)
		}
	}
	if n := atomic.LoadInt32(&fetches); n != 1 {
		t.Fatalf("fetches = %d, want 1", n)
	}

	set(t0.Add(55*time.Minute + time.Second))
	if _, err := src.Token(context.Background()); err != nil {
		t.Fatal(err)
	}
	if n := atomic.LoadInt32(&fetches); n != 2 {
		t.Fatalf("fetches = %d, want 2", n)
	}
}

func TestCachingTokenSourceZeroExpiryCachedUntilInvalidate(t *testing.T) {
	var fetches int32
	src := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
		atomic.AddInt32(&fetches, 1)
		return Token{Value: "static"}, nil
	}))
	get := func() {
		t.Helper()
		if _, err := src.Token(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
	want := func(n int32) {
		t.Helper()
		if got := atomic.LoadInt32(&fetches); got != n {
			t.Fatalf("fetches = %d, want %d", got, n)
		}
	}

	get()
	get()
	want(1)

	inv, ok := src.(interface{ Invalidate(stale string) })
	if !ok {
		t.Fatal("caching source does not implement Invalidate")
	}
	inv.Invalidate("other")
	get()
	want(1)

	inv.Invalidate("static")
	get()
	want(2)
}

func TestCachingTokenSourceErrorNotCached(t *testing.T) {
	var fetches int32
	boom := errors.New("boom")
	src := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
		if atomic.AddInt32(&fetches, 1) == 1 {
			return Token{}, boom
		}
		return Token{Value: "ok"}, nil
	}))

	if _, err := src.Token(context.Background()); !errors.Is(err, boom) {
		t.Fatalf("first error = %v, want boom", err)
	}
	tok, err := src.Token(context.Background())
	if err != nil || tok.Value != "ok" {
		t.Fatalf("second Token = %+v, %v", tok, err)
	}
	if n := atomic.LoadInt32(&fetches); n != 2 {
		t.Fatalf("fetches = %d, want 2", n)
	}
}

func TestCachingTokenSourceSingleFlight(t *testing.T) {
	const callers = 20
	var fetches int32
	started := make(chan struct{})
	release := make(chan struct{})
	src := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
		if atomic.AddInt32(&fetches, 1) == 1 {
			close(started)
		}
		<-release
		return Token{Value: "shared"}, nil
	}))

	var wg sync.WaitGroup
	results := make(chan string, callers)
	for i := 0; i < callers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			tok, err := src.Token(context.Background())
			if err != nil {
				results <- "error: " + err.Error()
				return
			}
			results <- tok.Value
		}()
	}
	<-started
	close(release)
	wg.Wait()
	close(results)

	for v := range results {
		if v != "shared" {
			t.Fatalf("caller got %q", v)
		}
	}
	if n := atomic.LoadInt32(&fetches); n != 1 {
		t.Fatalf("fetches = %d, want 1", n)
	}
}

func TestCachingTokenSourceIdempotentWrap(t *testing.T) {
	c := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
		return Token{Value: "x"}, nil
	}))
	if CachingTokenSource(c) != c {
		t.Fatal("wrapping a caching source returned a different value")
	}
	if CachingTokenSource(nil) != nil {
		t.Fatal("CachingTokenSource(nil) != nil")
	}
}
