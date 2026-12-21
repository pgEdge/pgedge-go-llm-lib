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
	"testing/synctest"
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

// TestCachingTokenSourceSingleFlight runs in a synctest bubble so that
// synctest.Wait can confirm every caller is queued behind the gated
// fetch before it is released; without that, late callers could simply
// find the token already cached.
func TestCachingTokenSourceSingleFlight(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const callers = 20
		var fetches int32
		release := make(chan struct{})
		src := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
			atomic.AddInt32(&fetches, 1)
			<-release
			return Token{Value: "shared"}, nil
		}))

		results := make(chan string, callers)
		for i := 0; i < callers; i++ {
			go func() {
				tok, err := src.Token(context.Background())
				if err != nil {
					results <- "error: " + err.Error()
					return
				}
				results <- tok.Value
			}()
		}
		synctest.Wait() // one caller in the source, the rest queued
		if n := atomic.LoadInt32(&fetches); n != 1 {
			t.Fatalf("fetches before release = %d, want 1", n)
		}
		close(release)

		for i := 0; i < callers; i++ {
			if v := <-results; v != "shared" {
				t.Fatalf("caller got %q", v)
			}
		}
		if n := atomic.LoadInt32(&fetches); n != 1 {
			t.Fatalf("fetches = %d, want 1", n)
		}
	})
}

// TestCachingTokenSourceWaiterHonoursContext checks that a caller queued
// behind a fetch that never returns gives up when its own context ends,
// and that Invalidate does not block behind that fetch either.
func TestCachingTokenSourceWaiterHonoursContext(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		hang := make(chan struct{})
		defer close(hang)
		src := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
			<-hang // ignores its context, as an oauth2 fetch can
			return Token{Value: "late"}, nil
		}))

		go func() { _, _ = src.Token(context.Background()) }()
		synctest.Wait() // the first caller is now inside the hung fetch

		src.(interface{ Invalidate(string) }).Invalidate("late")

		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		start := time.Now()
		_, err := src.Token(ctx)
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("waiter error = %v, want context.DeadlineExceeded", err)
		}
		if waited := time.Since(start); waited != time.Second {
			t.Errorf("waiter returned after %v, want 1s", waited)
		}
	})
}

// TestCachingTokenSourceWaiterRetriesAfterFailure checks that a caller
// queued behind a failed fetch tries the source itself.
func TestCachingTokenSourceWaiterRetriesAfterFailure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var fetches int32
		release := make(chan struct{})
		src := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
			if atomic.AddInt32(&fetches, 1) == 1 {
				<-release
				return Token{}, errors.New("boom")
			}
			return Token{Value: "second"}, nil
		}))

		first := make(chan error, 1)
		go func() {
			_, err := src.Token(context.Background())
			first <- err
		}()
		synctest.Wait()
		second := make(chan Token, 1)
		go func() {
			tok, _ := src.Token(context.Background())
			second <- tok
		}()
		synctest.Wait() // the second caller is queued behind the first
		close(release)

		if err := <-first; err == nil {
			t.Fatal("first caller got no error")
		}
		if tok := <-second; tok.Value != "second" {
			t.Fatalf("queued caller got %q, want a token of its own", tok.Value)
		}
		if n := atomic.LoadInt32(&fetches); n != 2 {
			t.Fatalf("fetches = %d, want 2", n)
		}
	})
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

// TestCachingTokenSourceOwnerHonoursContext checks that the caller
// whose fetch is in progress returns when its context ends, even
// though the source ignores it, and that the token the fetch obtains
// afterwards is cached for the next caller.
func TestCachingTokenSourceOwnerHonoursContext(t *testing.T) {
	release := make(chan struct{})
	started := make(chan struct{})
	var calls atomic.Int32
	src := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
		if calls.Add(1) == 1 {
			close(started)
		}
		<-release // ignores its context
		return Token{Value: "late"}, nil
	}))

	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error, 1)
	go func() {
		_, err := src.Token(ctx)
		errc <- err
	}()
	<-started
	cancel()
	if err := <-errc; !errors.Is(err, context.Canceled) {
		t.Fatalf("owner error = %v, want context.Canceled", err)
	}

	close(release)
	tok, err := src.Token(context.Background())
	if err != nil || tok.Value != "late" {
		t.Fatalf("next caller got %+v, %v", tok, err)
	}
	if n := calls.Load(); n != 1 {
		t.Errorf("source called %d times, want 1", n)
	}
}

// invalidatingSource records the values passed to its Invalidate.
type invalidatingSource struct {
	mu    sync.Mutex
	stale []string
}

func (s *invalidatingSource) Token(context.Context) (Token, error) {
	return Token{Value: "inner"}, nil
}

func (s *invalidatingSource) Invalidate(stale string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stale = append(s.stale, stale)
}

func TestCachingTokenSourceInvalidateReachesSource(t *testing.T) {
	inner := &invalidatingSource{}
	src := CachingTokenSource(inner)
	if _, err := src.Token(context.Background()); err != nil {
		t.Fatal(err)
	}
	src.(interface{ Invalidate(string) }).Invalidate("inner")
	inner.mu.Lock()
	defer inner.mu.Unlock()
	if len(inner.stale) != 1 || inner.stale[0] != "inner" {
		t.Errorf("source Invalidate calls = %q, want [\"inner\"]", inner.stale)
	}
}

// TestCachingTokenSourceInvalidateDuringFetch checks that a fetch under
// way when Invalidate is called does not cache its token, which the
// source may have handed out before it learnt the token was rejected.
func TestCachingTokenSourceInvalidateDuringFetch(t *testing.T) {
	started := make(chan struct{}, 1)
	release := make(chan struct{})
	var calls atomic.Int32
	src := CachingTokenSource(TokenSourceFunc(func(context.Context) (Token, error) {
		if calls.Add(1) == 1 {
			started <- struct{}{}
			<-release
			return Token{Value: "rejected"}, nil
		}
		return Token{Value: "new"}, nil
	}))

	first := make(chan Token, 1)
	go func() {
		tok, _ := src.Token(context.Background())
		first <- tok
	}()
	<-started
	src.(interface{ Invalidate(string) }).Invalidate("rejected")
	close(release)
	if tok := <-first; tok.Value != "rejected" {
		t.Fatalf("in-flight fetch returned %q, want %q", tok.Value, "rejected")
	}

	tok, err := src.Token(context.Background())
	if err != nil || tok.Value != "new" {
		t.Errorf("Token after Invalidate = %q, %v; want %q from a new fetch", tok.Value, err, "new")
	}
}
