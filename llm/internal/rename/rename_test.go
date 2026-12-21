//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package rename

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

func TestErrorRenamesOnCopy(t *testing.T) {
	orig := &llm.ProviderError{Err: llm.ErrAuthentication, Provider: "openai", Message: "bad", StatusCode: 401}
	wrapped := fmt.Errorf("outer: %w", orig)

	got := Error(wrapped, "cloud")
	var pe *llm.ProviderError
	if !errors.As(got, &pe) {
		t.Fatalf("got %T: %v", got, got)
	}
	if pe.Provider != "cloud" || pe.Message != "bad" || pe.StatusCode != 401 || !errors.Is(got, llm.ErrAuthentication) {
		t.Errorf("renamed error = %+v", pe)
	}
	if pe == orig {
		t.Error("returned the original error rather than a copy")
	}
	if orig.Provider != "openai" {
		t.Errorf("original mutated: Provider = %q", orig.Provider)
	}
}

func TestErrorLeavesOthersAlone(t *testing.T) {
	if Error(nil, "cloud") != nil {
		t.Error("nil error not returned as nil")
	}
	plain := errors.New("plain")
	if got := Error(plain, "cloud"); !errors.Is(got, plain) || got.Error() != "plain" {
		t.Error("non-provider error changed")
	}
	same := &llm.ProviderError{Err: llm.ErrProviderError, Provider: "cloud"}
	var got *llm.ProviderError
	if !errors.As(Error(same, "cloud"), &got) || got != same {
		t.Error("error already naming the provider was copied")
	}
}

func TestStreamForwardsChunksAndRenamesError(t *testing.T) {
	chunks := make(chan llm.StreamChunk, 2)
	errs := make(chan error, 1)
	chunks <- llm.StreamChunk{}
	chunks <- llm.StreamChunk{}
	close(chunks)
	errs <- &llm.ProviderError{Err: llm.ErrRateLimit, Provider: "openai"}
	close(errs)

	out := Stream(context.Background(), &llm.Stream{Chunks: chunks, Err: errs}, "cloud")
	n := 0
	for range out.Chunks {
		n++
	}
	if n != 2 {
		t.Errorf("forwarded %d chunks, want 2", n)
	}
	err := <-out.Err
	var pe *llm.ProviderError
	if !errors.As(err, &pe) || pe.Provider != "cloud" || !errors.Is(err, llm.ErrRateLimit) {
		t.Errorf("stream error = %v", err)
	}
	if _, ok := <-out.Err; ok {
		t.Error("error channel not closed")
	}
}

func TestStreamCancelReportsError(t *testing.T) {
	chunks := make(chan llm.StreamChunk)
	errs := make(chan error)
	ctx, cancel := context.WithCancel(context.Background())
	out := Stream(ctx, &llm.Stream{Chunks: chunks, Err: errs}, "cloud")

	// Cancel first, then hand the forwarder a chunk. Nothing reads
	// out.Chunks, so the forwarder can only take the cancellation path,
	// which must report the reason rather than end the stream cleanly.
	cancel()
	chunks <- llm.StreamChunk{}

	if err := <-out.Err; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled stream reported %v, want context.Canceled", err)
	}
	if _, ok := <-out.Chunks; ok {
		t.Error("chunk delivered after cancellation")
	}
}
