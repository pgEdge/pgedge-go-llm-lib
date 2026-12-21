//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

// Package rename lets a provider that delegates to another provider's
// client (for example, a cloud service fronting an OpenAI-compatible
// route) report errors under its own name.
package rename

import (
	"context"
	"errors"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

// Error names provider on any *llm.ProviderError in err's chain. It
// returns a copy and never mutates the original, which may be a shared
// value. Other errors, nil, and errors already naming provider are
// returned unchanged.
func Error(err error, provider string) error {
	var pe *llm.ProviderError
	if err == nil || !errors.As(err, &pe) || pe.Provider == provider {
		return err
	}
	cp := *pe
	cp.Provider = provider
	return &cp
}

// Stream forwards s, passing errors through Error. An error from s is
// held back until s.Chunks is closed, so every chunk sent before it is
// delivered first. If ctx is cancelled whilst a chunk is waiting to be
// delivered, the returned stream reports ctx.Err() rather than ending
// as if it were complete, and s is drained in the background so that
// its producer can finish and release its connection.
func Stream(ctx context.Context, s *llm.Stream, provider string) *llm.Stream {
	chunks := make(chan llm.StreamChunk)
	// errs holds at most one error and is written once, after the loop
	// or on cancellation, so the send never blocks.
	errs := make(chan error, 1)
	go func() {
		defer close(chunks)
		defer close(errs)
		in, inErr := s.Chunks, s.Err
		var pending error
		for in != nil || inErr != nil {
			select {
			case ch, ok := <-in:
				if !ok {
					in = nil
					continue
				}
				select {
				case chunks <- ch:
				case <-ctx.Done():
					errs <- ctx.Err()
					go drain(in, inErr)
					return
				}
			case e, ok := <-inErr:
				if !ok {
					inErr = nil
					continue
				}
				if e != nil && pending == nil { // the first error is enough
					pending = Error(e, provider)
				}
			}
		}
		if pending != nil {
			errs <- pending
		}
	}()
	return &llm.Stream{Chunks: chunks, Err: errs}
}

// drain discards whatever remains of a stream until its producer closes
// it. in must not be nil; inErr may be, once it has been closed. It reads
// in to the end before inErr, so it relies on the producer never blocking
// on an error send before closing in: openai's streams buffer their single
// error, which holds.
func drain(in <-chan llm.StreamChunk, inErr <-chan error) {
	for range in {
	}
	if inErr != nil {
		for range inErr {
		}
	}
}
