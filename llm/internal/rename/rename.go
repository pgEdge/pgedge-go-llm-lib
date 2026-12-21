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

// Stream forwards s, passing errors through Error. If ctx is cancelled
// whilst a chunk is waiting to be delivered, the returned stream reports
// ctx.Err() rather than ending as if it were complete.
func Stream(ctx context.Context, s *llm.Stream, provider string) *llm.Stream {
	chunks := make(chan llm.StreamChunk)
	errs := make(chan error, 1)
	go func() {
		defer close(chunks)
		defer close(errs)
		in, inErr := s.Chunks, s.Err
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
					select {
					case errs <- ctx.Err():
					default:
					}
					return
				}
			case e, ok := <-inErr:
				if !ok {
					inErr = nil
					continue
				}
				if e != nil {
					select {
					case errs <- Error(e, provider):
					default: // one error is enough; the buffer is full
					}
				}
			}
		}
	}()
	return &llm.Stream{Chunks: chunks, Err: errs}
}
