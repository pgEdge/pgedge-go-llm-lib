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
		f := &forwarder{ctx: ctx, chunks: chunks, provider: provider, in: s.Chunks, inErr: s.Err}
		if !f.run() {
			errs <- ctx.Err()
			go drain(f.in, f.inErr)
			return
		}
		if f.pending != nil {
			errs <- f.pending
		}
	}()
	return &llm.Stream{Chunks: chunks, Err: errs}
}

// forwarder holds the state of one Stream forwarding goroutine.
type forwarder struct {
	ctx      context.Context
	chunks   chan<- llm.StreamChunk
	provider string
	in       <-chan llm.StreamChunk // nil once closed
	inErr    <-chan error           // nil once closed
	pending  error                  // the first error seen, held back
}

// run forwards until both inputs are closed, and reports false if ctx
// was cancelled whilst a chunk was waiting to be delivered.
func (f *forwarder) run() bool {
	for f.in != nil || f.inErr != nil {
		if !f.step() {
			return false
		}
	}
	return true
}

// step handles one chunk or error from the input, and reports false if
// ctx was cancelled whilst delivering a chunk.
func (f *forwarder) step() bool {
	select {
	case ch, ok := <-f.in:
		if !ok {
			f.in = nil
			return true
		}
		return f.deliver(ch)
	case e, ok := <-f.inErr:
		switch {
		case !ok:
			f.inErr = nil
		case e != nil && f.pending == nil: // the first error is enough
			f.pending = Error(e, f.provider)
		}
		return true
	}
}

// deliver sends ch downstream, and reports false if ctx ended first.
func (f *forwarder) deliver(ch llm.StreamChunk) bool {
	select {
	case f.chunks <- ch:
		return true
	case <-f.ctx.Done():
		return false
	}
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
