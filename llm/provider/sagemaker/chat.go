//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package sagemaker

import (
	"context"
	"errors"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

// rewriteError names SageMaker as the provider on any *llm.ProviderError
// from the inner openai client. It returns a copy and never mutates the
// original, which may be a shared value.
func rewriteError(err error) error {
	var pe *llm.ProviderError
	if err == nil || !errors.As(err, &pe) || pe.Provider == providerName {
		return err
	}
	cp := *pe
	cp.Provider = providerName
	return &cp
}

func (c *client) Chat(ctx context.Context, req llm.ChatRequest) (*llm.ChatResponse, error) {
	resp, err := c.chat.Chat(ctx, req)
	if err != nil {
		return nil, rewriteError(err)
	}
	return resp, nil
}

func (c *client) ChatStream(ctx context.Context, req llm.ChatRequest) (*llm.Stream, error) {
	s, err := c.chat.ChatStream(ctx, req)
	if err != nil {
		return nil, rewriteError(err)
	}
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
					// Tell the consumer why the stream stopped, so
					// it does not mistake it for a clean end.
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
					case errs <- rewriteError(e):
					default: // one error is enough; the buffer is full
					}
				}
			}
		}
	}()
	return &llm.Stream{Chunks: chunks, Err: errs}, nil
}
