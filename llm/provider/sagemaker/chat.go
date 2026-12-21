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

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/rename"
)

// rewriteError names SageMaker as the provider on any *llm.ProviderError
// from the inner openai client.
func rewriteError(err error) error { return rename.Error(err, providerName) }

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
	return rename.Stream(ctx, s, providerName), nil
}
