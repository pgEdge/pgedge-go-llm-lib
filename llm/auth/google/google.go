//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

// Package google provides llm.TokenSource implementations backed by
// Google Application Default Credentials, for use with Vertex AI.
package google

import (
	"context"
	"fmt"

	"golang.org/x/oauth2"
	googleoauth "golang.org/x/oauth2/google"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

// Scope is the OAuth 2.0 scope for Google Cloud APIs.
const Scope = "https://www.googleapis.com/auth/cloud-platform"

// NewTokenSource finds Application Default Credentials with Scope and
// returns a token source for them. Errors are prefixed "google cloud
// credentials: ".
func NewTokenSource(ctx context.Context) (llm.TokenSource, error) {
	creds, err := googleoauth.FindDefaultCredentials(ctx, Scope)
	if err != nil {
		return nil, fmt.Errorf("google cloud credentials: %w", err)
	}
	return FromOAuth2(creds.TokenSource), nil
}

// FromOAuth2 adapts an oauth2.TokenSource. Errors are prefixed "google
// cloud credentials: ".
func FromOAuth2(ts oauth2.TokenSource) llm.TokenSource {
	return llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
		t, err := ts.Token()
		if err != nil {
			return llm.Token{}, fmt.Errorf("google cloud credentials: %w", err)
		}
		return llm.Token{Value: t.AccessToken, Expiry: t.Expiry}, nil
	})
}
