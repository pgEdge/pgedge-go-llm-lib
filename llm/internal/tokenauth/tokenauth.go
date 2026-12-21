//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

// Package tokenauth connects an llm.TokenSource to the internal HTTP
// client, so that a fresh bearer token is applied on every attempt.
package tokenauth

import (
	"errors"
	"net/http"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
)

type bearerTransport struct {
	inner http.RoundTripper
	src   llm.TokenSource
}

// Transport returns a wrapper, for httpclient.WithInnerTransport, that
// fetches a token from src for each attempt and sends it as a bearer
// credential on a clone of the request. A 401 response invalidates the
// token when src supports it. A failed fetch returns an
// *httpclient.CredentialError, which is never retried, unless the
// request's context has ended, in which case the context's error is
// returned instead.
func Transport(src llm.TokenSource) func(http.RoundTripper) http.RoundTripper {
	return func(inner http.RoundTripper) http.RoundTripper {
		return &bearerTransport{inner: inner, src: src}
	}
}

// RoundTrip implements http.RoundTripper.
func (t *bearerTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	tok, err := t.src.Token(req.Context())
	if err != nil {
		// A fetch cut short by the request's context is reported as
		// that context's error, like any other interrupted transport,
		// rather than as bad credentials.
		if ctxErr := req.Context().Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, &httpclient.CredentialError{Err: err}
	}
	clone := req.Clone(req.Context())
	clone.Header.Set("Authorization", "Bearer "+tok.Value)

	resp, err := t.inner.RoundTrip(clone)
	if err == nil && resp != nil && resp.StatusCode == http.StatusUnauthorized {
		if inv, ok := t.src.(interface{ Invalidate(string) }); ok {
			inv.Invalidate(tok.Value)
		}
	}
	return resp, err
}

// CloseIdleConnections passes through to the inner transport.
func (t *bearerTransport) CloseIdleConnections() {
	if ci, ok := t.inner.(interface{ CloseIdleConnections() }); ok {
		ci.CloseIdleConnections()
	}
}

// ProviderError converts a credential failure found anywhere in err's
// chain into an authentication error for the named provider. It reports
// false when err holds no credential failure.
func ProviderError(err error, provider string) (*llm.ProviderError, bool) {
	var ce *httpclient.CredentialError
	if !errors.As(err, &ce) {
		return nil, false
	}
	return &llm.ProviderError{
		Err:      llm.ErrAuthentication,
		Provider: provider,
		Message:  ce.Error(),
	}, true
}
