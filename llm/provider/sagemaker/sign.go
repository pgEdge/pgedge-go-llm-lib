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
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	v4 "github.com/aws/aws-sdk-go-v2/aws/signer/v4"

	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
)

type signingRoundTripper struct {
	inner  http.RoundTripper
	creds  aws.CredentialsProvider
	region string
	now    func() time.Time
	signer *v4.Signer
}

// signingTransport returns a wrapper, for httpclient.WithInnerTransport,
// that signs each attempt with AWS Signature Version 4 for the
// "sagemaker" service, so a retry is re-signed with a fresh timestamp
// and the current credentials. A failure to retrieve credentials is
// returned as an *httpclient.CredentialError, which is never retried,
// unless the request's context has ended, when the context's error is
// returned instead.
func signingTransport(creds aws.CredentialsProvider, region string, now func() time.Time) func(http.RoundTripper) http.RoundTripper {
	return func(inner http.RoundTripper) http.RoundTripper {
		return &signingRoundTripper{inner: inner, creds: creds, region: region, now: now, signer: v4.NewSigner()}
	}
}

// RoundTrip implements http.RoundTripper.
func (t *signingRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	ctx := req.Context()
	c, err := t.creds.Retrieve(ctx)
	if err != nil {
		// A retrieval cut short by the request's context is reported
		// as that context's error, not as bad credentials.
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, &httpclient.CredentialError{Err: fmt.Errorf("aws credentials: %w", err)}
	}

	clone := req.Clone(ctx)
	hash, err := payloadHash(clone)
	if err != nil {
		return nil, err
	}
	if err := t.signer.SignHTTP(ctx, c, clone, hash, "sagemaker", t.region, t.now()); err != nil {
		return nil, fmt.Errorf("sign request: %w", err)
	}
	return t.inner.RoundTrip(clone)
}

// payloadHash returns the hex SHA-256 of the request body, read through
// GetBody so that the body itself is left unread for sending.
func payloadHash(req *http.Request) (string, error) {
	if req.Body == nil || req.Body == http.NoBody {
		return emptyPayloadHash, nil
	}
	if req.GetBody == nil {
		return "", fmt.Errorf("sign request: body cannot be re-read for signing")
	}
	rc, err := req.GetBody()
	if err != nil {
		return "", fmt.Errorf("sign request: %w", err)
	}
	h := sha256.New()
	_, err = io.Copy(h, rc)
	_ = rc.Close()
	if err != nil {
		return "", fmt.Errorf("sign request: %w", err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// CloseIdleConnections passes through to the inner transport.
func (t *signingRoundTripper) CloseIdleConnections() {
	if ci, ok := t.inner.(interface{ CloseIdleConnections() }); ok {
		ci.CloseIdleConnections()
	}
}
