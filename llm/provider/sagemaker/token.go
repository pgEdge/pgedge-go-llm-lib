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
	"encoding/base64"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	v4 "github.com/aws/aws-sdk-go-v2/aws/signer/v4"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

const (
	tokenHost     = "sagemaker.amazonaws.com"
	tokenPrefix   = "sagemaker-api-key-" //nolint:gosec // a fixed token prefix, not a credential
	tokenVersion  = "&Version=1"
	tokenLifetime = 12 * time.Hour

	// emptyPayloadHash is the hex SHA-256 of an empty body. botocore's
	// SigV4QueryAuth, which the SageMaker Python SDK uses to build the
	// token, does not override SigV4Auth.payload, so the bodiless token
	// request is signed with this hash rather than UNSIGNED-PAYLOAD
	// (which only the S3 query signers use).
	emptyPayloadHash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)

// newBearerToken generates a SageMaker bearer token, ported from
// generate_token in the SageMaker Python SDK
// (sagemaker-core/src/sagemaker/core/token_generator/token_generator.py):
// a SigV4-presigned POST https://sagemaker.amazonaws.com/?Action=CallWithBearerToken,
// without its scheme, with "&Version=1" appended, base64-encoded and
// prefixed "sagemaker-api-key-".
//
// The lifetime is 12 hours, as in the Python SDK. Unlike the Python
// SDK, it is capped at the credentials' own expiry when that is sooner
// (and is at least one second), so that the token is never advertised
// as valid for longer than the credentials that signed it and the token
// cache refreshes it in time.
func newBearerToken(ctx context.Context, creds aws.CredentialsProvider, region string, now time.Time) (llm.Token, error) {
	c, err := creds.Retrieve(ctx)
	if err != nil {
		return llm.Token{}, fmt.Errorf("aws credentials: %w", err)
	}

	lifetime := tokenLifetime
	if c.CanExpire {
		lifetime = min(lifetime, c.Expires.Sub(now))
	}
	secs := max(int64(lifetime/time.Second), 1)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		"https://"+tokenHost+"/?Action=CallWithBearerToken&X-Amz-Expires="+strconv.FormatInt(secs, 10), nil)
	if err != nil {
		return llm.Token{}, fmt.Errorf("sagemaker bearer token: %w", err)
	}
	req.Host = tokenHost

	signed, _, err := v4.NewSigner().PresignHTTP(ctx, c, req, emptyPayloadHash, "sagemaker", region, now)
	if err != nil {
		return llm.Token{}, fmt.Errorf("sagemaker bearer token: %w", err)
	}

	raw := strings.TrimPrefix(signed, "https://") + tokenVersion
	return llm.Token{
		Value:  tokenPrefix + base64.StdEncoding.EncodeToString([]byte(raw)),
		Expiry: now.Add(time.Duration(secs) * time.Second),
	}, nil
}
