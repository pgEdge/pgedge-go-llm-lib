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
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"net/url"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
)

const (
	testAccessKey = "AKIDEXAMPLE"
	testSecret    = "fake-secret-key-for-tests-only"
)

var fixedTime = time.Date(2026, 12, 21, 10, 0, 0, 0, time.UTC)

func staticCreds() aws.CredentialsProvider {
	return aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
		return aws.Credentials{AccessKeyID: testAccessKey, SecretAccessKey: testSecret}, nil
	})
}

// expiringCreds is a provider whose credentials expire at a fixed time.
type expiringCreds struct{ expires time.Time }

func (e expiringCreds) Retrieve(context.Context) (aws.Credentials, error) {
	return aws.Credentials{
		AccessKeyID:     testAccessKey,
		SecretAccessKey: testSecret,
		CanExpire:       true,
		Expires:         e.expires,
	}, nil
}

// failingCreds always fails to retrieve credentials.
type failingCreds struct{ calls *int }

func (f failingCreds) Retrieve(context.Context) (aws.Credentials, error) {
	if f.calls != nil {
		*f.calls++
	}
	return aws.Credentials{}, errors.New("no credentials found")
}

func decodeToken(t *testing.T, value string) string {
	t.Helper()
	if !strings.HasPrefix(value, "sagemaker-api-key-") {
		t.Fatalf("token %q lacks the sagemaker-api-key- prefix", value)
	}
	raw, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(value, "sagemaker-api-key-"))
	if err != nil {
		t.Fatalf("token is not standard base64: %v", err)
	}
	return string(raw)
}

func TestBearerTokenLayout(t *testing.T) {
	tok, err := newBearerToken(context.Background(), staticCreds(), "us-west-2", fixedTime)
	if err != nil {
		t.Fatal(err)
	}
	s := decodeToken(t, tok.Value)
	if !strings.HasPrefix(s, "sagemaker.amazonaws.com/?") {
		t.Errorf("decoded token %q does not start with the host and path", s)
	}
	for _, want := range []string{
		"Action=CallWithBearerToken",
		"X-Amz-Algorithm=AWS4-HMAC-SHA256",
		"X-Amz-Credential=AKIDEXAMPLE%2F20261221%2Fus-west-2%2Fsagemaker%2Faws4_request",
		"X-Amz-Date=20261221T100000Z",
		"X-Amz-Expires=43200",
		"X-Amz-SignedHeaders=host",
		"X-Amz-Signature=",
	} {
		if !strings.Contains(s, want) {
			t.Errorf("decoded token %q lacks %q", s, want)
		}
	}
	if !strings.HasSuffix(s, "&Version=1") {
		t.Errorf("decoded token %q does not end with &Version=1", s)
	}
	if want := fixedTime.Add(12 * time.Hour); !tok.Expiry.Equal(want) {
		t.Errorf("Expiry = %v, want %v", tok.Expiry, want)
	}
}

// TestBearerTokenSignsEmptyPayloadHash recomputes the SigV4 signature by
// hand from the token's own query parameters, using the SHA-256 of an
// empty body as the payload hash, as botocore's SigV4QueryAuth does for
// the bodiless token request. It also checks that UNSIGNED-PAYLOAD
// would have given a different signature, so the test cannot pass by
// accident.
func TestBearerTokenSignsEmptyPayloadHash(t *testing.T) {
	tok, err := newBearerToken(context.Background(), staticCreds(), "us-west-2", fixedTime)
	if err != nil {
		t.Fatal(err)
	}
	s := strings.TrimSuffix(decodeToken(t, tok.Value), "&Version=1")
	_, rawQuery, _ := strings.Cut(s, "?")
	params, err := url.ParseQuery(rawQuery)
	if err != nil {
		t.Fatal(err)
	}
	got := params.Get("X-Amz-Signature")
	params.Del("X-Amz-Signature")

	const emptySHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
	if want := manualSignature(params, emptySHA256); got != want {
		t.Errorf("signature %s, want %s (empty-body payload hash)", got, want)
	}
	if manualSignature(params, "UNSIGNED-PAYLOAD") == got {
		t.Error("signature matches UNSIGNED-PAYLOAD; want the empty-body hash")
	}
}

// manualSignature computes a SigV4 query signature for
// POST https://sagemaker.amazonaws.com/ independently of the AWS SDK.
func manualSignature(q url.Values, payloadHash string) string {
	keys := make([]string, 0, len(q))
	for k := range q {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	enc := func(s string) string { return strings.ReplaceAll(url.QueryEscape(s), "+", "%20") }
	parts := make([]string, len(keys))
	for i, k := range keys {
		parts[i] = enc(k) + "=" + enc(q.Get(k))
	}
	canonical := strings.Join([]string{
		"POST", "/", strings.Join(parts, "&"),
		"host:sagemaker.amazonaws.com\n", "host", payloadHash,
	}, "\n")
	sum := sha256.Sum256([]byte(canonical))
	date := q.Get("X-Amz-Date")
	scope := date[:8] + "/us-west-2/sagemaker/aws4_request"
	toSign := "AWS4-HMAC-SHA256\n" + date + "\n" + scope + "\n" + hex.EncodeToString(sum[:])
	mac := func(key []byte, data string) []byte {
		h := hmac.New(sha256.New, key)
		h.Write([]byte(data))
		return h.Sum(nil)
	}
	k := mac([]byte("AWS4"+testSecret), date[:8])
	k = mac(k, "us-west-2")
	k = mac(k, "sagemaker")
	k = mac(k, "aws4_request")
	return hex.EncodeToString(mac(k, toSign))
}

func TestBearerTokenCappedByCredentialExpiry(t *testing.T) {
	creds := expiringCreds{expires: fixedTime.Add(time.Hour)}
	tok, err := newBearerToken(context.Background(), creds, "us-west-2", fixedTime)
	if err != nil {
		t.Fatal(err)
	}
	if s := decodeToken(t, tok.Value); !strings.Contains(s, "X-Amz-Expires=3600&") {
		t.Errorf("decoded token %q lacks X-Amz-Expires=3600", s)
	}
	if want := fixedTime.Add(time.Hour); !tok.Expiry.Equal(want) {
		t.Errorf("Expiry = %v, want %v", tok.Expiry, want)
	}
}

func TestBearerTokenLifetimeAtLeastOneSecond(t *testing.T) {
	creds := expiringCreds{expires: fixedTime.Add(-time.Minute)}
	tok, err := newBearerToken(context.Background(), creds, "us-west-2", fixedTime)
	if err != nil {
		t.Fatal(err)
	}
	if s := decodeToken(t, tok.Value); !strings.Contains(s, "X-Amz-Expires=1&") {
		t.Errorf("decoded token %q lacks X-Amz-Expires=1", s)
	}
}

func TestBearerTokenCredentialError(t *testing.T) {
	_, err := newBearerToken(context.Background(), failingCreds{}, "us-west-2", fixedTime)
	if err == nil || !strings.Contains(err.Error(), "aws credentials: no credentials found") {
		t.Fatalf("err = %v, want one naming aws credentials", err)
	}
}

func TestNewBearerTokenRequestError(t *testing.T) {
	// A nil context is the one way to make http.NewRequestWithContext
	// fail for the fixed token URL.
	var nilCtx context.Context
	_, err := newBearerToken(nilCtx, staticCreds(), "us-west-2", fixedTime)
	if err == nil || !strings.Contains(err.Error(), "sagemaker bearer token: ") {
		t.Fatalf("err = %v", err)
	}
}
