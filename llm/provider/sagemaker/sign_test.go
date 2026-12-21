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
	"bytes"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"

	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
)

// roundTripperFunc adapts a function to http.RoundTripper.
type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// closableTransport records CloseIdleConnections calls.
type closableTransport struct {
	roundTripperFunc
	closed int
}

func (c *closableTransport) CloseIdleConnections() { c.closed++ }

// errReader fails on the first read.
type errReader struct{}

func (errReader) Read([]byte) (int, error) { return 0, errors.New("read failed") }

func newSigningRequest(t *testing.T, body io.Reader) *http.Request {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, "https://example.invalid/endpoints/ep/invocations", body)
	if err != nil {
		t.Fatal(err)
	}
	return req
}

func newSigner(inner http.RoundTripper, creds aws.CredentialsProvider) http.RoundTripper {
	return signingTransport(creds, "us-west-2", func() time.Time { return fixedTime })(inner)
}

func okTransport() roundTripperFunc {
	return func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}, nil
	}
}

func TestPayloadHash(t *testing.T) {
	const helloSHA256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
	failingGetBody := newSigningRequest(t, strings.NewReader("x"))
	failingGetBody.GetBody = func() (io.ReadCloser, error) { return nil, errors.New("no body") }
	noGetBody := newSigningRequest(t, strings.NewReader("x"))
	noGetBody.GetBody = nil
	unreadable := newSigningRequest(t, strings.NewReader("x"))
	unreadable.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(errReader{}), nil }
	noBody := newSigningRequest(t, nil)
	noBody.Body = http.NoBody

	cases := []struct {
		name    string
		req     *http.Request
		want    string
		wantErr string
	}{
		{name: "nil body", req: newSigningRequest(t, nil), want: emptyPayloadHash},
		{name: "no body", req: noBody, want: emptyPayloadHash},
		{name: "readable body", req: newSigningRequest(t, bytes.NewReader([]byte("hello"))), want: helloSHA256},
		{name: "body cannot be re-read", req: noGetBody, wantErr: "cannot be re-read"},
		{name: "GetBody fails", req: failingGetBody, wantErr: "no body"},
		{name: "read fails", req: unreadable, wantErr: "read failed"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := payloadHash(tc.req)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("err = %v, want it to contain %q", err, tc.wantErr)
				}
				return
			}
			if err != nil || got != tc.want {
				t.Errorf("got %q, %v; want %q", got, err, tc.want)
			}
		})
	}
}

func TestSigningRoundTripperSigns(t *testing.T) {
	var seen *http.Request
	rt := newSigner(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		seen = r
		return okTransport()(r)
	}), staticCreds())
	req := newSigningRequest(t, strings.NewReader("hello"))
	if _, err := rt.RoundTrip(req); err != nil {
		t.Fatal(err)
	}
	if a := seen.Header.Get("Authorization"); !strings.HasPrefix(a, "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/") {
		t.Errorf("Authorization = %q", a)
	}
	if req.Header.Get("Authorization") != "" {
		t.Error("the caller's request was modified")
	}
}

func TestSigningRoundTripperBodyErrors(t *testing.T) {
	req := newSigningRequest(t, strings.NewReader("x"))
	req.GetBody = nil
	_, err := newSigner(okTransport(), staticCreds()).RoundTrip(req)
	if err == nil || !strings.Contains(err.Error(), "cannot be re-read") {
		t.Fatalf("err = %v", err)
	}
}

func TestSigningRoundTripperCredentialError(t *testing.T) {
	_, err := newSigner(okTransport(), failingCreds{}).RoundTrip(newSigningRequest(t, nil))
	var ce *httpclient.CredentialError
	if !errors.As(err, &ce) {
		t.Fatalf("err = %v, want *httpclient.CredentialError", err)
	}
}

func TestSigningRoundTripperCloseIdleConnections(t *testing.T) {
	inner := &closableTransport{roundTripperFunc: okTransport()}
	rt := newSigner(inner, staticCreds())
	rt.(interface{ CloseIdleConnections() }).CloseIdleConnections()
	if inner.closed != 1 {
		t.Errorf("inner CloseIdleConnections called %d times, want 1", inner.closed)
	}
	// An inner transport without the method is fine.
	newSigner(okTransport(), staticCreds()).(interface{ CloseIdleConnections() }).CloseIdleConnections()
}
