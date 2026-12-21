//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package azure

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/policy"
)

type fakeCred struct {
	tok    azcore.AccessToken
	err    error
	scopes []string
}

func (f *fakeCred) GetToken(_ context.Context, o policy.TokenRequestOptions) (azcore.AccessToken, error) {
	f.scopes = o.Scopes
	return f.tok, f.err
}

func TestAzureTokenSourceMapsToken(t *testing.T) {
	exp := time.Date(2030, 1, 2, 3, 4, 5, 0, time.UTC)
	c := &fakeCred{tok: azcore.AccessToken{Token: "test-token", ExpiresOn: exp}}
	ts, err := NewTokenSource(c)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := ts.Token(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if tok.Value != "test-token" || !tok.Expiry.Equal(exp) {
		t.Errorf("got %+v", tok)
	}
	if len(c.scopes) != 1 || c.scopes[0] != Scope {
		t.Errorf("scopes = %v", c.scopes)
	}
}

func TestAzureTokenSourceErrorPrefixed(t *testing.T) {
	cause := errors.New("boom")
	ts, _ := NewTokenSource(&fakeCred{err: cause})
	_, err := ts.Token(context.Background())
	if err == nil || !strings.HasPrefix(err.Error(), "azure credentials: ") {
		t.Fatalf("err = %v", err)
	}
	if !errors.Is(err, cause) {
		t.Error("cause not wrapped")
	}
}

func TestAzureNewTokenSourceDefaultCredential(t *testing.T) {
	// Building the default credential chain reads only environment
	// variables and local files; no token is requested, so neither
	// the network nor the instance metadata service is contacted.
	t.Setenv("AZURE_TENANT_ID", "00000000-0000-0000-0000-000000000000")
	t.Setenv("AZURE_CLIENT_ID", "00000000-0000-0000-0000-000000000001")
	t.Setenv("AZURE_CLIENT_SECRET", "test-secret-not-real")
	ts, err := NewTokenSource(nil)
	if err != nil {
		t.Fatal(err)
	}
	if ts == nil {
		t.Fatal("nil token source")
	}
}

func TestAzureNewTokenSourceDefaultCredentialError(t *testing.T) {
	// An unknown credential list makes the default chain fail to build.
	t.Setenv("AZURE_TOKEN_CREDENTIALS", "no-such-credential")
	_, err := NewTokenSource(nil)
	if err == nil || !strings.HasPrefix(err.Error(), "azure credentials: ") {
		t.Fatalf("err = %v", err)
	}
}
