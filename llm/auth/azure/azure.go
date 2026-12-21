//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

// Package azure provides an llm.TokenSource backed by Microsoft Entra
// ID credentials, for use with Azure-hosted model services.
package azure

import (
	"context"
	"fmt"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/policy"
	"github.com/Azure/azure-sdk-for-go/sdk/azidentity"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

// Scope is the Entra ID scope for Azure AI services.
const Scope = "https://cognitiveservices.azure.com/.default"

// NewTokenSource returns a token source that requests Scope from cred.
// A nil cred selects azidentity.NewDefaultAzureCredential. Errors are
// prefixed "azure credentials: ".
func NewTokenSource(cred azcore.TokenCredential) (llm.TokenSource, error) {
	if cred == nil {
		c, err := azidentity.NewDefaultAzureCredential(nil)
		if err != nil {
			return nil, fmt.Errorf("azure credentials: %w", err)
		}
		cred = c
	}
	return llm.TokenSourceFunc(func(ctx context.Context) (llm.Token, error) {
		at, err := cred.GetToken(ctx, policy.TokenRequestOptions{Scopes: []string{Scope}})
		if err != nil {
			return llm.Token{}, fmt.Errorf("azure credentials: %w", err)
		}
		return llm.Token{Value: at.Token, Expiry: at.ExpiresOn}, nil
	}), nil
}
