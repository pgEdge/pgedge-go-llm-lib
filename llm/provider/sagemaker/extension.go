//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

// Package sagemaker implements the llm.Client interface for models
// hosted on Amazon SageMaker AI real-time endpoints.
//
// Embeddings are sent to the endpoint's InvokeEndpoint route
// (/endpoints/<name>/invocations), signed with AWS Signature Version 4
// on every attempt. The whole batch goes in one request; SageMaker caps
// the payload at 6 MB, and the library does not split it. Chat and
// ChatStream use the endpoint's OpenAI-compatible route
// (/endpoints/<name>/openai/v1) through an internal openai client,
// authenticated with short-lived SageMaker bearer tokens generated
// locally from the AWS credentials.
//
// Credentials come from the AWS SDK's default chain
// (config.LoadDefaultConfig) unless Extension.Credentials is set. The
// endpoint name and other settings are supplied through Extension in
// llm.Options.Extensions. Options.APIKey, Options.APIKeyFile and
// Options.TokenSource are rejected.
//
// ListModels reports only the configured endpoint name, with no
// capabilities claimed, as the library cannot know what the container
// serves.
package sagemaker

import (
	"github.com/aws/aws-sdk-go-v2/aws"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
)

// Embedding request and response formats understood without a custom
// codec.
const (
	// FormatOpenAI sends {"model": ..., "input": [...]} and reads
	// {"data": [{"index": i, "embedding": [...]}], "usage": {...}}.
	// It is the default.
	FormatOpenAI = "openai"

	// FormatTEI sends {"inputs": [...]} and reads [[...], ...], as
	// served by Hugging Face Text Embeddings Inference containers.
	FormatTEI = "tei"
)

// Extension carries the SageMaker settings for a client. Pass it in
// llm.Options.Extensions.
type Extension struct {
	// Endpoint is the SageMaker endpoint name (required).
	Endpoint string

	// Region is the AWS region, such as "eu-west-2". Empty falls back
	// to the region from the AWS configuration (AWS_REGION or the
	// shared config file); construction fails when neither is set.
	Region string

	// InferenceComponent names an inference component on the endpoint.
	// When set, embeddings carry the
	// X-Amzn-SageMaker-Inference-Component header and chat uses the
	// component's OpenAI-compatible route.
	InferenceComponent string

	// EmbeddingFormat is FormatOpenAI (the default when empty) or
	// FormatTEI. It is ignored when EncodeEmbeddings and
	// DecodeEmbeddings are set.
	EmbeddingFormat string

	// EncodeEmbeddings builds the JSON request body for an embedding
	// batch, for containers that speak neither built-in format. It must
	// be set together with DecodeEmbeddings.
	EncodeEmbeddings func(model string, texts []string) ([]byte, error)

	// DecodeEmbeddings parses a successful embedding response into one
	// vector per input text, in order, and the token usage if known.
	DecodeEmbeddings func(body []byte) ([][]float64, llm.TokenUsage, error)

	// Credentials optionally overrides the AWS SDK's default credential
	// chain. It is called on every request attempt and token refresh,
	// so wrap anything costly in aws.NewCredentialsCache.
	Credentials aws.CredentialsProvider
}

// ProviderName returns "sagemaker" so the extension can be found in a
// generic []llm.ProviderExtension.
func (Extension) ProviderName() string { return providerName }
