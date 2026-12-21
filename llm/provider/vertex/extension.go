//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

// Package vertex implements the llm.Client interface for Google Cloud
// Vertex AI.
//
// Embeddings use the publisher models' :predict method. Chat and
// ChatStream use Vertex's OpenAI-compatible endpoint through an
// internal openai client, so model names are passed through exactly as
// given; Vertex expects the publisher prefix, for example
// "google/gemini-2.5-flash". Chat model discovery is not offered:
// ListModels reports only the documented embedding models.
//
// Authentication uses OAuth 2.0 bearer tokens only. Unless
// llm.Options.TokenSource is set, Application Default Credentials are
// resolved when the client is constructed. Project and location are
// supplied through Extension in llm.Options.Extensions.
package vertex

// Extension carries the Vertex AI settings for a client. Pass it in
// llm.Options.Extensions. Project and Location are required, and no
// default location is guessed.
type Extension struct {
	// Project is the Google Cloud project ID (required).
	Project string

	// Location is the Vertex AI region, such as "us-central1", or
	// "global" (required).
	Location string

	// TaskType is the embedding task type, such as
	// "RETRIEVAL_DOCUMENT". Empty omits it.
	TaskType string

	// OutputDimensionality asks for a smaller embedding vector. Zero
	// omits it.
	OutputDimensionality int

	// AutoTruncate controls truncation of over-long input; nil leaves
	// the service default.
	AutoTruncate *bool
}

// ProviderName returns "vertex" so the extension can be found in a
// generic []llm.ProviderExtension.
func (Extension) ProviderName() string { return providerName }
