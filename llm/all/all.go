//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

// Package all registers all eight built-in LLM providers (Anthropic, Gemini,
// Ollama, OpenAI, SageMaker, TypeSafe, Vertex AI and Voyage). Importing it
// links the Google and AWS SDKs used by vertex and sagemaker; import the
// provider packages individually to avoid that.
//
// Import this package to make all providers available via llm.NewClient:
//
//	import (
//	    "github.com/pgEdge/pgedge-go-llm-lib/llm"
//	    _ "github.com/pgEdge/pgedge-go-llm-lib/llm/all"
//	)
package all

import (
	_ "github.com/pgEdge/pgedge-go-llm-lib/llm/provider/anthropic"
	_ "github.com/pgEdge/pgedge-go-llm-lib/llm/provider/gemini"
	_ "github.com/pgEdge/pgedge-go-llm-lib/llm/provider/ollama"
	_ "github.com/pgEdge/pgedge-go-llm-lib/llm/provider/openai"
	_ "github.com/pgEdge/pgedge-go-llm-lib/llm/provider/sagemaker"
	_ "github.com/pgEdge/pgedge-go-llm-lib/llm/provider/typesafe"
	_ "github.com/pgEdge/pgedge-go-llm-lib/llm/provider/vertex"
	_ "github.com/pgEdge/pgedge-go-llm-lib/llm/provider/voyage"
)
