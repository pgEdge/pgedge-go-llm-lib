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
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/tokenauth"
)

type openAIEmbedRequest struct {
	Model string   `json:"model,omitempty"`
	Input []string `json:"input"`
}

type openAIEmbedResponse struct {
	Data []struct {
		Index     int       `json:"index"`
		Embedding []float64 `json:"embedding"`
	} `json:"data"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
		TotalTokens  int `json:"total_tokens"`
	} `json:"usage"`
}

type teiEmbedRequest struct {
	Inputs []string `json:"inputs"`
}

func (c *client) Embed(ctx context.Context, text string) ([]float64, error) {
	vecs, err := c.EmbedBatch(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	return vecs[0], nil
}

// EmbedBatch sends the whole batch in one request. SageMaker caps the
// request payload at 6 MB, and the batch is not split to stay under it.
func (c *client) EmbedBatch(ctx context.Context, texts []string) ([][]float64, error) {
	body, err := c.encode(texts)
	if err != nil {
		return nil, err
	}
	resp, err := c.invoke(ctx, body)
	if err != nil {
		return nil, err
	}
	vecs, usage, err := c.decode(resp)
	if err != nil {
		return nil, &llm.ProviderError{
			Err:      llm.ErrProviderError,
			Provider: providerName,
			Message:  "decode embeddings: " + err.Error(),
		}
	}
	if err := checkEmbeddings(vecs, len(texts)); err != nil {
		return nil, err
	}
	c.addUsage(usage)
	return vecs, nil
}

// invoke posts body to the endpoint and returns the body of a 2xx
// response.
func (c *client) invoke(ctx context.Context, body json.RawMessage) ([]byte, error) {
	headers := map[string]string{"Accept": "application/json"}
	if c.ext.InferenceComponent != "" {
		headers["X-Amzn-SageMaker-Inference-Component"] = c.ext.InferenceComponent
	}
	status, resp, err := httpclient.DoJSON(ctx, c.httpClient, http.MethodPost, c.embedURL, headers, body, nil)
	if err != nil {
		if pe, ok := tokenauth.ProviderError(err, providerName); ok {
			return nil, pe
		}
		return nil, &llm.ProviderError{
			Err:        llm.ErrProviderError,
			Message:    err.Error(),
			Provider:   providerName,
			StatusCode: status,
		}
	}
	if status < 200 || status >= 300 {
		return nil, &llm.ProviderError{
			Err:        statusToErr(status),
			Message:    errorMessage(status, resp),
			Provider:   providerName,
			StatusCode: status,
		}
	}
	return resp, nil
}

// checkEmbeddings checks that vecs holds want non-empty embeddings.
func checkEmbeddings(vecs [][]float64, want int) error {
	if len(vecs) != want {
		return &llm.ProviderError{
			Err:      llm.ErrProviderError,
			Provider: providerName,
			Message:  fmt.Sprintf("expected %d embeddings, got %d", want, len(vecs)),
		}
	}
	for i, v := range vecs {
		if len(v) == 0 {
			return &llm.ProviderError{
				Err:      llm.ErrProviderError,
				Provider: providerName,
				Message:  fmt.Sprintf("missing embedding at index %d", i),
			}
		}
	}
	return nil
}

// encode builds the request body as JSON, from the custom encoder when
// one is set and otherwise from the configured format.
func (c *client) encode(texts []string) (json.RawMessage, error) {
	if c.ext.EncodeEmbeddings != nil {
		b, err := c.ext.EncodeEmbeddings(c.opts.Model, texts)
		if err != nil {
			return nil, invalid("encode embeddings: " + err.Error())
		}
		if !json.Valid(b) {
			return nil, invalid("encode embeddings: EncodeEmbeddings did not return valid JSON")
		}
		return b, nil
	}
	var v any = openAIEmbedRequest{Model: c.opts.Model, Input: texts}
	if c.ext.EmbeddingFormat == FormatTEI {
		v = teiEmbedRequest{Inputs: texts}
	}
	b, err := json.Marshal(v)
	if err != nil {
		return nil, invalid("encode embeddings: " + err.Error())
	}
	return b, nil
}

// decode parses a successful response with the custom decoder when one
// is set and otherwise according to the configured format.
func (c *client) decode(body []byte) ([][]float64, llm.TokenUsage, error) {
	if c.ext.DecodeEmbeddings != nil {
		return c.ext.DecodeEmbeddings(body)
	}
	if c.ext.EmbeddingFormat == FormatTEI {
		var vecs [][]float64
		if err := json.Unmarshal(body, &vecs); err != nil {
			return nil, llm.TokenUsage{}, err
		}
		return vecs, llm.TokenUsage{}, nil
	}
	return decodeOpenAI(body)
}

// decodeOpenAI parses an OpenAI-format embeddings response.
func decodeOpenAI(body []byte) ([][]float64, llm.TokenUsage, error) {
	var r openAIEmbedResponse
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, llm.TokenUsage{}, err
	}
	// Place each embedding by its index; an index that repeats or falls
	// outside the response would otherwise misalign vectors and texts.
	vecs := make([][]float64, len(r.Data))
	seen := make([]bool, len(r.Data))
	for _, d := range r.Data {
		if d.Index < 0 || d.Index >= len(r.Data) || seen[d.Index] {
			return nil, llm.TokenUsage{}, fmt.Errorf("invalid or duplicate embedding index %d", d.Index)
		}
		seen[d.Index] = true
		vecs[d.Index] = d.Embedding
	}
	return vecs, llm.TokenUsage{PromptTokens: r.Usage.PromptTokens, TotalTokens: r.Usage.TotalTokens}, nil
}

func statusToErr(status int) error {
	switch {
	case status == http.StatusUnauthorized || status == http.StatusForbidden:
		return llm.ErrAuthentication
	case status == http.StatusTooManyRequests:
		return llm.ErrRateLimit
	case status == http.StatusBadRequest:
		return llm.ErrInvalidRequest
	case status == http.StatusNotFound:
		return llm.ErrNotFound
	default:
		return llm.ErrProviderError
	}
}

// errorMessage builds the message for a non-2xx response. Like the other
// providers it never quotes a body it could not parse.
func errorMessage(status int, body []byte) string {
	var e struct {
		Message      string `json:"message"`
		MessageUpper string `json:"Message"`
	}
	_ = json.Unmarshal(body, &e) // best effort
	detail := e.Message
	if detail == "" {
		detail = e.MessageUpper
	}
	if detail == "" {
		return fmt.Sprintf("HTTP %d", status)
	}
	return fmt.Sprintf("HTTP %d: %s", status, detail)
}
