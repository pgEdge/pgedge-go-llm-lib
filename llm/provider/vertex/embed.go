//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package vertex

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"sync"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/redact"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/tokenauth"
)

type client struct {
	httpClient *http.Client
	chat       llm.Client
	src        llm.TokenSource
	opts       llm.Options
	ext        Extension
	embedURL   string // up to and including ".../publishers/google/models/"

	usageMu sync.Mutex
	usage   llm.TokenUsage
}

func (c *client) Provider() string { return providerName }
func (c *client) Model() string    { return c.opts.Model }

// Usage reports the tokens used by embeddings and chat together.
func (c *client) Usage() llm.TokenUsage {
	c.usageMu.Lock()
	u := c.usage
	c.usageMu.Unlock()
	u.Add(c.chat.Usage())
	return u
}

func (c *client) ResetUsage() {
	c.usageMu.Lock()
	c.usage = llm.TokenUsage{}
	c.usageMu.Unlock()
	c.chat.ResetUsage()
}

func (c *client) addUsage(u llm.TokenUsage) {
	c.usageMu.Lock()
	defer c.usageMu.Unlock()
	c.usage.Add(u)
}

// Ping fetches a token, which verifies the credentials, and makes no
// call to the model service. If ctx ends first, ctx.Err() is returned.
func (c *client) Ping(ctx context.Context) error {
	if _, err := c.src.Token(ctx); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
		return &llm.ProviderError{
			Err:      llm.ErrAuthentication,
			Provider: providerName,
			Message:  "credentials: " + err.Error(),
		}
	}
	return nil
}

func notSupported(what string) error {
	return &llm.ProviderError{
		Err:      llm.ErrNotSupported,
		Provider: providerName,
		Message:  "Vertex AI provider does not support " + what,
	}
}

func (c *client) Rerank(context.Context, llm.RerankRequest) (*llm.RerankResponse, error) {
	return nil, notSupported("reranking")
}

func (c *client) Decide(context.Context, llm.DecisionRequest) (*llm.DecisionResponse, error) {
	return nil, notSupported("decision models")
}

func (c *client) EmbedMultimodal(context.Context, llm.MultimodalEmbedRequest) ([][]float64, error) {
	return nil, notSupported("multimodal embeddings")
}

// ---------- Models ----------

func (c *client) ListModels(ctx context.Context, opts ...llm.ListModelsOption) ([]string, error) {
	infos, err := c.ListModelsWithMetadata(ctx, opts...)
	if err != nil {
		return nil, err
	}
	names := make([]string, len(infos))
	for i, info := range infos {
		names[i] = info.ID
	}
	return names, nil
}

func (c *client) ListModelsWithMetadata(_ context.Context, opts ...llm.ListModelsOption) ([]llm.ModelInfo, error) {
	cfg := llm.ListModelsConfig{}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return llm.FilterModelInfos(embeddingCatalogue(), cfg), nil
}

// embeddingCatalogue lists the documented Vertex AI embedding models.
// Chat model discovery is not offered.
func embeddingCatalogue() []llm.ModelInfo {
	caps := []llm.ModelCapability{llm.ModelCapabilityEmbeddings}
	return []llm.ModelInfo{
		{ID: "gemini-embedding-001", Capabilities: caps, Dimensions: 3072, ContextWindow: 2048},
		{ID: "gemini-embedding-2", Capabilities: caps, Dimensions: 3072, ContextWindow: 8192},
		{ID: "text-embedding-005", Capabilities: caps, Dimensions: 768, ContextWindow: 2048},
		{ID: "text-multilingual-embedding-002", Capabilities: caps, Dimensions: 768, ContextWindow: 2048},
	}
}

// ---------- Embeddings ----------

type predictInstance struct {
	Content  string `json:"content"`
	TaskType string `json:"task_type,omitempty"`
}

type predictParameters struct {
	AutoTruncate         *bool `json:"autoTruncate,omitempty"`
	OutputDimensionality int   `json:"outputDimensionality,omitempty"`
}

type predictRequest struct {
	Instances  []predictInstance  `json:"instances"`
	Parameters *predictParameters `json:"parameters,omitempty"`
}

type predictResponse struct {
	Predictions []struct {
		Embeddings struct {
			Values     []float64 `json:"values"`
			Statistics struct {
				TokenCount int `json:"token_count"`
			} `json:"statistics"`
		} `json:"embeddings"`
	} `json:"predictions"`
}

// batchSize is the number of instances Vertex accepts per request.
func batchSize(model string) int {
	if model == "gemini-embedding-001" {
		return 1
	}
	return 5
}

func (c *client) Embed(ctx context.Context, text string) ([]float64, error) {
	vecs, err := c.EmbedBatch(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	return vecs[0], nil
}

func (c *client) EmbedBatch(ctx context.Context, texts []string) ([][]float64, error) {
	model := c.opts.Model
	if model == "" {
		return nil, invalid("Vertex AI embeddings require Options.Model")
	}
	size := batchSize(model)
	out := make([][]float64, 0, len(texts))
	for start := 0; start < len(texts); start += size {
		end := min(start+size, len(texts))
		vecs, tokens, err := c.predict(ctx, model, texts[start:end])
		if err != nil {
			return nil, err
		}
		// Count each sub-batch as it succeeds, so the tokens already
		// billed are not lost if a later sub-batch fails.
		c.addUsage(llm.TokenUsage{PromptTokens: tokens, TotalTokens: tokens})
		out = append(out, vecs...)
	}
	return out, nil
}

func (c *client) predict(ctx context.Context, model string, texts []string) ([][]float64, int, error) {
	ctx = tokenauth.WithRecord(ctx)
	req := c.predictRequest(texts)
	var resp predictResponse
	headers := map[string]string{"Content-Type": "application/json"}
	status, body, err := httpclient.DoJSON(ctx, c.httpClient, http.MethodPost,
		c.embedURL+url.PathEscape(model)+":predict", headers, req, &resp)
	if err != nil {
		if pe, ok := tokenauth.ProviderError(err, providerName); ok {
			return nil, 0, pe
		}
		return nil, 0, &llm.ProviderError{
			Err:        llm.ErrProviderError,
			Message:    redact.Message(err.Error(), tokenauth.Sent(ctx)...),
			Provider:   providerName,
			StatusCode: status,
		}
	}
	if status < 200 || status >= 300 {
		return nil, 0, &llm.ProviderError{
			Err:        statusToErr(status),
			Message:    errorMessage(status, body, tokenauth.Sent(ctx)),
			Provider:   providerName,
			StatusCode: status,
		}
	}
	return embeddingsFrom(resp, len(texts))
}

// predictRequest builds the request body for texts.
func (c *client) predictRequest(texts []string) predictRequest {
	req := predictRequest{Instances: make([]predictInstance, len(texts))}
	for i, t := range texts {
		req.Instances[i] = predictInstance{Content: t, TaskType: c.ext.TaskType}
	}
	if c.ext.AutoTruncate != nil || c.ext.OutputDimensionality != 0 {
		req.Parameters = &predictParameters{
			AutoTruncate:         c.ext.AutoTruncate,
			OutputDimensionality: c.ext.OutputDimensionality,
		}
	}
	return req
}

// embeddingsFrom checks that resp holds want non-empty embeddings, and
// returns them with the tokens they used.
func embeddingsFrom(resp predictResponse, want int) ([][]float64, int, error) {
	if len(resp.Predictions) != want {
		return nil, 0, &llm.ProviderError{
			Err:      llm.ErrProviderError,
			Provider: providerName,
			Message:  fmt.Sprintf("expected %d predictions, got %d", want, len(resp.Predictions)),
		}
	}
	vecs := make([][]float64, want)
	tokens := 0
	for i, p := range resp.Predictions {
		if len(p.Embeddings.Values) == 0 {
			return nil, 0, &llm.ProviderError{
				Err:      llm.ErrProviderError,
				Provider: providerName,
				Message:  fmt.Sprintf("missing embedding at index %d", i),
			}
		}
		vecs[i] = p.Embeddings.Values
		tokens += p.Embeddings.Statistics.TokenCount
	}
	return vecs, tokens, nil
}

// errorMessage builds the message for a non-2xx response. Like the
// other providers it never quotes a body it could not parse, and the
// text it does use is scrubbed of the bearer tokens sent for the
// request, given in tokens.
func errorMessage(status int, body []byte, tokens []string) string {
	detail := parseErrorMessage(body)
	if detail = redact.Message(detail, tokens...); detail == "" {
		return fmt.Sprintf("HTTP %d", status)
	}
	return fmt.Sprintf("HTTP %d: %s", status, detail)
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

// parseErrorMessage extracts error.message from a Google API error body.
func parseErrorMessage(body []byte) string {
	var e struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	_ = json.Unmarshal(body, &e) // best effort
	return e.Error.Message
}
