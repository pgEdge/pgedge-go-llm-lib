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
	"net/http"
	"net/url"
	"sync"
	"time"

	"github.com/aws/aws-sdk-go-v2/config"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/provider/openai"
)

const providerName = "sagemaker"

// hostForRegion returns the SageMaker runtime host for a region.
func hostForRegion(region string) string {
	return "https://runtime.sagemaker." + region + ".amazonaws.com"
}

func init() {
	llm.RegisterProvider(providerName, New)
}

func invalid(msg string) error {
	return &llm.ProviderError{Err: llm.ErrInvalidRequest, Provider: providerName, Message: msg}
}

func credentialsError(err error) error {
	return &llm.ProviderError{
		Err:      llm.ErrAuthentication,
		Provider: providerName,
		Message:  "credentials: " + err.Error(),
	}
}

type client struct {
	httpClient *http.Client
	chat       llm.Client
	src        llm.TokenSource
	opts       llm.Options
	ext        Extension
	region     string
	embedURL   string

	usageMu sync.Mutex
	usage   llm.TokenUsage
}

// New constructs a SageMaker client. It is registered with
// llm.RegisterProvider at package init time, so callers normally use
// llm.NewClient("sagemaker", opts).
func New(opts llm.Options) (llm.Client, error) {
	ext := findExtension(opts.Extensions)
	if ext == nil || ext.Endpoint == "" {
		return nil, invalid("sagemaker.Extension with Endpoint is required in Options.Extensions")
	}
	if opts.APIKey != "" || opts.APIKeyFile != "" {
		return nil, invalid("SageMaker uses AWS credentials; Options.APIKey and Options.APIKeyFile are not supported")
	}
	if opts.TokenSource != nil {
		return nil, invalid(providerName + " does not support TokenSource")
	}
	if (ext.EncodeEmbeddings == nil) != (ext.DecodeEmbeddings == nil) {
		return nil, invalid("EncodeEmbeddings and DecodeEmbeddings must be set together")
	}
	switch ext.EmbeddingFormat {
	case "", FormatOpenAI, FormatTEI:
	default:
		return nil, invalid("unknown EmbeddingFormat " + `"` + ext.EmbeddingFormat + `"` + `; use "openai" or "tei"`)
	}
	opts = opts.WithDefaults()

	creds, region := ext.Credentials, ext.Region
	if creds == nil || region == "" {
		var loadOpts []func(*config.LoadOptions) error
		if region != "" {
			loadOpts = append(loadOpts, config.WithRegion(region))
		}
		cfg, err := config.LoadDefaultConfig(context.Background(), loadOpts...)
		if err != nil {
			return nil, credentialsError(err)
		}
		if creds == nil {
			creds = cfg.Credentials
		}
		region = cfg.Region
	}
	if region == "" {
		return nil, invalid("no AWS region: set sagemaker.Extension.Region, AWS_REGION or a region in the AWS config file")
	}

	host := hostForRegion(region)
	if opts.BaseURL != "" {
		var err error
		host, err = httpclient.ValidateBaseURL(opts.BaseURL, providerName)
		if err != nil {
			return nil, err
		}
	}

	now := time.Now
	// One caching wrapper is shared by Ping and the inner openai client,
	// so both reuse the same bearer token.
	src := llm.CachingTokenSource(llm.TokenSourceFunc(func(ctx context.Context) (llm.Token, error) {
		return newBearerToken(ctx, creds, region, now())
	}))

	endpointPath := "/endpoints/" + url.PathEscape(ext.Endpoint)
	chatPath := endpointPath
	if ext.InferenceComponent != "" {
		chatPath += "/inference-components/" + url.PathEscape(ext.InferenceComponent)
	}

	inner := opts
	inner.BaseURL = host + chatPath + "/openai/v1"
	inner.APIKey = ""
	inner.TokenSource = src
	// SageMaker's OpenAI-compatible route serves chat/completions only,
	// so openai must never reroute to /v1/responses. A caller's own
	// openai.Extension wins.
	inner.Extensions = append([]llm.ProviderExtension(nil), opts.Extensions...)
	if !hasOpenAIExtension(inner.Extensions) {
		inner.Extensions = append(inner.Extensions, openai.Extension{ResponsesAPI: llm.Bool(false)})
	}
	chat, err := openai.New(inner)
	if err != nil {
		return nil, rewriteError(err)
	}

	c := &client{
		opts:     opts,
		ext:      *ext,
		src:      src,
		chat:     chat,
		region:   region,
		embedURL: host + endpointPath + "/invocations",
	}
	retryCfg := httpclient.RetryConfig{
		MaxRetries:        opts.Retry.MaxRetries,
		InitialBackoff:    opts.Retry.InitialBackoff,
		MaxBackoff:        opts.Retry.MaxBackoff,
		Disabled:          opts.Retry.Disabled,
		PerAttemptTimeout: opts.PerAttemptTimeout,
	}
	if opts.OnRetry != nil {
		hook := opts.OnRetry
		retryCfg.OnRetry = func(e httpclient.RetryEvent) {
			hook(llm.RetryEvent{Attempt: e.Attempt, StatusCode: e.StatusCode, Err: e.Err, Wait: e.Wait})
		}
	}
	c.httpClient = httpclient.New(opts.HTTPClient, opts.CustomHeaders, retryCfg, opts.RequestTimeout, opts.MaxResponseBytes,
		httpclient.WithInnerTransport(signingTransport(creds, region, now)))
	return c, nil
}

func hasOpenAIExtension(exts []llm.ProviderExtension) bool {
	for _, e := range exts {
		if e.ProviderName() == "openai" {
			return true
		}
	}
	return false
}

// findExtension locates a sagemaker.Extension, by value or pointer.
func findExtension(exts []llm.ProviderExtension) *Extension {
	for _, e := range exts {
		switch v := e.(type) {
		case Extension:
			return &v
		case *Extension:
			if v != nil {
				return v
			}
		}
	}
	return nil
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

// Ping retrieves the AWS credentials and generates a bearer token, and
// makes no HTTP call.
func (c *client) Ping(ctx context.Context) error {
	if _, err := c.src.Token(ctx); err != nil {
		return credentialsError(err)
	}
	return nil
}

func notSupported(what string) error {
	return &llm.ProviderError{
		Err:      llm.ErrNotSupported,
		Provider: providerName,
		Message:  "SageMaker provider does not support " + what,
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

// ListModelsWithMetadata reports the configured endpoint name alone,
// with no capabilities claimed: the library cannot know what the
// endpoint's container serves.
func (c *client) ListModelsWithMetadata(_ context.Context, opts ...llm.ListModelsOption) ([]llm.ModelInfo, error) {
	cfg := llm.ListModelsConfig{}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return llm.FilterModelInfos([]llm.ModelInfo{{ID: c.ext.Endpoint}}, cfg), nil
}
