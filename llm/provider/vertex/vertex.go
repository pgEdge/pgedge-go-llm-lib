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
	"net/http"
	"net/url"
	"sync/atomic"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/auth/google"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/tokenauth"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/provider/openai"
)

const providerName = "vertex"

// hostForLocation returns the Vertex AI API host for a location.
func hostForLocation(location string) string {
	if location == "global" {
		return "https://aiplatform.googleapis.com"
	}
	return "https://" + location + "-aiplatform.googleapis.com"
}

func init() {
	llm.RegisterProvider(providerName, New)
}

func invalid(msg string) error {
	return &llm.ProviderError{Err: llm.ErrInvalidRequest, Provider: providerName, Message: msg}
}

// New constructs a Vertex AI client. It is registered with
// llm.RegisterProvider at package init time, so callers normally use
// llm.NewClient("vertex", opts).
func New(opts llm.Options) (llm.Client, error) {
	ext, err := validateOptions(opts)
	if err != nil {
		return nil, err
	}
	opts = opts.WithDefaults()

	host, err := resolveHost(opts, ext)
	if err != nil {
		return nil, err
	}
	src, err := tokenSource(opts)
	if err != nil {
		return nil, err
	}
	// One caching wrapper is shared by the embed path and the inner
	// openai client, so both reuse the same token.
	shared := llm.CachingTokenSource(src)

	projectPath := "/v1/projects/" + url.PathEscape(ext.Project) + "/locations/" + url.PathEscape(ext.Location)
	chat, err := newChat(opts, shared, host+projectPath+"/endpoints/openapi")
	if err != nil {
		return nil, err
	}

	c := &client{
		opts:     opts,
		ext:      *ext,
		src:      shared,
		chat:     chat,
		embedURL: host + projectPath + "/publishers/google/models/",
	}
	c.httpClient = newHTTPClient(opts, tokenauth.Transport(&recordingSource{TokenSource: shared, last: &c.lastToken}))
	return c, nil
}

// validateOptions checks opts and returns the vertex.Extension in it.
func validateOptions(opts llm.Options) (*Extension, error) {
	ext := findExtension(opts.Extensions)
	if ext == nil || ext.Project == "" || ext.Location == "" {
		return nil, invalid("vertex.Extension with Project and Location is required in Options.Extensions")
	}
	if opts.APIKey != "" || opts.APIKeyFile != "" {
		return nil, invalid("Vertex AI takes OAuth tokens only; Options.APIKey and Options.APIKeyFile are not supported")
	}
	return ext, nil
}

// resolveHost returns the API host: Options.BaseURL when set, and
// otherwise the host for the extension's location.
func resolveHost(opts llm.Options, ext *Extension) (string, error) {
	if opts.BaseURL == "" {
		return hostForLocation(ext.Location), nil
	}
	return httpclient.ValidateBaseURL(opts.BaseURL, providerName)
}

// tokenSource returns opts.TokenSource, or Application Default
// Credentials when it is nil.
func tokenSource(opts llm.Options) (llm.TokenSource, error) {
	if opts.TokenSource != nil {
		return opts.TokenSource, nil
	}
	src, err := google.NewTokenSource(context.Background())
	if err != nil {
		return nil, &llm.ProviderError{
			Err:      llm.ErrAuthentication,
			Provider: providerName,
			Message:  "credentials: " + err.Error(),
		}
	}
	return src, nil
}

// newChat builds the inner openai client that serves chat.
func newChat(opts llm.Options, src llm.TokenSource, baseURL string) (llm.Client, error) {
	inner := opts
	inner.BaseURL = baseURL
	inner.APIKey = ""
	inner.TokenSource = src
	// Vertex serves chat/completions only, so openai must never
	// reroute to /v1/responses. A caller's own openai.Extension wins.
	inner.Extensions = append([]llm.ProviderExtension(nil), opts.Extensions...)
	if !hasOpenAIExtension(inner.Extensions) {
		inner.Extensions = append(inner.Extensions, openai.Extension{ResponsesAPI: llm.Bool(false)})
	}
	chat, err := openai.New(inner)
	if err != nil {
		return nil, rewriteError(err)
	}
	return chat, nil
}

// newHTTPClient builds the client for embedding requests, with inner
// as the transport that adds the bearer token.
func newHTTPClient(opts llm.Options, inner func(http.RoundTripper) http.RoundTripper) *http.Client {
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
	return httpclient.New(opts.HTTPClient, opts.CustomHeaders, retryCfg, opts.RequestTimeout, opts.MaxResponseBytes,
		httpclient.WithInnerTransport(inner))
}

func hasOpenAIExtension(exts []llm.ProviderExtension) bool {
	for _, e := range exts {
		if e.ProviderName() == "openai" {
			return true
		}
	}
	return false
}

// findExtension locates a vertex.Extension, by value or pointer.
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

// recordingSource remembers the last token handed out so that error
// messages can be scrubbed of it. It forwards Invalidate.
type recordingSource struct {
	llm.TokenSource
	last *atomic.Value
}

func (r *recordingSource) Token(ctx context.Context) (llm.Token, error) {
	tok, err := r.TokenSource.Token(ctx)
	if err == nil {
		r.last.Store(tok.Value)
	}
	return tok, err
}

func (r *recordingSource) Invalidate(stale string) {
	if inv, ok := r.TokenSource.(interface{ Invalidate(string) }); ok {
		inv.Invalidate(stale)
	}
}
