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
	"time"

	"golang.org/x/oauth2"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/auth/google"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/tokenauth"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/provider/openai"
)

const providerName = "vertex"

// adcFetchTimeout bounds each HTTP request the oauth2 package makes to
// fetch a token for Application Default Credentials, so that a stalled
// fetch frees the shared token cache for the next caller.
const adcFetchTimeout = 30 * time.Second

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
	c.httpClient = newHTTPClient(opts, tokenauth.Transport(shared))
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
// Credentials when it is nil. The oauth2 package makes its token
// requests with the HTTP client it finds in the context given to
// google.NewTokenSource, and that client has a timeout, because the
// oauth2 token sources take no context of their own and so cannot be
// cancelled by the caller.
func tokenSource(opts llm.Options) (llm.TokenSource, error) {
	if opts.TokenSource != nil {
		return opts.TokenSource, nil
	}
	ctx := context.WithValue(context.Background(), oauth2.HTTPClient, &http.Client{Timeout: adcFetchTimeout})
	src, err := google.NewTokenSource(ctx)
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
	inner.Extensions = chatExtensions(opts.Extensions)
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

// chatExtensions returns the extensions for the inner openai client.
// Vertex serves chat/completions only, so openai must never reroute to
// /v1/responses: unless the caller's own openai.Extension sets
// ResponsesAPI, a copy of it (or an empty one) with ResponsesAPI false
// is put first, where openai looks first. The caller's slice and
// extension are not modified.
func chatExtensions(exts []llm.ProviderExtension) []llm.ProviderExtension {
	ext, _ := openAIExtension(exts)
	if ext.ResponsesAPI != nil {
		return append([]llm.ProviderExtension(nil), exts...)
	}
	ext.ResponsesAPI = llm.Bool(false)
	return append([]llm.ProviderExtension{ext}, exts...)
}

// openAIExtension returns the first openai.Extension in exts, by value
// or non-nil pointer, as openai itself finds it.
func openAIExtension(exts []llm.ProviderExtension) (openai.Extension, bool) {
	for _, e := range exts {
		switch v := e.(type) {
		case openai.Extension:
			return v, true
		case *openai.Extension:
			if v != nil {
				return *v, true
			}
		}
	}
	return openai.Extension{}, false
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
