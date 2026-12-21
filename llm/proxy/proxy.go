//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package proxy

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/redact"
)

// Config configures a Proxy.
//
// Providers maps provider names (matching values registered with
// llm.RegisterProvider — typically "anthropic", "openai", "gemini",
// "ollama", "vertex", "sagemaker") to the Options used to construct a
// fresh client per request. Any TokenSource in the Options is wrapped
// in a shared cache by New, so all requests to that provider reuse one
// token until it nears expiry. A provider with no entry here is
// unreachable through the proxy regardless of whether it is registered
// globally.
type Config struct {
	DefaultProvider string
	Providers       map[string]llm.Options

	// Hooks are invoked for telemetry / auth side-effects. They run
	// synchronously in the request goroutine; keep them fast. A panic
	// in any of these hooks aborts the request and is not recovered.
	OnRequest  func(r *http.Request, info RequestInfo)
	OnResponse func(r *http.Request, info ResponseInfo)
	OnError    func(r *http.Request, info ErrorInfo)

	// Authorize is invoked before request parsing on every endpoint.
	// Return a non-nil error to reject the request (default status 401;
	// implement HTTPStatus() int on the error to override). Authorize
	// MAY mutate the request — e.g. attaching context values for
	// downstream hooks.
	//
	// Authorize fires for every endpoint registered under the
	// configured PathPrefix: the provider, model, and health listing
	// endpoints as well as the chat, embed, and rerank endpoints.
	//
	// Authorize runs synchronously in the request goroutine; a panic in
	// the hook aborts the request and is not recovered.
	Authorize func(*http.Request) error

	// TransformRequest, if set, is invoked after the request is parsed and
	// before it is dispatched to the provider. It MAY mutate the request
	// (SystemPrompt, Messages, Tools). Returning a non-nil error rejects the
	// request with status 400, overridable via an HTTPStatus() int method on
	// the error. This is the sanctioned request-rewrite hook; do not mutate
	// via OnRequest.
	//
	// OnRequest (and any telemetry) observes the request AFTER
	// TransformRequest has run: it sees the final dispatched request,
	// including any mutations TransformRequest applied.
	//
	// TransformRequest runs synchronously in the request goroutine; a
	// panic in the hook aborts the request and is not recovered.
	TransformRequest func(r *http.Request, req *llm.ChatRequest) error

	// RequestIDHeader is the header name to read for an incoming
	// request ID and write on outgoing responses. Defaults to
	// "X-Request-ID" when empty. Set to "-" to disable request-ID
	// propagation entirely.
	RequestIDHeader string

	// PathPrefix is the base path under which routes are registered.
	// Defaults to "/v1" when empty. A value of "/" or any string consisting
	// entirely of slashes is also treated as empty and falls back to "/v1".
	// A leading slash is added and a trailing slash trimmed during normalisation.
	PathPrefix string

	// MaxBodyBytes limits the request body size for /chat, /chat/stream,
	// /embed, and /rerank. 0 means unlimited.
	MaxBodyBytes int64
}

// RequestInfo describes an incoming chat request, supplied to OnRequest.
//
// Request is the fully-resolved llm.ChatRequest the proxy is about to
// hand to the provider, with messages, tools, system prompt,
// tool-choice, response format, and stop sequences populated. It is
// nil only when the request failed to parse before this hook fires
// (in which case OnError fires instead). The request reflects any
// mutations applied by TransformRequest: it is the post-transform,
// about-to-be-dispatched request.
//
// Hooks that want to log prompt content, tool definitions, or
// per-request overrides read this field. The pointer is to a value
// owned by the proxy for the lifetime of the request — do not mutate
// it from inside the hook.
type RequestInfo struct {
	Provider  string
	Model     string
	Stream    bool
	RequestID string // Empty if RequestIDHeader was set to "-"
	Request   *llm.ChatRequest
}

// ErrorInfo describes a request that produced an error response,
// supplied to OnError.
type ErrorInfo struct {
	Provider   string // empty if the error occurred before provider resolution
	Model      string // empty if the error occurred before model resolution
	Stream     bool   // true if the error occurred on a streaming endpoint
	StatusCode int
	Err        error
	RequestID  string // Empty if RequestIDHeader was set to "-"

	// Duration is the wall-clock time spent on the upstream provider
	// call when the error occurred during or after that call (measured
	// from just before the provider request to the point of failure).
	// It is zero when the error occurred before any upstream call was
	// made — for example on authorization, request-parse, transform, or
	// client-build failures — because no provider request had started.
	Duration time.Duration
}

// ResponseInfo describes a completed chat response, supplied to OnResponse.
//
// Response is the assembled llm.ChatResponse the proxy returned to
// the client: content blocks, stop reason, and token usage. For
// streaming requests it is built up from the SSE chunks (text deltas
// concatenated, tool-use deltas folded into their start block) using
// the same logic as Stream.Collect, so consumers see one ChatResponse
// shape regardless of whether the underlying call was streaming or
// not. Response is non-nil whenever the upstream call completed,
// even when the stream errored mid-flight (in which case it carries
// the partial response). Read-only — owned by the proxy.
type ResponseInfo struct {
	Provider   string
	Model      string
	Stream     bool
	Usage      llm.TokenUsage
	StatusCode int
	RequestID  string // Empty if RequestIDHeader was set to "-"
	Response   *llm.ChatResponse

	// Duration is the wall-clock time spent on the upstream provider
	// call, measured from just before the provider request to its
	// completion. For streaming responses it covers the full stream,
	// from initiating the call through to the final chunk.
	Duration time.Duration
}

// AuthError indicates an Authorize hook rejected the request. Embed
// the underlying error and an optional HTTP status (defaults to 401).
type AuthError struct {
	Err    error
	Status int
}

func (e *AuthError) Error() string { return e.Err.Error() }
func (e *AuthError) Unwrap() error { return e.Err }

// HTTPStatus returns the HTTP status code the proxy will respond
// with when this error is returned from an Authorize hook. Defaults
// to 401 when Status is unset.
func (e *AuthError) HTTPStatus() int {
	if e.Status == 0 {
		return http.StatusUnauthorized
	}
	return e.Status
}

type contextKey string

const requestIDKey contextKey = "proxy.request-id"

// RequestIDFromContext returns the request ID attached by the proxy
// for this request, or empty string if request-ID propagation is
// disabled.
func RequestIDFromContext(ctx context.Context) string {
	v, _ := ctx.Value(requestIDKey).(string)
	return v
}

// requestIDHeaderName returns the configured header name (defaults
// to X-Request-ID).
func (p *Proxy) requestIDHeaderName() string {
	h := p.cfg.RequestIDHeader
	if h == "" {
		return "X-Request-ID"
	}
	return h
}

// ensureRequestID attaches a request ID to the context (generating
// one if missing) and returns the augmented request and the ID.
// Returns the original request and "" when request-ID propagation
// is disabled (RequestIDHeader == "-").
func (p *Proxy) ensureRequestID(r *http.Request) (*http.Request, string) {
	header := p.cfg.RequestIDHeader
	if header == "-" {
		return r, ""
	}
	if header == "" {
		header = "X-Request-ID"
	}
	id := r.Header.Get(header)
	if id == "" {
		id = randomRequestID()
	}
	ctx := context.WithValue(r.Context(), requestIDKey, id)
	return r.WithContext(ctx), id
}

func randomRequestID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		// Fallback to a less random ID; never panic.
		return fmt.Sprintf("req-%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}

// httpStatusOf returns the HTTP status an error requests via an
// HTTPStatus() int method, or fallback if it does not implement one.
func httpStatusOf(err error, fallback int) int {
	var hs interface{ HTTPStatus() int }
	if errors.As(err, &hs) {
		return hs.HTTPStatus()
	}
	return fallback
}

// authorize runs the Authorize hook (if configured). Returns true
// if the request should proceed, false if it was rejected (writeError
// was called with an appropriate status). The supplied info carries any
// context known at the call site (e.g. the request ID) into the
// ErrorInfo so rejections preserve that context like every other error.
// authorize runs before request parsing, so the provider and model are
// not yet known and must not be set on info by callers.
func (p *Proxy) authorize(w http.ResponseWriter, r *http.Request, info ErrorInfo) bool {
	if p.cfg.Authorize == nil {
		return true
	}
	if err := p.cfg.Authorize(r); err != nil {
		info.StatusCode = httpStatusOf(err, http.StatusUnauthorized)
		info.Err = err
		p.writeError(w, r, info)
		return false
	}
	return true
}

// transform runs the TransformRequest hook (if configured) against the
// already-built llm.ChatRequest, before dispatch to the provider. The
// hook MAY mutate llmReq in place. Returns true if the request should
// proceed, false if it was rejected (writeError was called with status
// 400 by default, overridable via an HTTPStatus() int method on the
// returned error). The supplied info carries the resolved provider,
// model, stream flag, and request ID into the ErrorInfo so transform
// rejections surface the same telemetry as a successful dispatch.
func (p *Proxy) transform(w http.ResponseWriter, r *http.Request, info ErrorInfo, llmReq *llm.ChatRequest) bool {
	if p.cfg.TransformRequest == nil {
		return true
	}
	if err := p.cfg.TransformRequest(r, llmReq); err != nil {
		info.StatusCode = httpStatusOf(err, http.StatusBadRequest)
		info.Err = err
		p.writeError(w, r, info)
		return false
	}
	return true
}

// Proxy serves HTTP requests against the LLM provider abstraction.
// Create one with New and mount p.Handler() on an http.ServeMux.
type Proxy struct {
	cfg Config
}

func encodeJSON(w io.Writer, v any) error {
	return json.NewEncoder(w).Encode(v)
}

// withDefaults returns a copy of c with all defaultable fields resolved.
// It is called by New after the defensive Providers copy so that every
// Proxy stores a fully-normalised Config.
//
// PathPrefix normalisation: strip all leading and trailing slashes; if
// the result is empty (covers "", "/", "///", …) fall back to "v1".
// The final stored value always starts with exactly one slash and has
// no trailing slash, e.g. "/v1" or "/api/llm".
func (c Config) withDefaults() Config {
	trimmed := strings.Trim(c.PathPrefix, "/")
	if trimmed == "" {
		trimmed = "v1"
	}
	c.PathPrefix = "/" + trimmed
	return c
}

// New creates a Proxy from the given Config. Call Handler on the
// result to get the http.Handler that serves (paths assume the default
// Config.PathPrefix of "/v1"; setting PathPrefix changes the base):
//
//	GET  /v1/health                — ping all configured providers
//	GET  /v1/providers             — list configured providers
//	GET  /v1/models                — list model names for a provider
//	POST /v1/chat                  — non-streaming chat completion
//	POST /v1/chat/stream           — streaming chat (SSE)
//	POST /v1/embed                 — text embeddings (single or batch)
//	POST /v1/embed/multimodal      — multimodal embeddings
//	POST /v1/rerank                — rerank documents by relevance
func New(cfg Config) *Proxy {
	providers := make(map[string]llm.Options, len(cfg.Providers))
	for k, v := range cfg.Providers {
		// Wrap each token source once, here, so that every client the
		// proxy constructs per request shares one cache instead of
		// fetching a token for each request. The copy keeps the
		// caller's map untouched.
		v.TokenSource = llm.CachingTokenSource(v.TokenSource)
		providers[k] = v
	}
	cfg.Providers = providers
	return &Proxy{cfg: cfg.withDefaults()}
}

// Handler returns the http.Handler for this proxy.
//
// Routes are registered under p.cfg.PathPrefix (normalised by
// withDefaults; default "/v1"). For example, with the default prefix
// the health endpoint is at GET /v1/health; with PathPrefix "/api/llm"
// it is at GET /api/llm/health.
func (p *Proxy) Handler() http.Handler {
	mux := http.NewServeMux()
	pfx := p.cfg.PathPrefix
	mux.HandleFunc("GET "+pfx+"/health", p.handleHealth)
	mux.HandleFunc("GET "+pfx+"/providers", p.handleProviders)
	mux.HandleFunc("GET "+pfx+"/models", p.handleModels)
	mux.HandleFunc("POST "+pfx+"/chat", p.handleChat)
	mux.HandleFunc("POST "+pfx+"/chat/stream", p.handleChatStream)
	mux.HandleFunc("POST "+pfx+"/embed", p.handleEmbed)
	mux.HandleFunc("POST "+pfx+"/embed/multimodal", p.handleEmbedMultimodal)
	mux.HandleFunc("POST "+pfx+"/rerank", p.handleRerank)
	return mux
}

// writeError writes a JSON error response and invokes OnError if set.
//
// The error text is redacted on its way to the wire. Provider errors
// arrive here already redacted at source, so this is a second layer for
// them; what it catches first-hand is anything generated locally, most
// notably an AuthError, whose message comes from a caller-supplied
// Authorize hook and is a natural place for a client credential to end
// up spliced into a string. OnError still receives the unmodified
// ErrorInfo, since that hook is the operator's own server-side logging
// and is not a trust boundary.
func (p *Proxy) writeError(w http.ResponseWriter, r *http.Request, info ErrorInfo) {
	if p.cfg.OnError != nil {
		p.cfg.OnError(r, info)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(info.StatusCode)
	_ = encodeJSON(w, ErrorResponse{Error: p.redactError(info.Err)})
}

// redactError renders err with every configured provider credential,
// and anything otherwise shaped like a credential, stripped out. A nil
// error yields the empty string.
func (p *Proxy) redactError(err error) string {
	if err == nil {
		return ""
	}
	return redact.Message(err.Error(), p.secrets()...)
}

// secrets returns the API keys of every configured provider, for use
// as redaction inputs. Providers configured without a key contribute
// nothing.
func (p *Proxy) secrets() []string {
	out := make([]string, 0, len(p.cfg.Providers))
	for _, opts := range p.cfg.Providers {
		if opts.APIKey != "" {
			out = append(out, opts.APIKey)
		}
	}
	return out
}
