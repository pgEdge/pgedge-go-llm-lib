//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

// Package openai implements the OpenAI provider for the LLM client.
package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/redact"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/tokenauth"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/toolresult"
)

const (
	defaultBaseURL = "https://api.openai.com/v1"
	providerName   = "openai"
)

func init() {
	llm.RegisterProvider(providerName, func(opts llm.Options) (llm.Client, error) {
		return New(opts)
	})
}

// client implements llm.Client for OpenAI.
type client struct {
	httpClient *http.Client
	apiKey     string
	lastToken  lastToken
	model      string
	baseURL    string
	opts       llm.Options

	mu              sync.Mutex
	cumulativeUsage llm.TokenUsage

	// learnedMu guards learned, the request adjustments made after
	// OpenAI rejected a parameter or endpoint (see adapt.go).
	learnedMu sync.Mutex
	learned   learned
}

// New creates a new OpenAI client.
func New(opts llm.Options) (llm.Client, error) {
	opts = opts.WithDefaults()

	baseURL := opts.BaseURL
	if baseURL == "" {
		baseURL = defaultBaseURL
	} else {
		var err error
		baseURL, err = httpclient.ValidateBaseURL(baseURL, "openai")
		if err != nil {
			return nil, err
		}
	}

	if opts.TokenSource != nil && opts.APIKey != "" {
		return nil, &llm.ProviderError{
			Err:      llm.ErrInvalidRequest,
			Provider: providerName,
			Message:  "set either APIKey or TokenSource, not both",
		}
	}

	retryCfg := httpclient.RetryConfig{
		MaxRetries:     opts.Retry.MaxRetries,
		InitialBackoff: opts.Retry.InitialBackoff,
		MaxBackoff:     opts.Retry.MaxBackoff,
		Disabled:       opts.Retry.Disabled,

		PerAttemptTimeout: opts.PerAttemptTimeout,
	}
	if opts.OnRetry != nil {
		hook := opts.OnRetry
		retryCfg.OnRetry = func(e httpclient.RetryEvent) {
			hook(llm.RetryEvent{
				Attempt:    e.Attempt,
				StatusCode: e.StatusCode,
				Err:        e.Err,
				Wait:       e.Wait,
			})
		}
	}
	c := &client{
		apiKey:  opts.APIKey,
		model:   opts.Model,
		baseURL: baseURL,
		opts:    opts,
	}
	var clientOpts []httpclient.Option
	if opts.TokenSource != nil {
		// Wrap the source in the shared cache; the wrapper is
		// idempotent, so a source already cached by the proxy is
		// reused as it stands. The recording wrapper remembers the
		// last token sent so that mapError can redact it.
		src := &recordingSource{
			TokenSource: llm.CachingTokenSource(opts.TokenSource),
			last:        &c.lastToken,
		}
		clientOpts = append(clientOpts, httpclient.WithInnerTransport(tokenauth.Transport(src)))
	}
	c.httpClient = httpclient.New(opts.HTTPClient, opts.CustomHeaders, retryCfg, opts.RequestTimeout, opts.MaxResponseBytes, clientOpts...)
	return c, nil
}

// recordingSource notes the value of each token it hands out, so that
// error messages can be scrubbed of it. It forwards Invalidate to the
// wrapped source so that a 401 still clears the cache.
type recordingSource struct {
	llm.TokenSource
	last *lastToken
}

// lastToken holds the most recent bearer token sent upstream.
type lastToken struct {
	mu    sync.Mutex
	value string
}

func (l *lastToken) set(v string) {
	l.mu.Lock()
	l.value = v
	l.mu.Unlock()
}

func (l *lastToken) get() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.value
}

// Token implements llm.TokenSource.
func (r *recordingSource) Token(ctx context.Context) (llm.Token, error) {
	tok, err := r.TokenSource.Token(ctx)
	if err == nil {
		r.last.set(tok.Value)
	}
	return tok, err
}

// Invalidate forwards to the wrapped source when it supports it.
func (r *recordingSource) Invalidate(stale string) {
	if inv, ok := r.TokenSource.(interface{ Invalidate(string) }); ok {
		inv.Invalidate(stale)
	}
}

// sendErr converts a credential failure into an authentication error;
// any other error is returned unchanged.
func sendErr(err error) error {
	if pe, ok := tokenauth.ProviderError(err, providerName); ok {
		return pe
	}
	return err
}

func (c *client) Provider() string { return providerName }
func (c *client) Model() string    { return c.model }

func (c *client) Usage() llm.TokenUsage {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cumulativeUsage
}

func (c *client) addUsage(u llm.TokenUsage) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.cumulativeUsage.Add(u)
}

// Ping calls ListModels as a lightweight liveness probe. Returns
// nil if the provider responds, or the underlying error otherwise.
func (c *client) Ping(ctx context.Context) error {
	_, err := c.ListModels(ctx)
	return err
}

// ResetUsage zeroes the cumulative usage counter.
func (c *client) ResetUsage() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.cumulativeUsage = llm.TokenUsage{}
}

func (c *client) headers() map[string]string {
	h := map[string]string{
		"Content-Type": "application/json",
	}
	if c.apiKey != "" && c.opts.TokenSource == nil {
		h["Authorization"] = "Bearer " + c.apiKey
	}
	return h
}

// rejectDocumentBlocks returns ErrNotSupported if any message in the
// request carries a document content block. OpenAI's Chat Completions
// API does not accept document inputs (PDF and similar) inline; the
// caller must either pre-extract the text or use a provider that
// natively supports document blocks (Anthropic, Gemini).
func rejectDocumentBlocks(req llm.ChatRequest) error {
	for _, m := range req.Messages {
		for _, b := range m.Content {
			if b.Type == llm.BlockDocument {
				return &llm.ProviderError{
					Err:      llm.ErrNotSupported,
					Message:  "OpenAI Chat Completions does not support document content blocks; pre-extract text or use a provider with native document support (Anthropic, Gemini)",
					Provider: providerName,
				}
			}
		}
	}
	return nil
}

// ---------- Chat ----------

// openaiChatRequest is the request body for /chat/completions.
type openaiChatRequest struct {
	Model               string                `json:"model"`
	Messages            []openaiMessage       `json:"messages"`
	MaxTokens           *int                  `json:"max_tokens,omitempty"`
	MaxCompletionTokens *int                  `json:"max_completion_tokens,omitempty"`
	Temperature         *float64              `json:"temperature,omitempty"`
	Tools               []openaiTool          `json:"tools,omitempty"`
	ToolChoice          any                   `json:"tool_choice,omitempty"`
	Stop                []string              `json:"stop,omitempty"`
	Stream              bool                  `json:"stream,omitempty"`
	StreamOptions       *streamOptions        `json:"stream_options,omitempty"`
	ResponseFormat      *openaiResponseFormat `json:"response_format,omitempty"`
	ReasoningEffort     llm.ReasoningEffort   `json:"reasoning_effort,omitempty"`
}

type openaiResponseFormat struct {
	Type       string                  `json:"type"`
	JSONSchema *openaiJSONSchemaConfig `json:"json_schema,omitempty"`
}

type openaiJSONSchemaConfig struct {
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	Strict bool            `json:"strict,omitempty"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type openaiMessage struct {
	Role       string           `json:"role"`
	Content    any              `json:"content"`
	ToolCalls  []openaiToolCall `json:"tool_calls,omitempty"`
	ToolCallID string           `json:"tool_call_id,omitempty"`
}

// openaiContentPart is one element of OpenAI's array-form content
// (used for messages mixing text + images). Text-only messages use
// the legacy "content": "string" form for compatibility.
type openaiContentPart struct {
	Type     string             `json:"type"`
	Text     string             `json:"text,omitempty"`
	ImageURL *openaiImageURLRef `json:"image_url,omitempty"`
}

type openaiImageURLRef struct {
	URL string `json:"url"`
}

type openaiToolCall struct {
	ID       string             `json:"id"`
	Type     string             `json:"type"`
	Function openaiToolFunction `json:"function"`
}

type openaiToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type openaiTool struct {
	Type     string        `json:"type"`
	Function openaiToolDef `json:"function"`
}

type openaiToolDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

// openaiChatResponse is the response from /chat/completions.
type openaiChatResponse struct {
	Choices []openaiChoice `json:"choices"`
	Usage   openaiUsage    `json:"usage"`
}

type openaiChoice struct {
	Message      openaiRespMessage `json:"message"`
	FinishReason string            `json:"finish_reason"`
}

type openaiRespMessage struct {
	Role      string           `json:"role"`
	Content   *string          `json:"content"`
	ToolCalls []openaiToolCall `json:"tool_calls,omitempty"`
}

type openaiUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

func (c *client) Chat(ctx context.Context, req llm.ChatRequest) (*llm.ChatResponse, error) {
	if err := c.checkReasoningEffort(req); err != nil {
		return nil, err
	}
	extra := c.extraBody(req)
	if err := checkExtraBody(extra); err != nil {
		return nil, err
	}
	return sendWithAdjustments(c, extra, func(responses, omitEffort bool) (*llm.ChatResponse, *rejection, error) {
		if responses {
			return c.chatResponses(ctx, req, extra, omitEffort)
		}
		return c.chatCompletions(ctx, req, extra, omitEffort)
	})
}

// chatCompletions sends one request to /chat/completions, without
// reasoning effort if omitEffort is set. A non-2xx response is returned
// as a rejection for Chat to classify.
func (c *client) chatCompletions(ctx context.Context, req llm.ChatRequest, extra map[string]any, omitEffort bool) (*llm.ChatResponse, *rejection, error) {
	if err := rejectDocumentBlocks(req); err != nil {
		return nil, nil, err
	}
	oaiReq := c.buildChatRequest(req, false, omitEffort)
	wire, err := withExtraBody(oaiReq, extra)
	if err != nil {
		return nil, nil, err
	}

	var oaiResp openaiChatResponse
	status, body, err := httpclient.DoJSON(ctx, c.httpClient, http.MethodPost,
		c.baseURL+"/chat/completions", c.headers(), wire, &oaiResp)
	if err != nil && status == 0 {
		return nil, nil, sendErr(err)
	}
	if status < 200 || status >= 300 {
		return nil, oaiReq.rejection(status, body), nil
	}
	if err != nil {
		return nil, nil, c.decodeError(status, err)
	}

	resp := c.parseChatResponse(&oaiResp)
	c.addUsage(resp.Usage)
	return resp, nil, nil
}

// rejection describes a non-2xx response to this request.
func (r openaiChatRequest) rejection(status int, body []byte) *rejection {
	return &rejection{
		status:      status,
		body:        body,
		maxTokens:   r.MaxTokens != nil,
		temperature: r.Temperature != nil,
		tools:       len(r.Tools) > 0,
		effort:      r.ReasoningEffort,
	}
}

func (c *client) buildChatRequest(req llm.ChatRequest, stream, omitEffort bool) openaiChatRequest {
	adjust := c.learnedFlags()
	oaiReq := openaiChatRequest{
		Model:    c.model,
		Messages: c.convertMessages(req),
		Stream:   stream,
	}

	if stream {
		oaiReq.StreamOptions = &streamOptions{IncludeUsage: true}
	}

	// Determine max tokens: per-request → client default → omit.
	var maxTokens *int
	if req.MaxTokens != nil {
		maxTokens = req.MaxTokens
	} else {
		maxTokens = c.opts.MaxTokens
	}
	if maxTokens != nil {
		if adjust.maxCompletionTokens {
			oaiReq.MaxCompletionTokens = maxTokens
		} else {
			oaiReq.MaxTokens = maxTokens
		}
	}

	// Reasoning effort: per-request → client default → omit, with a
	// level the model has rejected replaced or omitted (see
	// reasoningEffort). OpenAI accepts every llm.ReasoningEffort value
	// by name.
	oaiReq.ReasoningEffort = c.reasoningEffort(req, omitEffort)

	// Temperature: per-request → client default → omit (use provider
	// default), and omitted once the model has rejected it alongside
	// this kind of reasoning effort.
	if c.omitTemperature(oaiReq.ReasoningEffort) {
		oaiReq.Temperature = nil
	} else if req.Temperature != nil {
		oaiReq.Temperature = req.Temperature
	} else {
		oaiReq.Temperature = c.opts.Temperature
	}

	// Tools.
	if len(req.Tools) > 0 {
		useCompact := req.UseCompactDescriptions(c.baseURL)
		oaiReq.Tools = make([]openaiTool, len(req.Tools))
		for i, t := range req.Tools {
			oaiReq.Tools[i] = openaiTool{
				Type: "function",
				Function: openaiToolDef{
					Name:        t.Name,
					Description: llm.EffectiveToolDescription(t, useCompact),
					Parameters:  t.InputSchema,
				},
			}
		}
	}

	// ToolChoice: map the normalised ToolChoice onto OpenAI's wire format.
	// OpenAI accepts "auto", "none", "required", or
	// {type:"function", function:{name:...}} for a specific function.
	if req.ToolChoice != nil {
		switch req.ToolChoice.Mode {
		case llm.ToolChoiceAuto:
			oaiReq.ToolChoice = "auto"
		case llm.ToolChoiceNone:
			oaiReq.ToolChoice = "none"
		case llm.ToolChoiceRequired:
			oaiReq.ToolChoice = "required"
		case llm.ToolChoiceSpecific:
			oaiReq.ToolChoice = map[string]any{
				"type":     "function",
				"function": map[string]any{"name": req.ToolChoice.Name},
			}
		}
	}

	// ResponseFormat: OpenAI supports native JSON mode and structured outputs.
	if req.ResponseFormat != nil {
		switch req.ResponseFormat.Type {
		case llm.ResponseFormatJSON:
			oaiReq.ResponseFormat = &openaiResponseFormat{Type: "json_object"}
		case llm.ResponseFormatJSONSchema:
			oaiReq.ResponseFormat = &openaiResponseFormat{
				Type: "json_schema",
				JSONSchema: &openaiJSONSchemaConfig{
					Name:   "response",
					Schema: req.ResponseFormat.JSONSchema,
					Strict: true,
				},
			}
		}
	}

	// StopSequences: passed directly as the stop array.
	if len(req.StopSequences) > 0 {
		oaiReq.Stop = req.StopSequences
	}

	return oaiReq
}

func (c *client) convertMessages(req llm.ChatRequest) []openaiMessage {
	var msgs []openaiMessage

	// System prompt: per-request only (no client-level default).
	if req.SystemPrompt != "" {
		msgs = append(msgs, openaiMessage{
			Role:    "system",
			Content: req.SystemPrompt,
		})
	}

	for _, m := range req.Messages {
		msgs = append(msgs, convertMessage(m)...)
	}
	return msgs
}

// convertMessage maps an llm.Message to one or more openaiMessage
// values. A single tool-result Message can produce multiple OpenAI
// messages (one per BlockToolResult), since OpenAI's wire format
// requires one role:"tool" message per tool_call_id.
func convertMessage(m llm.Message) []openaiMessage {
	switch m.Role {
	case llm.RoleAssistant:
		return []openaiMessage{convertAssistantMessage(m)}
	case llm.RoleTool:
		return convertToolMessage(m)
	case llm.RoleUser:
		results, rest, ok := splitUserToolResults(m)
		if !ok {
			return []openaiMessage{convertUserMessage(m)}
		}
		out := convertToolMessage(results)
		if len(rest.Content) > 0 {
			out = append(out, convertUserMessage(rest))
		}
		return out
	default:
		// system
		return []openaiMessage{convertUserMessage(m)}
	}
}

// splitUserToolResults separates the BlockToolResult blocks of a user
// message, which is how Anthropic carries tool results, from the rest
// of its content. OpenAI only accepts tool results as role:"tool"
// messages (or function_call_output items), so without this split the
// results were dropped and the API rejected the next turn because the
// earlier tool calls had no matching results.
//
// The tool results keep their relative order and are emitted before
// the remaining content: OpenAI requires them to follow the assistant
// message that made the calls directly, and Anthropic likewise
// requires tool_result blocks to lead a user message, so this keeps
// the conversation's meaning. ok is false when the message holds no
// tool results, in which case it should be converted unchanged.
func splitUserToolResults(m llm.Message) (results, rest llm.Message, ok bool) {
	results = llm.Message{Role: llm.RoleTool}
	rest = llm.Message{Role: m.Role}
	for _, b := range m.Content {
		if b.Type == llm.BlockToolResult {
			results.Content = append(results.Content, b)
		} else {
			rest.Content = append(rest.Content, b)
		}
	}
	return results, rest, len(results.Content) > 0
}

// convertUserMessage emits a user/system message. Text-only content
// uses the legacy "content": "string" wire form for compatibility;
// mixed text+image content uses OpenAI's array-of-parts form.
func convertUserMessage(m llm.Message) openaiMessage {
	msg := openaiMessage{Role: string(m.Role)}

	hasImage := false
	for _, b := range m.Content {
		if b.Type == llm.BlockImage {
			hasImage = true
			break
		}
	}

	if !hasImage {
		// Text-only: concatenate into a single string for the
		// legacy wire form (`"content": "..."`).
		var sb strings.Builder
		for _, b := range m.Content {
			if b.Type == llm.BlockText {
				sb.WriteString(b.Text)
			}
		}
		msg.Content = sb.String()
		return msg
	}

	// Mixed text + image: emit array-of-parts form.
	var parts []openaiContentPart
	for _, b := range m.Content {
		switch b.Type {
		case llm.BlockText:
			parts = append(parts, openaiContentPart{Type: "text", Text: b.Text})
		case llm.BlockImage:
			if b.Image == nil {
				continue
			}
			url := b.Image.URL
			if url == "" && len(b.Image.Data) > 0 {
				// Build a data URL: data:<media_type>;base64,<b64>.
				mediaType := b.Image.MediaType
				if mediaType == "" {
					mediaType = "application/octet-stream"
				}
				url = "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString(b.Image.Data)
			}
			if url == "" {
				continue
			}
			parts = append(parts, openaiContentPart{
				Type:     "image_url",
				ImageURL: &openaiImageURLRef{URL: url},
			})
		}
	}
	msg.Content = parts
	return msg
}

// convertAssistantMessage builds an assistant message from typed
// content. Text blocks are concatenated into Content; tool-use blocks
// become tool_calls. A nil Content with non-empty ToolCalls is the
// expected shape for assistant messages that ONLY make tool calls.
func convertAssistantMessage(m llm.Message) openaiMessage {
	msg := openaiMessage{Role: "assistant"}

	var textParts []string
	var toolCalls []openaiToolCall

	for _, b := range m.Content {
		switch b.Type {
		case llm.BlockText:
			textParts = append(textParts, b.Text)
		case llm.BlockToolUse:
			if b.ToolUse != nil {
				toolCalls = append(toolCalls, openaiToolCall{
					ID:   b.ToolUse.ID,
					Type: "function",
					Function: openaiToolFunction{
						Name:      b.ToolUse.Name,
						Arguments: string(b.ToolUse.Input),
					},
				})
			}
		}
	}

	if len(textParts) > 0 {
		msg.Content = strings.Join(textParts, "")
	}
	if len(toolCalls) > 0 {
		msg.ToolCalls = toolCalls
	}
	return msg
}

// convertToolMessage emits one role:"tool" OpenAI message per
// BlockToolResult in the input message. The tool message has no field
// marking a failure, so a result with IsError set is sent as
// {"error": "<text>"} (see toolresult.Content).
func convertToolMessage(m llm.Message) []openaiMessage {
	out := make([]openaiMessage, 0, len(m.Content))
	for _, b := range m.Content {
		if b.Type != llm.BlockToolResult {
			continue
		}
		out = append(out, openaiMessage{
			Role:       "tool",
			Content:    toolresult.Content(b.Text, b.IsError),
			ToolCallID: b.ToolUseID,
		})
	}
	return out
}

func (c *client) parseChatResponse(oaiResp *openaiChatResponse) *llm.ChatResponse {
	resp := &llm.ChatResponse{
		Usage: llm.TokenUsage{
			PromptTokens:     oaiResp.Usage.PromptTokens,
			CompletionTokens: oaiResp.Usage.CompletionTokens,
			TotalTokens:      oaiResp.Usage.TotalTokens,
		},
	}

	if len(oaiResp.Choices) == 0 {
		return resp
	}

	choice := oaiResp.Choices[0]
	resp.StopReason = normalizeStopReason(choice.FinishReason)

	// Build content blocks.
	if choice.Message.Content != nil && *choice.Message.Content != "" {
		resp.Content = append(resp.Content, llm.ContentBlock{
			Type: llm.BlockText,
			Text: *choice.Message.Content,
		})
	}

	for _, tc := range choice.Message.ToolCalls {
		resp.Content = append(resp.Content, llm.ContentBlock{
			Type: llm.BlockToolUse,
			ToolUse: &llm.ToolUse{
				ID:    tc.ID,
				Name:  tc.Function.Name,
				Input: json.RawMessage(tc.Function.Arguments),
			},
		})
	}

	return resp
}

func normalizeStopReason(reason string) llm.StopReason {
	switch reason {
	case "stop":
		return llm.StopReasonEndTurn
	case "length":
		return llm.StopReasonMaxTokens
	case "tool_calls", "function_call":
		return llm.StopReasonToolUse
	case "content_filter":
		return llm.StopReasonContentFilter
	default:
		return llm.StopReasonEndTurn
	}
}

// ---------- ChatStream ----------

// streamDelta is a partial representation of the streaming response.
type streamChunkResponse struct {
	Choices []streamChoice `json:"choices"`
	Usage   *openaiUsage   `json:"usage,omitempty"`
}

type streamChoice struct {
	Delta        streamDelta `json:"delta"`
	FinishReason *string     `json:"finish_reason"`
}

type streamDelta struct {
	Role      string                `json:"role,omitempty"`
	Content   *string               `json:"content,omitempty"`
	ToolCalls []streamDeltaToolCall `json:"tool_calls,omitempty"`
}

type streamDeltaToolCall struct {
	Index    int                  `json:"index"`
	ID       string               `json:"id,omitempty"`
	Type     string               `json:"type,omitempty"`
	Function *streamDeltaFunction `json:"function,omitempty"`
}

type streamDeltaFunction struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

func (c *client) ChatStream(ctx context.Context, req llm.ChatRequest) (*llm.Stream, error) {
	if err := c.checkReasoningEffort(req); err != nil {
		return nil, err
	}
	extra := c.extraBody(req)
	if err := checkExtraBody(extra); err != nil {
		return nil, err
	}
	return sendWithAdjustments(c, extra, func(responses, omitEffort bool) (*llm.Stream, *rejection, error) {
		if responses {
			return c.chatStreamResponses(ctx, req, extra, omitEffort)
		}
		return c.chatStreamCompletions(ctx, req, extra, omitEffort)
	})
}

// chatStreamCompletions sends one streaming request to
// /chat/completions, without reasoning effort if omitEffort is set. A
// non-2xx response arrives before the stream starts and is returned as
// a rejection for ChatStream to classify.
func (c *client) chatStreamCompletions(ctx context.Context, req llm.ChatRequest, extra map[string]any, omitEffort bool) (*llm.Stream, *rejection, error) {
	if err := rejectDocumentBlocks(req); err != nil {
		return nil, nil, err
	}
	oaiReq := c.buildChatRequest(req, true, omitEffort)
	wire, err := withExtraBody(oaiReq, extra)
	if err != nil {
		return nil, nil, err
	}

	resp, err := httpclient.DoSSERequest(ctx, c.httpClient, http.MethodPost,
		c.baseURL+"/chat/completions", c.headers(), wire)
	if err != nil {
		return nil, nil, sendErr(err)
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		defer resp.Body.Close()
		return nil, oaiReq.rejection(resp.StatusCode, httpclient.ReadErrorBody(resp.Body)), nil
	}

	chunks := make(chan llm.StreamChunk, 64)
	errCh := make(chan error, 1)

	go func() {
		defer resp.Body.Close()
		defer close(chunks)
		defer close(errCh)

		scanner := httpclient.NewSSEScanner(resp.Body)

		// Track tool calls being built across deltas.
		type toolCallState struct {
			id   string
			name string
			args strings.Builder
		}
		toolCalls := make(map[int]*toolCallState)
		var lastUsage *openaiUsage

		for scanner.Scan() {
			data := scanner.Data()
			if data == "[DONE]" {
				break
			}

			var chunk streamChunkResponse
			if err := json.Unmarshal([]byte(data), &chunk); err != nil {
				errCh <- fmt.Errorf("decode stream chunk: %w", err)
				return
			}

			if chunk.Usage != nil {
				lastUsage = chunk.Usage
			}

			if len(chunk.Choices) == 0 {
				continue
			}

			delta := chunk.Choices[0].Delta

			// Text content.
			if delta.Content != nil && *delta.Content != "" {
				chunks <- llm.StreamChunk{
					Type: llm.ChunkText,
					Text: *delta.Content,
				}
			}

			// Tool calls.
			for _, tc := range delta.ToolCalls {
				state, exists := toolCalls[tc.Index]
				if !exists {
					state = &toolCallState{}
					toolCalls[tc.Index] = state
				}

				if tc.ID != "" {
					state.id = tc.ID
				}
				if tc.Function != nil && tc.Function.Name != "" {
					state.name = tc.Function.Name
					// Emit tool_use_start.
					chunks <- llm.StreamChunk{
						Type: llm.ChunkToolUseStart,
						ToolUse: &llm.ToolUse{
							ID:   state.id,
							Name: state.name,
						},
					}
				}
				if tc.Function != nil && tc.Function.Arguments != "" {
					state.args.WriteString(tc.Function.Arguments)
					chunks <- llm.StreamChunk{
						Type:    llm.ChunkToolUseDelta,
						Partial: tc.Function.Arguments,
					}
				}
			}

			// Finish reason.
			if chunk.Choices[0].FinishReason != nil && *chunk.Choices[0].FinishReason != "" {
				usage := &llm.TokenUsage{}
				if lastUsage != nil {
					usage.PromptTokens = lastUsage.PromptTokens
					usage.CompletionTokens = lastUsage.CompletionTokens
					usage.TotalTokens = lastUsage.TotalTokens
					// Only accumulate cumulative usage when the provider
					// reported real counts; never accumulate zero-token
					// "phantom" usage from streams without usage data.
					c.addUsage(*usage)
				}
				chunks <- llm.StreamChunk{
					Type:  llm.ChunkDone,
					Usage: usage,
				}
			}
		}

		if err := scanner.Err(); err != nil {
			errCh <- fmt.Errorf("read stream: %w", err)
		}
	}()

	return &llm.Stream{
		Chunks: chunks,
		Err:    errCh,
	}, nil, nil
}

// ---------- Embed ----------

type openaiEmbedRequest struct {
	Model      string `json:"model"`
	Input      any    `json:"input"`
	Dimensions int    `json:"dimensions,omitempty"`
}

type openaiEmbedResponse struct {
	Data  []openaiEmbedData `json:"data"`
	Usage openaiUsage       `json:"usage"`
}

type openaiEmbedData struct {
	Embedding []float64 `json:"embedding"`
	Index     int       `json:"index"`
}

func (c *client) Embed(ctx context.Context, text string) ([]float64, error) {
	reqBody := openaiEmbedRequest{
		Model: c.model,
		Input: text,
	}
	if ext := findExtension(c.opts.Extensions); ext != nil {
		reqBody.Dimensions = ext.EmbeddingDimensions
	}

	var resp openaiEmbedResponse
	status, body, err := httpclient.DoJSON(ctx, c.httpClient, http.MethodPost,
		c.baseURL+"/embeddings", c.headers(), reqBody, &resp)
	if err != nil && status == 0 {
		return nil, sendErr(err)
	}
	if status < 200 || status >= 300 {
		return nil, c.mapError(status, body)
	}
	if err != nil {
		return nil, c.decodeError(status, err)
	}

	if len(resp.Data) == 0 {
		return nil, &llm.ProviderError{
			Err:      llm.ErrProviderError,
			Message:  "no embedding data returned",
			Provider: providerName,
		}
	}
	// Embeddings have no completion tokens; only prompt/total apply.
	c.addUsage(llm.TokenUsage{
		PromptTokens: resp.Usage.PromptTokens,
		TotalTokens:  resp.Usage.TotalTokens,
	})
	return resp.Data[0].Embedding, nil
}

func (c *client) EmbedBatch(ctx context.Context, texts []string) ([][]float64, error) {
	reqBody := openaiEmbedRequest{
		Model: c.model,
		Input: texts,
	}
	if ext := findExtension(c.opts.Extensions); ext != nil {
		reqBody.Dimensions = ext.EmbeddingDimensions
	}

	var resp openaiEmbedResponse
	status, body, err := httpclient.DoJSON(ctx, c.httpClient, http.MethodPost,
		c.baseURL+"/embeddings", c.headers(), reqBody, &resp)
	if err != nil && status == 0 {
		return nil, sendErr(err)
	}
	if status < 200 || status >= 300 {
		return nil, c.mapError(status, body)
	}
	if err != nil {
		return nil, c.decodeError(status, err)
	}

	// Sort by index to maintain order.
	result := make([][]float64, len(texts))
	for _, d := range resp.Data {
		if d.Index < len(result) {
			result[d.Index] = d.Embedding
		}
	}
	// Embeddings have no completion tokens; only prompt/total apply.
	c.addUsage(llm.TokenUsage{
		PromptTokens: resp.Usage.PromptTokens,
		TotalTokens:  resp.Usage.TotalTokens,
	})
	return result, nil
}

// ---------- Rerank ----------

func (c *client) Rerank(_ context.Context, _ llm.RerankRequest) (*llm.RerankResponse, error) {
	return nil, &llm.ProviderError{
		Err:      llm.ErrNotSupported,
		Message:  "OpenAI does not support reranking",
		Provider: "openai",
	}
}

// ---------- EmbedMultimodal ----------

func (c *client) EmbedMultimodal(_ context.Context, _ llm.MultimodalEmbedRequest) ([][]float64, error) {
	return nil, &llm.ProviderError{
		Err:      llm.ErrNotSupported,
		Message:  "OpenAI does not support multimodal embeddings",
		Provider: "openai",
	}
}

// ---------- ListModels ----------

type openaiModelsResponse struct {
	Data []openaiModelData `json:"data"`
}

type openaiModelData struct {
	ID string `json:"id"`
}

// openaiEmbeddingDimensions maps known OpenAI embedding model IDs to their
// native (default) vector dimensions. Models not listed here have unknown
// dimensions and are left at 0 in ModelInfo.Dimensions.
var openaiEmbeddingDimensions = map[string]int{
	"text-embedding-3-small": 1536,
	"text-embedding-3-large": 3072,
	"text-embedding-ada-002": 1536,
}

// filterPrefixes lists model ID prefixes for non-chat models.
var filterPrefixes = []string{
	"text-embedding",
	"embedding",
	"tts",
	"whisper",
	"dall-e",
	"davinci",
	"babbage",
	"text-moderation",
	"text-search",
	"text-similarity",
	"code-search",
}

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

func shouldFilterModel(id string) bool {
	lower := strings.ToLower(id)
	for _, prefix := range filterPrefixes {
		if strings.HasPrefix(lower, prefix) {
			return true
		}
	}
	return false
}

// ---------- ListModelsWithMetadata ----------

var openaiModelCapabilities = map[string][]llm.ModelCapability{
	"gpt-4o":          {llm.ModelCapabilityChat, llm.ModelCapabilityTools, llm.ModelCapabilityVision, llm.ModelCapabilityJSONMode, llm.ModelCapabilityStreaming},
	"gpt-4o-mini":     {llm.ModelCapabilityChat, llm.ModelCapabilityTools, llm.ModelCapabilityVision, llm.ModelCapabilityJSONMode, llm.ModelCapabilityStreaming},
	"gpt-4-turbo":     {llm.ModelCapabilityChat, llm.ModelCapabilityTools, llm.ModelCapabilityVision, llm.ModelCapabilityJSONMode, llm.ModelCapabilityStreaming},
	"gpt-4":           {llm.ModelCapabilityChat, llm.ModelCapabilityTools, llm.ModelCapabilityJSONMode, llm.ModelCapabilityStreaming},
	"gpt-3.5-turbo":   {llm.ModelCapabilityChat, llm.ModelCapabilityTools, llm.ModelCapabilityJSONMode, llm.ModelCapabilityStreaming},
	"o1":              {llm.ModelCapabilityChat, llm.ModelCapabilityStreaming},
	"text-embedding-": {llm.ModelCapabilityEmbeddings},
	"gpt-6-luna":      {llm.ModelCapabilityChat, llm.ModelCapabilityStreaming, llm.ModelCapabilityDecisions},
}

func (c *client) ListModelsWithMetadata(ctx context.Context, opts ...llm.ListModelsOption) ([]llm.ModelInfo, error) {
	var resp openaiModelsResponse
	status, body, err := httpclient.DoJSON(ctx, c.httpClient, http.MethodGet,
		c.baseURL+"/models", c.headers(), nil, &resp)
	if err != nil && status == 0 {
		return nil, sendErr(err)
	}
	if status < 200 || status >= 300 {
		return nil, c.mapError(status, body)
	}
	if err != nil {
		return nil, c.decodeError(status, err)
	}

	cfg := llm.ListModelsConfig{}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}

	wantEmbeddings := false
	for _, cap := range cfg.Capabilities {
		if cap == llm.ModelCapabilityEmbeddings {
			wantEmbeddings = true
			break
		}
	}

	var infos []llm.ModelInfo
	for _, m := range resp.Data {
		caps := lookupOpenAICapabilities(m.ID)
		isEmbedding := openaiEmbeddingModel(m.ID)
		if isEmbedding {
			// Embedding models are only included when the caller explicitly
			// requests ModelCapabilityEmbeddings; they are excluded from the
			// default (chat-focused) model list.
			if wantEmbeddings {
				infos = append(infos, llm.ModelInfo{
					ID:           m.ID,
					Capabilities: caps,
					Dimensions:   openaiEmbeddingDimensions[m.ID],
				})
			}
		} else if !shouldFilterModel(m.ID) {
			infos = append(infos, llm.ModelInfo{ID: m.ID, Capabilities: caps})
		}
	}

	return llm.FilterModelInfos(infos, cfg), nil
}

// openaiEmbeddingModel reports whether id identifies an OpenAI
// text-embedding model.
func openaiEmbeddingModel(id string) bool {
	return strings.HasPrefix(id, "text-embedding-") ||
		id == "text-embedding-ada-002"
}

func lookupOpenAICapabilities(modelID string) []llm.ModelCapability {
	// Use longest-prefix matching to ensure "gpt-4o-mini" takes priority
	// over the shorter "gpt-4o" entry when both could match.
	bestLen := -1
	var bestCaps []llm.ModelCapability
	for prefix, caps := range openaiModelCapabilities {
		if strings.HasPrefix(modelID, prefix) && len(prefix) > bestLen {
			bestLen = len(prefix)
			bestCaps = caps
		}
	}
	if bestLen >= 0 {
		return bestCaps
	}
	return []llm.ModelCapability{llm.ModelCapabilityChat, llm.ModelCapabilityStreaming}
}

// ---------- Error mapping ----------

type openaiErrorResponse struct {
	Error struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Param   string `json:"param"`
		Code    string `json:"code"`
	} `json:"error"`
}

// decodeError reports a successful response whose body did not decode,
// which would otherwise reach the caller as an empty result.
func (c *client) decodeError(status int, err error) error {
	return &llm.ProviderError{
		Err:        llm.ErrProviderError,
		StatusCode: status,
		Message:    "response could not be decoded: " + err.Error(),
		Provider:   providerName,
	}
}

// mapError converts a non-2xx response into a *llm.ProviderError.
//
// The provider's own message is redacted before it is stored, because
// OpenAI quotes a partially masked form of the submitted key back in
// the message on an authentication failure, and callers routinely
// surface Error() to untrusted readers. The unredacted text is never
// retained.
func (c *client) mapError(status int, body []byte) error {
	var errResp openaiErrorResponse
	_ = json.Unmarshal(body, &errResp) // best-effort; fall back to status-based message below

	msg := redact.Message(errResp.Error.Message, c.apiKey, c.lastToken.get())
	if msg == "" {
		msg = fmt.Sprintf("HTTP %d", status)
	}

	var sentinel error
	switch {
	case status == 401 || status == 403:
		sentinel = llm.ErrAuthentication
	case status == 429:
		sentinel = llm.ErrRateLimit
	case status == 400 || status == 422:
		sentinel = llm.ErrInvalidRequest
	case status == 404:
		sentinel = llm.ErrNotFound
	default:
		sentinel = llm.ErrProviderError
	}

	return &llm.ProviderError{
		Err:        sentinel,
		StatusCode: status,
		Message:    msg,
		Provider:   providerName,
	}
}
