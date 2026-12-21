# Changelog

All notable changes to pgEdge Go LLM Library will be
documented in this file.

The format is based on
[Keep a Changelog](https://keepachangelog.com/), and this
project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `Options.TokenSource`, with `llm.Token`, `llm.TokenSourceFunc` and `llm.CachingTokenSource`, for services whose credentials expire. The `openai` and `vertex` providers accept it and fetch a fresh bearer token for every request attempt; the other providers reject it with an error. The HTTP proxy keeps one cached token per configured provider
- `llm/auth/azure`, which supplies Microsoft Entra ID tokens so the `openai` provider can reach Azure OpenAI and AI Foundry through `BaseURL`. Azure API-key use has not been verified against a live resource
- `llm/auth/google`, which supplies Google Application Default Credentials tokens, or adapts an existing `oauth2.TokenSource`
- The `vertex` provider for Google Vertex AI: chat and streaming through the OpenAI-compatible endpoint, and embeddings with `gemini-embedding-001`, `gemini-embedding-2`, `text-embedding-005` and `text-multilingual-embedding-002`
- The `sagemaker` provider for Amazon SageMaker real-time endpoints: chat and streaming through the OpenAI-compatible route, and embeddings in the `openai` and `tei` formats or a custom one. Its chat bearer token has not been verified against a live endpoint

## [1.0.1] - 2026-12-02

### Fixed
- OpenAI chat requests with tools no longer fail on models that accept function tools on Chat Completions only at reasoning effort `none`, such as `gpt-6-luna`. OpenAI rejects them with a 400 naming `reasoning_effort` even when the request set no effort, and the client returned that error to the caller; it now moves to `/v1/responses`, where the model takes tools at any effort, and keeps later requests there, unless `openai.Extension{ResponsesAPI}` pins the endpoint

## [1.0.0] - 2026-11-10

This is the first stable release: the library is now a supported pgEdge product, and its public API follows Semantic Versioning from here on, so a breaking change will come only with a new major version. It includes the credential-redaction fix first released in 0.2.0 for advisory [GHSA-8835-xmqj-354h](https://github.com/pgEdge/pgedge-go-llm-lib/security/advisories/GHSA-8835-xmqj-354h), where provider error messages could relay a fragment of the configured API key to callers; anyone still on a release older than 0.2.0 should upgrade.

### Added
- `ErrNotFound`, a sentinel for an HTTP 404 from the upstream API, which every provider now returns in place of `ErrProviderError`. A 404 almost always means configuration rather than a fault: a model that does not exist, has been retired or is not available to the key, a model that Ollama has not pulled, or a base URL with the wrong path. Until now it was indistinguishable from a provider outage, so a caller had no way to tell an operator to fix their settings rather than retry

### Changed
- **Behaviour change:** callers matching on `ErrProviderError` for a 404 should match on `ErrNotFound` instead. `ProviderError.StatusCode` is unchanged

## [0.6.0] - 2026-10-27

### Added
- `ReasoningEffort` on `llm.ChatRequest`, with a client default on `llm.Options`, sets how much the model reasons before it answers, using one of `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` ([#54](https://github.com/pgEdge/pgedge-go-llm-lib/issues/54)). OpenAI sends it as `reasoning_effort` on Chat Completions and `reasoning.effort` on the Responses API, Anthropic as adaptive thinking with `output_config.effort` (which Claude Opus 4.7 and later and the Claude 5 models need in place of extended thinking with a budget), and Gemini as `thinkingConfig.thinkingLevel`; other providers leave it out. Unset, requests are unchanged, an unknown value fails with `ErrInvalidRequest` before sending on the providers that send the setting, and a level a model rejects is dropped, remembered and logged at Debug level, in the same way as a rejected temperature; OpenAI sends the nearest level towards `medium` in its place, once per call, and drops the effort for that call only, without remembering it, when a rejection that names it only in the message came with tools. Anthropic leaves out a temperature other than 1 alongside adaptive thinking, which it does not allow, and OpenAI remembers a rejected temperature only alongside the kind of reasoning effort it came with, so a temperature refused at `high` is still sent at `none`
- `PromptCaching` on `llm.ChatRequest`, with a client default on `llm.Options`, set to `llm.PromptCachingAuto` caches the conversation prefix on Anthropic by sending the top-level `cache_control: {type: "ephemeral"}`, so the history an agent loop resends on every step is read from the cache rather than billed at the full input rate ([#55](https://github.com/pgEdge/pgedge-go-llm-lib/issues/55)). The tool and system markers still apply, the automatic marker is left out when the request's blocks already use Anthropic's four breakpoints, and an endpoint that rejects it has it dropped and remembered (when block markers are also present, only once a resend without it succeeds). It is off by default, and OpenAI and Gemini, which cache automatically, are unchanged
- `ExtraBody` on `openai.Extension`, with a client default on `llm.Options`, adds fields the library does not model to the JSON body of OpenAI `Chat` and `ChatStream` requests on both `/v1/chat/completions` and `/v1/responses`, such as an OpenAI-compatible gateway's `providerOptions` ([#53](https://github.com/pgEdge/pgedge-go-llm-lib/issues/53)). The request's map is merged over the client's key by key, an extra field replaces one of the same name that the library builds (`reasoning_effort` and `reasoning` included), an error naming an extra field is returned without the client adjusting and resending the request, and a `stream` field fails with `ErrInvalidRequest`, since `Chat` and `ChatStream` choose streaming

### Security
- The minimum supported Go version is now 1.26.10, raised from 1.25.0, because earlier Go releases still trust eight compromised eMudhra intermediate CAs (CVE-2026-111943); 1.26.10 and 1.27.3 add them to the `crypto/x509` denylist, and older Go lines get no fix
- Response bodies are now capped, and redirects refused, so a misbehaving or hostile endpoint can no longer exhaust the caller's memory or receive a request meant for the provider ([#47](https://github.com/pgEdge/pgedge-go-llm-lib/issues/47)). A response body, or a whole stream, longer than `Options.MaxResponseBytes` (256 MiB by default) fails with an error rather than being read in full; previously an endless response grew the heap until the request timeout fired. Redirects are no longer followed, because following a 307 or 308 resent the prompt to the redirect target, together with the Anthropic and Gemini API keys, which travel in custom headers that Go does not strip on a cross-host redirect

### Changed
- **Behaviour change:** a redirect from a provider endpoint now fails the request with an error instead of being followed, so a base URL that relies on one (an `http://` URL redirecting to `https://`, say) needs correcting. A caller who needs redirects can supply an `HTTPClient` with its own `CheckRedirect`, which the library keeps

### Fixed
- **Behaviour change:** the OpenAI and Ollama providers now tell the model when a tool failed, rather than dropping `IsError` and sending the result as though the call had succeeded, which could leave the model retrying the same failing call ([#62](https://github.com/pgEdge/pgedge-go-llm-lib/issues/62)). Neither API has a field for a failed tool result, so a result with `IsError` set is sent as `{"error": "<text>"}` on Chat Completions, on the Responses API and on Ollama, matching the `error` key the Gemini provider already uses, with `tool execution failed; no error message was provided` in place of empty text. Successful results are unchanged
- **Behaviour change:** the Anthropic provider now keeps thinking and redacted-thinking blocks on the response and sends them back unchanged on the next request, so a tool-calling conversation with thinking on no longer breaks on the turn that carries the tool result ([#60](https://github.com/pgEdge/pgedge-go-llm-lib/issues/60)). Anthropic requires the blocks that preceded a tool call to come back in that turn, and with extended thinking (`anthropic.WithExtendedThinking`) requires the assistant turn to start with one, but both `Chat` and `ChatStream` dropped them. They arrive as the new `llm.BlockThinking` and `llm.BlockRedactedThinking` content blocks, carrying an `llm.Thinking` value with the reasoning `Text`, the opaque `Signature` or the redacted `Data`, ahead of the text or tool call they led to, so code that reads `resp.Content[0]` by position may now find a thinking block there. Streams emit them as `llm.ChunkThinkingStart` and `llm.ChunkThinkingDelta` chunks, which `Stream.Collect`, the proxy's SSE bridge and the new `llm.ThinkingAccumulator` assemble into blocks. Callers that use `Chat`, or `Stream.Collect` on a stream, need change nothing so long as they keep assistant messages intact when appending a tool result, but a caller that assembles stream chunks itself needs `llm.ThinkingAccumulator` to keep the blocks. If Anthropic rejects a replayed block's signature because the conversation ahead of it changed, the provider removes every thinking block from that request's history and resends it once, as Anthropic documents, and a rejection of replayed blocks is never taken to mean the model refuses the thinking type. The OpenAI, Gemini and Ollama providers leave thinking blocks out of their requests
- **Source-compatibility note:** `llm.ContentBlock` and `llm.StreamChunk` each gain a `Thinking` field, so an unkeyed composite literal of either no longer compiles; keyed literals, reading and marshalling are unaffected
- **Behaviour change:** the OpenAI provider no longer drops `tool_result` blocks sent in a `RoleUser` message, the Anthropic convention, which made OpenAI reject the next turn with a 400 because the earlier tool calls had no matching results ([#52](https://github.com/pgEdge/pgedge-go-llm-lib/issues/52)). Each such block is now sent as a `role: "tool"` message on Chat Completions, or a `function_call_output` item on the Responses API, in the original order, followed by a user message holding the rest of that message's content, if any
- The OpenAI provider now sends the `output` key on a Responses API `function_call_output` item when the tool result is empty, rather than omitting it, since the API requires it
- A successful response whose body could not be read in full, for example because the connection dropped part way through, is now reported as an error; the OpenAI, Anthropic, Gemini and Ollama providers previously returned an empty response with no error. Error responses outside the streaming paths are now read up to 64 KiB
- A successful response whose body is not valid JSON, such as a truncated reply or an HTML page served with a 200, is now reported as `ErrProviderError` ("response could not be decoded") by the OpenAI, Anthropic, Gemini and Ollama providers, rather than returned as an empty chat response, embedding or model list with no error ([#50](https://github.com/pgEdge/pgedge-go-llm-lib/issues/50)). The OpenAI `Decide` error now includes the decoding error as well

## [0.5.0] - 2026-10-14

### Added
- `Client.Decide`, a provider-neutral method for decision models, which answer a set of questions about one input with probabilities rather than free text ([#44](https://github.com/pgEdge/pgedge-go-llm-lib/issues/44)). A `llm.DecisionRequest` carries the input text, optional images and one or more `llm.DecisionQuestion` values, each of which is a yes/no question (`llm.DecisionYesNo`), a choice between 2 and 255 options (`llm.DecisionChoice`) or a score on an ordered scale of at least two levels (`llm.DecisionScore`), and the `llm.DecisionResponse` returns one `llm.DecisionAnswer` per question in request order, holding the probability of yes, the selected option, or the probability-weighted level index, together with the probability of every option in the order the request gave them. `DecisionRequest.Validate` rejects a malformed request with `ErrInvalidRequest` before any network call, `DecisionResponse.Answer` finds an answer by question name, and `llm.ModelCapabilityDecisions` lets `WithCapabilities` list the models that support the method. The names are deliberately neutral, since TypeSafe calls a yes/no question a 'noul' and OpenAI calls it a 'predicate'. Providers without decision models return `ErrNotSupported`, and the method is not exposed through the HTTP proxy
- A `typesafe` provider for TypeSafe's Jev decision models (`jev-latest` by default, and `jev-preview`), registered by `llm/all` and by importing `llm/provider/typesafe`, and reading its key from `Options.APIKey`, `Options.APIKeyFile` or `TYPESAFE_API_KEY`. It implements `Decide`, `ListModels`, `ListModelsWithMetadata` and `Ping`, and every other request method returns `ErrNotSupported`. It accepts text only, so a request with images returns `ErrNotSupported`, it rejects a score question of more than 10 levels with `ErrInvalidRequest`, and it reports a malformed response, such as a missing answer or a choice outside the request's options, as `ErrProviderError` whilst still counting the tokens used. A missing or out-of-range probability, score, confidence or option probability is treated the same way rather than read as zero, and a cancelled or expired context returns the context's own error, as it does on the OpenAI provider. The model descriptions the API returns are not included in the model list, because `llm.ModelInfo` has no field for them
- Decisions support in the OpenAI provider, through the Decisions API in public beta. `Decide` uses `gpt-6-luna` unless `DecisionRequest.Model` names another model, and ignores `Options.Model` because that names a chat or embedding model on an OpenAI client. It accepts images as a URL or inline data, reports a question the model declined to answer with `DecisionAnswer.Refused` set rather than as an error, maps HTTP 422 to `ErrInvalidRequest`, and treats a duplicate answer, a choice outside the request's options, a missing or out-of-range probability, score, confidence or option probability, or an answer of the wrong kind as `ErrProviderError`. `gpt-6-luna` is listed with the chat, streaming and decisions capabilities

### Changed
- **Behaviour change:** the OpenAI provider now maps HTTP 422 to `ErrInvalidRequest` rather than `ErrProviderError` for every method, not just `Decide`, since the error mapping is shared, so `Chat`, `ChatStream`, `Embed`, `EmbedBatch` and `ListModels` callers matching on `ErrProviderError` for a 422 should match on `ErrInvalidRequest` instead

**Source-compatibility note:** `Decide` is a new method on the `llm.Client` interface, so code that implements `Client` itself, such as test fakes and wrapping clients, must add a `Decide` method to keep compiling. Returning a `*llm.ProviderError` that wraps `llm.ErrNotSupported` is sufficient

## [0.4.0] - 2026-09-25

### Fixed
- Chat requests no longer fail on models that reject a parameter the library sends ([#42](https://github.com/pgEdge/pgedge-go-llm-lib/issues/42)). Sonnet 5 and the other Claude models that accept only adaptive thinking refuse a non-default `temperature` with a 400, whilst OpenAI's gpt-6 models refuse `max_tokens` and were never routed to the Responses API, because the OpenAI provider chose both the token parameter and the endpoint from a list of model name prefixes (`o1`, `o3`, `gpt-5`) that every new model generation outgrew. That list is gone: the providers now send the request in its standard form and, when the API returns an error naming a parameter the request carried, adjust it, resend it and apply the same adjustment to every later request from that client, so each costs one extra round trip per client rather than a failure. A request is sent at most three times, so an adjustment that reveals another (moving to `/v1/responses` and then dropping `temperature`, say) still succeeds. The Anthropic provider omits a rejected `temperature`; the OpenAI provider sends `max_completion_tokens` in place of a rejected `max_tokens`, omits a rejected `temperature` on either endpoint, and moves to `/v1/responses` when Chat Completions reports that the model is only available there. A `temperature` rejected alongside extended thinking is dropped for that request alone, since thinking is set per request and may be the cause rather than the model. Errors that do not name a rejected parameter, such as a temperature outside the permitted range, still reach the caller unchanged

### Changed
- **Behaviour change:** OpenAI clients for `o1`, `o3` and `gpt-5` models now start on Chat Completions rather than the Responses API, since most of them accept both, and move only when the API says they must. A caller relying on the Responses API for them should set `openai.Extension{ResponsesAPI: llm.Bool(true)}`, which still takes precedence, as does `llm.Bool(false)`, which now also stops the automatic move

### Added
- `llm.Options.Logger`, an optional `*slog.Logger`. When set, the providers record each request adjustment described above at Debug level, naming the provider, model, parameter and action taken; when nil, the default, the library stays silent

## [0.3.1] - 2026-08-17

### Fixed
- `ListModels` and `ListModelsWithMetadata` no longer offer Gemini models that cannot hold a text conversation. Google's `models.list` reports text-to-speech, image generation, music and agent models alongside the conversational ones, and every one of them advertises `generateContent`, which was the only thing the provider filtered on, whilst the response carries no field describing multi-turn support at all. A caller building a model picker from the list therefore presented 36 models where 20 were usable, and a reader who chose one of the other 16 got a failure that reads like a misconfiguration rather than the wrong kind of model: a text-to-speech model refuses the request with `The requested combination of response modalities (TEXT) is not supported by the model ... accepts the following combination of response modalities: * AUDIO`, whilst the agent and research models refuse it with `This model only supports Interactions API`, and `gemini-3.1-flash-tts-preview` manages nothing more helpful than `Request contains an invalid argument`. The families are now excluded by name, as the OpenAI provider has always excluded `tts`, `whisper` and `dall-e`, matching the prefixes `lyria-`, `nano-banana`, `antigravity-` and `deep-research-` and the tokens `-tts` and `-image` anywhere in the identifier, since Gemini qualifies a model's purpose after the generation rather than before it and so needs both forms. Matching on names is unsatisfying and will need occasional maintenance, but no alternative exists: `streamGenerateContent` appears for no model whatsoever, and `createCachedContent`, which does correlate with the conversational models, would wrongly exclude `gemini-omni-flash-preview` and both Gemma models. Deliberately still offered are three families that were suspected and then tested: the robotics models (`gemini-robotics-er-1.6-preview`, `gemini-robotics-er-2-preview`) and the Gemma models both answer an ordinary text prompt, and the computer-use models were never confirmed either way, on the grounds that a model which turns out to be unusable is a smaller problem than one wrongly hidden. There is no opt-out, matching the OpenAI provider's unconditional exclusion; a caller who wants a text-to-speech or image model is not using this library's chat path to reach it. Embedding models are unaffected and continue to be excluded from the default list and available through `WithCapabilities(ModelCapabilityEmbeddings)`

## [0.3.0] - 2026-08-11

### Fixed
- Gemini tool-calling conversations no longer fail on the second turn. Google's current models are thinking models, and they attach an opaque `thoughtSignature` to the part carrying each function call so that they can resume their own reasoning once the tool's result comes back; that value has to be echoed to them verbatim, on the same part, whenever the call is replayed as conversation history, and a Gemini 3 series model refuses the entire request with a 400 rather than merely degrading if it is missing. The provider read neither the signature out of the response nor anything back into the request, so every conversation died the moment a tool result was sent, with `Function call is missing a thought_signature in functionCall parts`. Since almost any useful question needs at least one round of calling a tool and then answering from the result, this made Gemini unusable for tool calling on any key whose available models are current, which is now the ordinary case for a new account rather than an edge case. `llm.ToolUse` gains an opaque `Signature` field, populated by the Gemini provider from both the unary and the streaming response paths and sent back on the function-call part when a tool-use block is converted for a request, and carried across the tool-use accumulators in `Stream.Collect` and the proxy's SSE bridge, which rebuild the block field by field and would otherwise have dropped it. Callers need change nothing so long as they keep assistant messages intact when appending a tool result, which the documented loop already does. Where a response holds parallel function calls only the first part carries a signature, so an empty value on the rest is expected and is not sent, and providers with no such concept leave the field empty
- The Gemini provider now signals tool failures to the model, so a tool that returns an error no longer sends the caller's agentic loop into a retry loop that only ends when it hits its iteration cap. `buildFunctionResponse` built Gemini's `functionResponse` from the tool result's name and text alone and never read `ContentBlock.IsError`, so an errored result arrived looking exactly like a successful one, typically as `{"result": "<error text>"}`, leaving the model with no reason not to reissue the same call; the Anthropic provider has always propagated the flag, which is why the same tools behaved correctly there. A result flagged `IsError` is now reported under an `error` key rather than `result`. Google documents `functionResponse.response` as a free-form JSON object with no protocol-level field for failures, so this is a convention rather than a specification requirement, but it is the one the ecosystem has settled on and it makes the failure legible to the model. The existing parsing behaviour is preserved, so an error whose text is a JSON object is nested under `error` with its structure intact rather than being flattened to a string, and an error carrying no text at all is sent as an explicit placeholder message, since an empty payload would be indistinguishable from a successful call that returned nothing. The success path is byte-for-byte unchanged
- `Chat()` now reports `StopReasonToolUse` for a Gemini response that calls a tool, rather than the generic `StopReasonEndTurn`. Gemini reports `finishReason: "STOP"` for an ordinary function call exactly as it does for a plain text turn, and `parseChatResponse` mapped that straight through with no override, so a caller branching on `response.StopReason == llm.StopReasonToolUse` — the pattern the other three providers all support directly — silently skipped tool execution and saw what looked like an empty, ordinary end of turn. The override is gated strictly on the raw `"STOP"` finish reason rather than on the already-normalised `StopReasonEndTurn`, since Gemini has genuine, documented finish reasons for a tool call gone wrong (`MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`) that also fall through `normalizeStopReason`'s default case to that same generic value; gating on the normalised value would have promoted those to `tool_use` too and encouraged a caller to execute a call Gemini had already flagged as broken. `ChatStream` is unaffected: it never set a stop reason on its chunks in the first place, so existing streaming consumers already infer tool use from content themselves

### Changed
- **Source-compatibility note:** the new `Signature` field on `llm.ToolUse` is a fourth field on an exported struct, so an unkeyed composite literal such as `llm.ToolUse{"id", "name", input}` no longer compiles; a keyed literal of the form `llm.ToolUse{ID: "id", Name: "name", Input: input}` is the migration, and is what the documentation and this library's own call sites have always used. Reading the struct, marshalling it, and every keyed literal are unaffected, and the addition is behaviour-preserving for providers that do not populate the field
- The minimum supported Go version is now 1.25.0, lowered from 1.26.1. The `go` directive in a library's `go.mod` is a floor imposed on everyone who imports it rather than a statement about what the library itself links, so requiring the newest release excluded consumers pinned to the previous major in exchange for nothing: no language feature newer than 1.20 is used anywhere here, and there are no module requirements to drag the floor upwards. 1.25 is also the oldest release still receiving upstream security fixes, so every supported Go now works, and consumers already on a newer toolchain are unaffected because the directive sets a minimum rather than a maximum. CI builds and tests at 1.25.x alongside 1.26.x, since the directive constrains language features but not standard library APIs, and a floor that is never built at is advertised rather than guaranteed

## [0.2.0] - 2026-08-06

### Security
- Both entries below are covered by advisory [GHSA-8835-xmqj-354h](https://github.com/pgEdge/pgedge-go-llm-lib/security/advisories/GHSA-8835-xmqj-354h), which carries the current identifiers, including a CVE once one is assigned.
- Provider error messages no longer relay credentials to the caller. Every provider previously lifted the upstream API's own `error.message` string verbatim into `ProviderError.Message`, and the Voyage provider formatted the entire raw response body into it. Providers characteristically quote a partially masked form of the submitted key in that message on an authentication failure, so a service returning `err.Error()` to an HTTP client leaked a fragment of the operator's configured API key. All five providers now redact the configured key, any identifiable fragment of it, and anything matching a known credential format (the OpenAI, Anthropic, Google, and Voyage key prefixes, an `Authorization` value, and labelled values such as `api_key=`) before the message is stored, replacing each with `[REDACTED]`. The Voyage provider parses the error body rather than quoting it, and degrades to the status code alone when the body cannot be parsed. The unredacted text is never retained, and there is no option to disable redaction
- The proxy redacts error text on its way to the wire, covering the JSON error responses written by `writeError`, the server-sent `event: error` payloads, and the per-provider strings in the `GET /v1/health` response. This is a second layer for provider errors, which are already redacted at source, and the first line of defence for errors generated locally, most notably an `AuthError` whose message comes from a caller-supplied `Authorize` hook. The `OnError` hook continues to receive the unmodified `ErrorInfo`, since it is in-process server-side logging rather than a trust boundary

### Changed
- **Behaviour change:** `Options.WithDefaults()` no longer fills an unset `Temperature` with `0.7`. Previously this made it impossible for a caller to omit `temperature` from the wire: some models (e.g. newer Claude models) reject the field outright with `400: 'temperature' is deprecated for this model`. An unset `Temperature` (on both `Options` and `ChatRequest`) is now genuinely omitted, so a caller who relied on the implicit default will find requests going out without a temperature at all, and should expect the provider's own default to apply instead. An explicitly-set value (including `0`) is unaffected, and setting `Temperature` explicitly restores the previous behaviour exactly

### Fixed
- The Gemini provider no longer emits a content part that serialises to `{}`, which Gemini rejects outright with `400: GenerateContentRequest.contents[N].parts[M].data: required oneof field 'data' must have one initialised field`. `geminiPart.Text` is tagged `omitempty`, so a part carrying only an empty string marshals to an empty object; two places on the request path constructed exactly that. `convertMessage` appended a part for every text block without checking whether the text was empty, so an empty text block arriving from any source (another provider's replayed history, history compaction producing an empty assistant turn, or a client bug) failed the whole request; empty text blocks are now skipped. The `len(parts) == 0` fallback deliberately emitted `geminiPart{Text: ""}` as a supposedly safe placeholder, but `[{}]` is rejected just as firmly as an omitted `parts` array, so a message whose content was entirely unrepresentable (an empty `Content` slice, an image or document with neither a URL nor inline data, or a nil `ToolUse`) guaranteed a 400; such a message is now dropped, since it carries no information. Should every message be dropped, `convertMessages` returns a `ProviderError` wrapping `ErrInvalidRequest` rather than sending an empty `contents` array, so the caller gets a clear client-side error instead of an opaque upstream one
- `Client.Usage()` now accumulates embedding token usage for the OpenAI, Gemini, and Ollama providers. Previously only Voyage tracked embedding usage; the other three parsed the embedding vectors but discarded the provider's token counts, so a caller reading `Usage()` after `Embed`/`EmbedBatch` under-reported by the full embedding cost. The embed response types now capture the provider's usage payload (`usage.{prompt_tokens,total_tokens}` for OpenAI, `usageMetadata.promptTokenCount` for Gemini, and `prompt_eval_count` for Ollama) and feed it into the cumulative counter. Embeddings carry no completion tokens, so only `PromptTokens`/`TotalTokens` are populated
- The Ollama provider now honours `Temperature`. `buildChatRequest` never read `req.Temperature` or the client-level `Options.Temperature` at all, so a caller's value was silently dropped regardless of whether it was set, with no error to signal it had no effect — unlike a feature the provider genuinely lacks (Voyage's `Chat`, or a document block here), which returns `ErrNotSupported` instead. It now follows the same per-request → client-default → omit precedence as the other four providers, sent as `options.temperature` on the wire
- A request whose body is large enough to exceed OS socket buffers (e.g. a large `EmbedBatch` call), sent to a peer that never reads it, no longer leaves its connection open indefinitely after the caller's context expires. Context cancellation alone does not reliably interrupt a body write blocked at the OS level; the underlying connection is now force-closed in that case, for both the overall request context and `PerAttemptTimeout`

## [0.1.1] - 2026-07-16

### Added
- `ResponseInfo.Duration` and `ErrorInfo.Duration`: the wall-clock time spent on the upstream provider call, populated on the proxy `OnResponse` and `OnError` hook payloads so consumers can record how long a provider request took without instrumenting it themselves. The chat and streaming-chat handlers set it on both the success `ResponseInfo` and the upstream-call `ErrorInfo` (streaming covers the full stream to completion); the embed, rerank, and multimodal-embed handlers set it on their upstream-call `ErrorInfo`. Errors raised before any upstream call (authorization, request parsing, transform, client construction) leave `Duration` at zero. Both fields are additive on server-side hook structs that consumers only read, so this is backward compatible with 0.1.0

## [0.1.0] - 2026-06-12

### Added
- `Options.PerAttemptTimeout`: an optional per-attempt wall-clock cap that makes a slow individual attempt retryable, instead of letting it consume the whole `RequestTimeout` budget with no room to retry. Derived from the request context so it never cancels the caller's context, and detached on success so it does not interrupt a streaming response body
- `anthropic.WithSystemCaching` helper that marks the system prompt as a cacheable prefix on Anthropic requests
- Voyage AI as a fifth supported provider (embeddings, multimodal embeddings, reranking)
- `Client.Rerank` method for reordering documents by query relevance
- `Client.EmbedMultimodal` method for multimodal (text + images) embeddings
- `WithCapabilities` option on `ListModels` / `ListModelsWithMetadata` to filter models by capability
- New `ModelCapability` constants: `ModelCapabilityReranking`, `ModelCapabilityMultimodalEmbeddings`
- Proxy HTTP routes: `POST /v1/embed`, `POST /v1/embed/multimodal`, `POST /v1/rerank`
- `?capability=` query parameter on `GET /v1/models` (repeatable; AND semantics)
- OpenAI provider auto-routes `o1`, `o3`, and `gpt-5` model families to `/v1/responses` (transparently translating the request/response wire shape); `openai.Extension.ResponsesAPI` overrides the auto-detection
- `llm.Bool` helper for setting `*bool` option fields
- `proxy.Config.TransformRequest`: a hook invoked after a chat request is parsed and before it is dispatched, permitted to mutate `SystemPrompt`, `Messages`, and `Tools`. Returning an error rejects the request (default 400, overridable via an `HTTPStatus() int` method). It is the sanctioned request-rewrite point; `OnRequest` observes the post-transform request
- `proxy.Config.PathPrefix`: configurable base path for the gateway routes (defaults to `/v1`)
- `proxy.Config.MaxBodyBytes`: optional request-body size limit for `/chat`, `/chat/stream`, `/embed`, and `/rerank` (0 means unlimited)
- `ProviderInfo.DisplayName`: a human-readable provider label surfaced by `GET /v1/providers`, with sensible defaults and a raw-name fallback
- `ModelInfo.Dimensions`: embedding vector dimension, populated where statically known (OpenAI and Voyage embedding models)
- `TokenUsage.CacheSavingsPercent`: derived percentage of input tokens served from the prompt cache
- `Tool.CompactDescription` and `ChatRequest.ToolDescriptions` (`ToolDescriptionMode`): an optional shorter tool description plus a selection policy (explicit `full`/`compact`, or an `auto` policy that uses the compact form for local/loopback endpoints). Exposed on the proxy via the `tool_descriptions` request field
- `Options.APIKeyFile`: resolve the API key from a file path at client construction (used only when `APIKey` is empty)
- `llm/vec` package: pure embedding-vector helpers (`Float64ToFloat32`, `Normalize`, `Resize`, and `Float32ToFloat16` for pgvector `halfvec` storage)
- Unified `Client` interface for interacting with multiple
  LLM providers through a single API.
- Anthropic provider with chat completions, streaming, tool
  calling, and prompt caching support.
- OpenAI provider with chat completions, streaming,
  embeddings, and tool calling support.
- Gemini provider with chat completions, streaming,
  embeddings, and tool calling support.
- Ollama provider with chat completions, streaming,
  embeddings, and text-based tool calling support.
- `NewClient` factory function with automatic provider
  registration via `init()` functions.
- Convenience `llm/all` package that imports all built-in
  providers.
- `ChatRequest` and `ChatResponse` types with unified message
  format across providers.
- `Stream` and `StreamChunk` types for real-time streaming
  responses via server-sent events.
- `Stream.Recv` for ergonomic chunk iteration and `Stream.Collect`
  for assembling a full `*ChatResponse` from a stream.
- `Embed` and `EmbedBatch` methods for text embedding
  generation.
- `ListModels` and `ListModelsWithMetadata` methods for
  retrieving available models with capability metadata.
- `Ping` method for lightweight provider connectivity checks.
- `Provider`, `Model`, `Usage`, and `ResetUsage` accessors
  on the `Client` interface.
- `Tool` and `ToolUse` types for function calling workflows.
- `ToolChoice` field on `ChatRequest` with auto, none,
  required, and specific modes for controlling tool selection.
- `ResponseFormat` field on `ChatRequest` for free-form JSON
  and JSON-schema constrained output.
- `StopSequences` field on `ChatRequest` to terminate
  generation on matching strings.
- `BlockText`, `BlockImage`, `BlockDocument`, `BlockToolUse`,
  and `BlockToolResult` content block types for unified message
  content.
- Multimodal image input via `ImageBlock` (inline base64) and
  `ImageURLBlock` (URL reference).
- Document content blocks (`BlockDocument`, `DocumentContent`,
  `DocumentBlock`, `DocumentURLBlock`) for passing PDFs and other
  document formats directly to the model without Go-side text
  extraction. Anthropic and Gemini support documents natively;
  OpenAI and Ollama reject document blocks with
  `llm.ErrNotSupported`. The Anthropic provider auto-enables the
  PDF beta header.
- Convenience constructors `UserText`, `AssistantText`,
  `SystemText`, `ToolResultMessage`, `UserBlocks`,
  `AssistantBlocks`, `TextBlock`, and `ToolResultBlock`.
- `CacheControl` type for Anthropic prompt caching on content
  blocks; `anthropic.WithToolCaching` helper for tool caching.
- `anthropic.WithExtendedThinking` helper that enables
  Anthropic extended-thinking mode with a configurable token
  budget.
- `ProviderExtension` interface and generic `FindExtension[T]`
  helper for forward-compatible provider-specific options.
- `TokenUsage` type with cumulative tracking across requests
  and Anthropic cache-token fields
  (`CacheCreationInputTokens`, `CacheReadInputTokens`).
- `ProviderError` wrapper with sentinel errors
  (`ErrNotSupported`, `ErrAuthentication`, `ErrRateLimit`,
  `ErrInvalidRequest`, `ErrProviderError`) for structured
  error handling.
- Production-grade retry with exponential back-off, capped
  backoff, `Retry-After` honouring, and configurable
  `RetryConfig`. Retries fire on network errors, 429,
  500/502/503/504, and Anthropic 529.
- `OnRetry` observability hook fired before each retry sleep,
  with attempt number, status code, error, and wait duration.
- `RequestTimeout` option for per-attempt wall-clock cap and
  `HTTPClient` injection for mTLS, OpenTelemetry round-trippers,
  and corporate proxies.
- Custom HTTP header injection via `Options.CustomHeaders`.
- Configurable base URL override via `Options.BaseURL`, with
  validation at client construction.
- Per-request overrides for system prompt, temperature, and
  max tokens.
- `llm.Int` and `llm.Float` helpers for setting pointer-typed
  option fields.
- Automatic stop reason normalization across all providers.
- Internal HTTP client with SSE scanner for streaming support.
- HTTP proxy package (`llm/proxy`) exposing the provider
  abstraction over an HTTP API with SSE streaming, including
  `/v1/health`, `/v1/providers`, `/v1/models`, `/v1/chat`,
  and `/v1/chat/stream` endpoints.
- Proxy `Authorize` hook with custom HTTP status via
  `proxy.AuthError`.
- Proxy `OnRequest`, `OnResponse`, and `OnError` telemetry
  hooks; request-ID propagation via configurable header
  (`Config.RequestIDHeader`) and `RequestIDFromContext`
  accessor.
- Proxy `RequestInfo.Request` and `ResponseInfo.Response` fields
  expose the full `*llm.ChatRequest` and `*llm.ChatResponse` to
  `OnRequest` and `OnResponse` hooks, so consumers can log
  prompts, tool calls (with parameters and results), and the
  stop reason without re-implementing SSE accumulation. For
  streaming requests the response is assembled from the chunks
  using the same logic as `Stream.Collect`.
- Defensive `<think>...</think>` stripping in the Ollama provider
  so reasoning models such as `deepseek-r1` do not break tool-call
  extraction or JSON-mode output.
- JSON mode and JSON-schema output for the Ollama provider via
  Ollama's `format` field (Ollama 0.5.0 or later).
- Comprehensive test suite with unit and integration tests.

### Changed
- **Breaking (for external implementers of `llm.Client`):** `ListModels` and `ListModelsWithMetadata` are now variadic, accepting `...ListModelsOption`. Source-compatible for callers; interface change for external implementers.
- **Breaking (for external implementers of `llm.Client`):** `Rerank` and `EmbedMultimodal` added to the interface. External implementers must add these methods (returning `ErrNotSupported` if not supported).
- **Breaking (proxy wire format):** `ToolChoice` now serialises with snake_case JSON tags (`{"mode":...,"name":...}`) instead of the previous Go default (`{"Mode":...,"Name":...}`). Clients sending `tool_choice` through the proxy must use the snake_case keys.
