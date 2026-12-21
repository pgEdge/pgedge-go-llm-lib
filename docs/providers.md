# Providers

pgEdge Go LLM Library supports eight LLM providers (Anthropic,
OpenAI, Gemini, Ollama, Voyage, TypeSafe, Vertex AI, and SageMaker), and
reaches Azure OpenAI through the OpenAI provider. Each provider registers
itself automatically when you import the provider package.

## Anthropic

The Anthropic provider connects to the Anthropic Messages API
for Claude models. You can create an Anthropic client with the
following code:

```go
client, err := llm.NewClient("anthropic", llm.Options{
    APIKey: os.Getenv("ANTHROPIC_API_KEY"),
    Model:  "claude-sonnet-4-20250514",
})
```

The following table describes the Anthropic provider defaults:

| Option   | Default Value                      |
|----------|------------------------------------|
| BaseURL  | https://api.anthropic.com/v1       |
| API Version | 2023-06-01                      |

The Anthropic provider supports the following features:

- chat completions and streaming.
- tool and function calling.
- prompt caching via the `anthropic.WithToolCaching` and
  `anthropic.WithSystemCaching` helpers and `CacheControl` markers
  on `ContentBlock` values.
- extended thinking mode via `anthropic.WithExtendedThinking`.
- thinking blocks returned on the response, from `Chat` and
  `ChatStream` alike, so they can be sent back with a tool result.
- cumulative token usage tracking with cache metrics
  (`CacheCreationInputTokens`, `CacheReadInputTokens`).

Newer Claude models reject a non-default `temperature` with an
HTTP 400 error. When the API rejects the temperature that a
request carried, the provider resends the request once without
it and omits the temperature from every later request made by
the same client. If the rejected request enabled extended thinking,
the temperature is omitted for that request only, since the
rejection may be down to thinking rather than the model. Other
invalid request errors, such as a
temperature outside the permitted range, are returned to the
caller unchanged.

When thinking is on, the response carries the model's reasoning
as `BlockThinking` and `BlockRedactedThinking` content blocks,
ahead of the text or tool call they led to. Anthropic requires
these blocks to come back, unchanged and in their original order,
in the assistant turn sent with a tool result, which happens when
you append the response's content to the conversation as it
stands. If the API rejects a replayed block's signature because
the conversation ahead of it changed, the provider removes every
thinking block from that request's history and resends it once.
The removal applies to that call only, and your own history
still holds the rejected blocks, so every later request in the
conversation is rejected once before the resend succeeds.
Anthropic's newer models accept a replayed thinking block only
whilst the system prompt, the tools and the messages ahead of it
are unchanged, so a block is rejected after an earlier turn is
edited, reordered or removed, after the system prompt or tool
list is rebuilt, or after client-side compaction of the history.
If your code changes the history in any of those ways, remove the
`BlockThinking` and `BlockRedactedThinking` blocks from your copy
of the history before sending the next request, leaving the other
blocks in each turn in place.

The other providers leave thinking blocks out of their requests.

The Anthropic provider does not support embeddings. Calling
`Embed` or `EmbedBatch` returns an `ErrNotSupported` error.

The `ListModels` method returns only models with `type` set
to `"model"`.

The provider sends the `anthropic-beta: prompt-caching-2024-07-31`
header with every request to enable prompt caching support.

## OpenAI

The OpenAI provider connects to the OpenAI Chat Completions
API and Embeddings API. You can create an OpenAI client with
the following code:

```go
client, err := llm.NewClient("openai", llm.Options{
    APIKey: os.Getenv("OPENAI_API_KEY"),
    Model:  "gpt-4o",
})
```

The following table describes the OpenAI provider defaults:

| Option  | Default Value                   |
|---------|---------------------------------|
| BaseURL | https://api.openai.com/v1       |

The OpenAI provider supports the following features:

- chat completions and streaming.
- text embeddings with single and batch operations.
- tool and function calling.
- decision models through `Decide`.
- cumulative token usage tracking.

`Decide` uses the `gpt-6-luna` model by default, which is in public beta,
and accepts text and images. It ignores `Options.Model`, which names a chat
or embedding model; set `DecisionRequest.Model` to use a different decision
model. See [Decisions](decisions.md).

The provider does not keep a list of models and the request
shapes they accept. Instead, it sends each request in the
standard form and adapts when the API rejects part of it. When
the API returns an error that names a parameter the request
carried, the provider adjusts the request, resends it, and
applies the same adjustment to every later request made by the
same client. The provider makes the following adjustments:

- sends the token limit as `max_completion_tokens` when the
  model rejects `max_tokens`.
- omits `temperature` when the model accepts only its own
  default value.
- routes the request to the `/v1/responses` endpoint when the
  model is only available through the Responses API.
- routes the request to the `/v1/responses` endpoint when the
  model accepts function tools on Chat Completions only with
  reasoning turned off, as `gpt-6-luna` does.

Each adjustment costs one extra request the first time a client
meets it; set `Options.Logger` to record the adjustments at the
Debug level. The request and response wire shapes for the
Responses API are translated transparently, so the same `Chat`
and `ChatStream` calls work unchanged across model families.
Override the routing with
`openai.Extension{ResponsesAPI: llm.Bool(true|false)}` on
`Options.Extensions`: `llm.Bool(true)` forces every call to use
`/v1/responses`, and `llm.Bool(false)` keeps every call on
`/v1/chat/completions` even when the model rejects it. The Responses API does not accept stop
sequences, so requests that set `ChatRequest.StopSequences`
return `llm.ErrNotSupported` when routed there.

Fields the library does not model can be added to the request
body with `openai.Extension{ExtraBody: ...}` on a request or on
`Options.Extensions`, or with `Options.ExtraBody`; see
[Extra body fields](api_reference.md#extra-body-fields).

The `ListModels` method filters out non-chat models. The
filter removes models with the following name prefixes:
`text-embedding`, `embedding`, `tts`, `whisper`, `dall-e`,
`davinci`, `babbage`, `text-moderation`, `text-search`,
`text-similarity`, and `code-search`.

## Gemini

The Gemini provider connects to the Google Generative Language
API. You can create a Gemini client with the following code:

```go
client, err := llm.NewClient("gemini", llm.Options{
    APIKey: os.Getenv("GEMINI_API_KEY"),
    Model:  "gemini-2.0-flash",
})
```

The following table describes the Gemini provider defaults:

| Option  | Default Value                                    |
|---------|--------------------------------------------------|
| BaseURL | https://generativelanguage.googleapis.com         |

The Gemini provider supports the following features:

- chat completions and streaming.
- text embeddings with single and batch operations.
- tool and function calling via function declarations.
- cumulative token usage tracking.

The Gemini provider passes the API key in the `x-goog-api-key`
header rather than as a `?key=...` query parameter, so the key
does not appear in HTTP intermediary access logs. The
`EmbedBatch` method makes sequential calls to the single-embed
endpoint because Gemini does not provide a native batch
embedding API.

The `ListModels` method returns only models that support the
`generateContent` generation method.

Tool call IDs use the format `gemini-tool-{name}` because
Gemini does not assign unique tool call identifiers. When
sending tool results back, the provider extracts the tool
name from the tool use ID.

## Ollama

The Ollama provider connects to a local Ollama instance. You
can create an Ollama client with the following code:

```go
client, err := llm.NewClient("ollama", llm.Options{
    Model: "llama3",
})
```

The following table describes the Ollama provider defaults:

| Option  | Default Value              |
|---------|----------------------------|
| BaseURL | http://localhost:11434      |

The Ollama provider supports the following features:

- chat completions and streaming.
- text embeddings with single and batch operations.
- tool calling via text-based parsing.
- JSON mode via Ollama's `format` field. `ResponseFormatJSON`
  passes `format: "json"`; `ResponseFormatJSONSchema` passes the
  schema object directly (Ollama 0.5.0 or later).
- cumulative token usage tracking populated from Ollama's
  `prompt_eval_count` and `eval_count` fields.
- `Temperature`, set per-request, as a client-level default on
  `Options`, or left unset entirely to use Ollama's own default.
  Sent in the request's `options.temperature` field.

The Ollama provider does not require an API key because Ollama
runs locally.

### Reasoning Models

Reasoning models served by Ollama (for example `deepseek-r1`)
emit `<think>...</think>` blocks inline with their final answer.
The Ollama provider strips these blocks before returning the
response so they do not pollute text content, break tool-call
extraction (when an example JSON snippet appears inside a
thinking block), or corrupt JSON-mode output. The behaviour is
case-insensitive and tolerates an unterminated open tag by
dropping the remainder.

This is applied unconditionally and does not need to be
configured. If you want to inspect the raw thinking output,
read it directly from Ollama's API rather than through this
library.

The `ListModels` method returns all models listed by the
`/api/tags` endpoint.

Tool calling works differently in the Ollama provider. The
provider injects tool definitions into the system prompt and
parses the model's text response to extract JSON tool calls.
The provider looks for JSON objects matching the format
`{"tool":"tool_name","arguments":{...}}` in the response text.

## Voyage AI

Voyage AI provides text embeddings, multimodal embeddings, and rerankers.
It does not provide chat completions; `Chat` and `ChatStream` return
`ErrNotSupported`.

### Authentication

Set `Options.APIKey` or the `VOYAGE_API_KEY` environment variable. Voyage
uses bearer-token auth.

### Models

| Model | Capabilities |
|---|---|
| `voyage-3.5`, `voyage-3.5-lite`, `voyage-3-large` | embeddings |
| `voyage-code-3`, `voyage-finance-2`, `voyage-law-2` | embeddings |
| `voyage-multimodal-3` | embeddings, multimodal_embeddings |
| `rerank-2.5`, `rerank-2.5-lite` | reranking |

Use `client.ListModelsWithMetadata(ctx, llm.WithCapabilities(llm.ModelCapabilityReranking))`
to discover rerank-capable models programmatically.

### Per-call options

Voyage exposes per-call knobs through `voyage.Extension`:

| Field | Purpose |
|---|---|
| `InputType` | `voyage.InputTypeQuery` or `voyage.InputTypeDocument` — affects retrieval quality. |
| `OutputDimension` | 256 / 512 / 1024 / 2048 (model-dependent). |
| `Truncation` | Pointer to bool; provider default when nil. |
| `OutputDtype` | `float` / `int8` / `uint8` / `binary` / `ubinary`. |
| `ReturnDocuments` | Rerank only; include documents in the response. |

Example:

```go
import (
    "github.com/pgEdge/pgedge-go-llm-lib/llm"
    "github.com/pgEdge/pgedge-go-llm-lib/llm/provider/voyage"
)

vecs, err := client.EmbedMultimodal(ctx, llm.MultimodalEmbedRequest{
    Inputs: []llm.MultimodalInput{{Content: []llm.MultimodalContent{
        {Type: llm.MultimodalContentText, Text: "kittens"},
    }}},
    Extensions: []llm.ProviderExtension{voyage.Extension{
        InputType:       voyage.InputTypeQuery,
        OutputDimension: 1024,
    }},
})
```

## TypeSafe

TypeSafe provides the Jev decision models, which answer yes/no, choice and
score questions with calibrated probabilities. It does not provide chat
completions or embeddings; every request method other than `Decide`, `ListModels`,
`ListModelsWithMetadata` and `Ping` returns `ErrNotSupported`.

```go
client, err := llm.NewClient("typesafe", llm.Options{
    APIKey: os.Getenv("TYPESAFE_API_KEY"),
})
```

The following table describes the TypeSafe provider defaults:

| Option  | Default Value                |
|---------|------------------------------|
| BaseURL | https://api.typesafe.ai/v1   |
| Model   | jev-latest                   |

### Authentication

Set `Options.APIKey`, `Options.APIKeyFile` or the `TYPESAFE_API_KEY`
environment variable.
TypeSafe uses bearer-token auth.

### Decisions

`Decide` accepts text only; a request that includes images returns
`ErrNotSupported`. A score question may have at most 10 levels. See
[Decisions](decisions.md) for the full description.

### Models

`jev-latest` and `jev-preview` are the available models. `ListModels`
returns the names the API reports, and every one carries the
`ModelCapabilityDecisions` capability. The model descriptions the API
returns are not included, because `llm.ModelInfo` has no field for them.

## Azure OpenAI and AI Foundry

Azure OpenAI and Azure AI Foundry have no provider of their own. You use the
`openai` provider with `BaseURL` set to the resource's v1 endpoint,
`https://<resource>.openai.azure.com/openai/v1`, and set `Model` to the
deployment name. The provider holds no list of model names, so a deployment
name works wherever a model name would.

The following example authenticates with an API key:

```go
client, err := llm.NewClient("openai", llm.Options{
    APIKey:  os.Getenv("AZURE_OPENAI_API_KEY"),
    BaseURL: "https://my-resource.openai.azure.com/openai/v1",
    Model:   "my-deployment",
})
```

The provider sends the key as `Authorization: Bearer`, as it does for OpenAI.
Whether a live Azure resource accepts the key that way has not been verified;
the library's tests run against a fake server only.

The following example authenticates with Microsoft Entra ID. The
`azure.NewTokenSource` function requests the
`https://cognitiveservices.azure.com/.default` scope, and a nil credential
selects `azidentity.NewDefaultAzureCredential`, which tries environment
variables, workload identity, managed identity and the Azure CLI in turn:

```go
src, err := azure.NewTokenSource(nil)
if err != nil {
    log.Fatal(err)
}
client, err := llm.NewClient("openai", llm.Options{
    BaseURL:     "https://my-resource.openai.azure.com/openai/v1",
    Model:       "my-deployment",
    TokenSource: src,
})
```

To use a specific credential, pass any `azcore.TokenCredential`, such as
`azidentity.NewManagedIdentityCredential`, in place of nil. The `openai`
provider fetches the token for each request attempt, so a retry after a long
back-off never sends an expired token. Setting both `APIKey` (or `APIKeyFile`)
and `TokenSource` returns `ErrInvalidRequest` when the client is created.

The provider chooses between the Chat Completions and Responses endpoints
from the errors the service returns. To pin the choice for a deployment, set
`openai.Extension{ResponsesAPI: llm.Bool(true)}` or `llm.Bool(false)` in
`Options.Extensions`, as described in [OpenAI](#openai).

## Google Vertex AI

The `vertex` provider connects to Vertex AI in your Google Cloud project. It
supports chat, streaming and text embeddings; reranking, decision models and
multimodal embeddings return `llm.ErrNotSupported`.

The following example creates a client. `Project` and `Location` are
required, and the library does not guess a location. A location of `global`
uses `https://aiplatform.googleapis.com`; any other uses
`https://<location>-aiplatform.googleapis.com`:

```go
client, err := llm.NewClient("vertex", llm.Options{
    Model: "google/gemini-2.5-flash",
    Extensions: []llm.ProviderExtension{
        vertex.Extension{Project: "my-project", Location: "us-central1"},
    },
})
```

The `vertex.Extension` type has the following fields:

| Field                  | Description                                   |
|------------------------|-----------------------------------------------|
| `Project`              | The Google Cloud project ID (required).       |
| `Location`             | The Vertex AI region or `global` (required).  |
| `TaskType`             | The embedding task type, such as `RETRIEVAL_DOCUMENT`. Empty omits it. |
| `OutputDimensionality` | A smaller embedding size. Zero omits it.      |
| `AutoTruncate`         | A `*bool` controlling truncation of long input. Nil keeps the service default. |

### Vertex Authentication

Vertex AI accepts OAuth 2.0 bearer tokens only. Setting `Options.APIKey` or
`Options.APIKeyFile` returns `ErrInvalidRequest`. When `Options.TokenSource`
is nil, the provider resolves Application Default Credentials with the
`https://www.googleapis.com/auth/cloud-platform` scope when the client is
created, and a failure there is an `ErrAuthentication` error. To supply your
own credentials, set `Options.TokenSource`, using `google.NewTokenSource` from
`llm/auth/google` (Application Default Credentials) or `google.FromOAuth2` to
adapt an existing `oauth2.TokenSource`:

```go
src, err := google.NewTokenSource(ctx)
if err != nil {
    log.Fatal(err)
}
client, err := llm.NewClient("vertex", llm.Options{
    Model:       "google/gemini-2.5-flash",
    TokenSource: src,
    Extensions: []llm.ProviderExtension{
        vertex.Extension{Project: "my-project", Location: "global"},
    },
})
```

### Vertex Chat

Chat and streaming use Vertex AI's OpenAI-compatible endpoint through an
internal `openai` client. Model names pass through exactly as given, and
Vertex expects the publisher prefix, as in `google/gemini-2.5-flash`. Chat
always uses Chat Completions and is never rerouted to the Responses API,
unless you pass your own `openai.Extension` in `Options.Extensions`. Your
other options (retry, timeouts, headers, `HTTPClient` and `Logger`) apply to
chat as they do for every provider.

### Vertex Embeddings

Embeddings use the native `:predict` method, with `Options.Model` naming the
model. The following table describes the supported embedding models:

| Model                             | Dimensions | Input tokens | Batch size |
|-----------------------------------|------------|--------------|------------|
| `gemini-embedding-001`            | 3072       | 2048         | 1          |
| `gemini-embedding-2`              | 3072       | 8192         | 5          |
| `text-embedding-005`              | 768        | 2048         | 5          |
| `text-multilingual-embedding-002` | 768        | 2048         | 5          |

`EmbedBatch` splits a larger batch into requests of the batch size shown and
returns the vectors in order. `ListModels` and `ListModelsWithMetadata`
report these four embedding models; chat model discovery is not offered.
`Ping` checks the credentials by fetching an access token, and does not call
the model service, so it does not show that the project, location or model
can be used.

## Amazon SageMaker

The `sagemaker` provider connects to a SageMaker AI real-time endpoint in
your AWS account. It supports chat, streaming and text embeddings; reranking,
decision models and multimodal embeddings return `llm.ErrNotSupported`.

The following example creates a client. `Endpoint` is required. `Region`
is optional, and when it is empty the provider uses the region from
`AWS_REGION` or the shared AWS config file, and fails if neither is set:

```go
client, err := llm.NewClient("sagemaker", llm.Options{
    Model: "my-model",
    Extensions: []llm.ProviderExtension{
        sagemaker.Extension{Endpoint: "my-endpoint", Region: "us-east-1"},
    },
})
```

The `sagemaker.Extension` type has the following fields:

| Field                | Description                                      |
|----------------------|--------------------------------------------------|
| `Endpoint`           | The endpoint name (required).                    |
| `Region`             | The AWS region; empty uses the AWS configuration. |
| `InferenceComponent` | An inference component on the endpoint. |
| `EmbeddingFormat`    | `"openai"` (the default) or `"tei"`.             |
| `EncodeEmbeddings`   | A function building a custom embedding request body. |
| `DecodeEmbeddings`   | A function parsing a custom embedding response.  |
| `Credentials`        | An `aws.CredentialsProvider` replacing the default chain. |

`EncodeEmbeddings` and `DecodeEmbeddings` must be set together, or neither.
Setting `Options.APIKey`, `Options.APIKeyFile` or `Options.TokenSource`
returns `ErrInvalidRequest`.

### SageMaker Authentication

Credentials come from the AWS SDK's default chain (environment variables, the
shared config file, SSO, instance and task roles, web identity), loaded when
the client is created. A failure is an `ErrAuthentication` error. Set
`Extension.Credentials` to supply your own provider instead; the provider
calls it on every request attempt, so wrap anything costly in
`aws.NewCredentialsCache`. The following example does so:

```go
creds := aws.NewCredentialsCache(
    credentials.NewStaticCredentialsProvider(
        os.Getenv("AWS_ACCESS_KEY_ID"),
        os.Getenv("AWS_SECRET_ACCESS_KEY"),
        os.Getenv("AWS_SESSION_TOKEN"),
    ),
)
client, err := llm.NewClient("sagemaker", llm.Options{
    Model: "my-model",
    Extensions: []llm.ProviderExtension{
        sagemaker.Extension{
            Endpoint:    "my-endpoint",
            Region:      "us-east-1",
            Credentials: creds,
        },
    },
})
```

When both `Credentials` and `Region` are set, the provider does not load the
AWS configuration at all, which suits clients built for every request.

The IAM identity needs `sagemaker:InvokeEndpoint` for embeddings, and
`sagemaker:CallWithBearerToken` (resource `*`) in addition for chat.

### SageMaker Embeddings

Embeddings are sent to the endpoint's `/invocations` route (the
`InvokeEndpoint` operation), signed with AWS Signature Version 4 on every
attempt, so a retry is signed with a fresh timestamp. The following table
describes the built-in formats:

| Format     | Request body                                | Response                          |
|------------|---------------------------------------------|-----------------------------------|
| `"openai"` | `{"model": ..., "input": [...]}`            | `{"data": [{"index": i, "embedding": [...]}], "usage": {...}}` |
| `"tei"`    | `{"inputs": [...]}`                         | `[[...], ...]`                    |

The `"openai"` format includes `model` only when `Options.Model` is set. For
a container that speaks neither, set `EncodeEmbeddings` and
`DecodeEmbeddings`. The whole batch goes in one request, and SageMaker caps a
payload at 6 MB; the library does not split a batch, so keep batches below
that size yourself.

### SageMaker Chat

Chat and streaming use the endpoint's OpenAI-compatible route,
`/endpoints/<endpoint>/openai/v1`, or the same route under
`/inference-components/<component>/` when `InferenceComponent` is set. The
container must implement `/v1/chat/completions`, as the vLLM and SGLang deep
learning containers do. Chat always uses Chat Completions and is never
rerouted to the Responses API, unless you pass your own `openai.Extension`.

The route authenticates with a SageMaker bearer token, which the library
generates locally from your AWS credentials. It follows the `generate_token`
function in the SageMaker Python SDK: a presigned
`CallWithBearerToken` request, encoded with the `sagemaker-api-key-` prefix.
The one difference is the lifetime. The token is valid for 12 hours, as in
the Python SDK, but never longer than the AWS credentials that signed it, and
the library refreshes it five minutes before it expires.

The bearer token has not been verified against a live SageMaker endpoint. The
unit tests check the token's layout against fixed credentials and a fixed
clock, but they cannot show that AWS accepts it.

`ListModels` and `ListModelsWithMetadata` return only the configured endpoint
name, with no capabilities, because the library cannot know what the
container serves. `Ping` checks the credentials by retrieving the AWS
credentials and signing a token, and does not call the model service, so it
does not show that the endpoint can be reached.

## Custom Base URLs

All providers accept a `BaseURL` option that overrides the
default API endpoint. You can use custom base URLs to connect
to proxy servers, self-hosted instances, or API-compatible
services:

```go
client, err := llm.NewClient("openai", llm.Options{
    APIKey:  os.Getenv("API_KEY"),
    Model:   "my-model",
    BaseURL: "https://my-proxy.example.com/v1",
})
```

## Custom Headers

All providers support injecting custom HTTP headers into every
request. You can use custom headers for authentication proxies,
request tracing, or other middleware:

```go
client, err := llm.NewClient("openai", llm.Options{
    APIKey: os.Getenv("OPENAI_API_KEY"),
    Model:  "gpt-4o",
    CustomHeaders: map[string]string{
        "X-Request-ID": "my-trace-id",
    },
})
```

Custom headers do not override headers that the provider sets
explicitly, such as `Content-Type` or authentication headers.
