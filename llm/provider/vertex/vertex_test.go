//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package vertex_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/provider/vertex"
)

const fakeToken = "fake-vertex-token"

type fakeSource struct {
	err error
}

func (f fakeSource) Token(context.Context) (llm.Token, error) {
	if f.err != nil {
		return llm.Token{}, f.err
	}
	return llm.Token{Value: fakeToken}, nil
}

type recorded struct {
	Path  string
	Auth  string
	Query string
	Body  []byte
}

type recorder struct {
	mu   sync.Mutex
	reqs []recorded
}

func (r *recorder) add(req *http.Request) {
	b, _ := io.ReadAll(req.Body)
	req.Body = io.NopCloser(bytes.NewReader(b))
	r.mu.Lock()
	defer r.mu.Unlock()
	r.reqs = append(r.reqs, recorded{Path: req.URL.Path, Auth: req.Header.Get("Authorization"), Body: b})
}

func (r *recorder) all() []recorded {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]recorded(nil), r.reqs...)
}

func newClient(t *testing.T, h http.HandlerFunc, model string, ext vertex.Extension) (llm.Client, *recorder) {
	t.Helper()
	rec := &recorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec.add(r)
		h(w, r)
	}))
	t.Cleanup(srv.Close)
	if ext.Project == "" {
		ext.Project = "p"
	}
	if ext.Location == "" {
		ext.Location = "us-central1"
	}
	c, err := vertex.New(llm.Options{
		Model:       model,
		BaseURL:     srv.URL,
		TokenSource: fakeSource{},
		Retry:       llm.RetryConfig{Disabled: true},
		Extensions:  []llm.ProviderExtension{ext},
	})
	if err != nil {
		t.Fatal(err)
	}
	return c, rec
}

// predictHandler answers each :predict call with one prediction per
// instance, whose first value is the instance's index within the
// request plus the text length, and a token_count of 3.
func predictHandler(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Instances []struct {
			Content string `json:"content"`
		} `json:"instances"`
	}
	b, _ := io.ReadAll(r.Body)
	_ = json.Unmarshal(b, &req)
	type pred struct {
		Embeddings struct {
			Values     []float64      `json:"values"`
			Statistics map[string]int `json:"statistics"`
		} `json:"embeddings"`
	}
	var resp struct {
		Predictions []pred `json:"predictions"`
	}
	for _, in := range req.Instances {
		var p pred
		p.Embeddings.Values = []float64{float64(len(in.Content))}
		p.Embeddings.Statistics = map[string]int{"token_count": 3}
		resp.Predictions = append(resp.Predictions, p)
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func TestVertexRegistered(t *testing.T) {
	for _, n := range llm.RegisteredProviders() {
		if n == "vertex" {
			return
		}
	}
	t.Fatal("vertex not registered")
}

func TestNewRequiresProjectAndLocation(t *testing.T) {
	for _, ext := range []vertex.Extension{{}, {Project: "p"}, {Location: "l"}} {
		_, err := vertex.New(llm.Options{TokenSource: fakeSource{}, Extensions: []llm.ProviderExtension{ext}})
		if !errors.Is(err, llm.ErrInvalidRequest) {
			t.Errorf("ext %+v: want ErrInvalidRequest, got %v", ext, err)
		}
	}
	// No extension at all.
	if _, err := vertex.New(llm.Options{TokenSource: fakeSource{}}); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Errorf("no extension: want ErrInvalidRequest, got %v", err)
	}
}

func TestNewRejectsAPIKey(t *testing.T) {
	_, err := vertex.New(llm.Options{
		APIKey:      "fake-key",
		TokenSource: fakeSource{},
		Extensions:  []llm.ProviderExtension{vertex.Extension{Project: "p", Location: "l"}},
	})
	if !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("want ErrInvalidRequest, got %v", err)
	}
}

func TestNewRejectsAPIKeyFile(t *testing.T) {
	_, err := vertex.New(llm.Options{
		APIKeyFile:  "/nonexistent/key",
		TokenSource: fakeSource{},
		Extensions:  []llm.ProviderExtension{vertex.Extension{Project: "p", Location: "l"}},
	})
	if !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("want ErrInvalidRequest, got %v", err)
	}
}

func TestUsageIncludesChat(t *testing.T) {
	c, _ := newClient(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, ":predict") {
			predictHandler(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}, "text-embedding-005", vertex.Extension{})
	if _, err := c.Embed(context.Background(), "x"); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}}); err != nil {
		t.Fatal(err)
	}
	if u := c.Usage(); u.PromptTokens != 4 || u.TotalTokens != 5 {
		t.Errorf("usage = %+v, want embedding (3) and chat (1 prompt, 2 total) together", u)
	}
	c.ResetUsage()
	if u := c.Usage(); u != (llm.TokenUsage{}) {
		t.Errorf("after ResetUsage usage = %+v", u)
	}
}

func embedHelloOnce(t *testing.T) recorded {
	t.Helper()
	c, rec := newClient(t, predictHandler, "text-embedding-005", vertex.Extension{})
	if _, err := c.Embed(context.Background(), "hello"); err != nil {
		t.Fatal(err)
	}
	reqs := rec.all()
	if len(reqs) != 1 {
		t.Fatalf("want 1 request, got %d", len(reqs))
	}
	return reqs[0]
}

func TestEmbedRequestRoute(t *testing.T) {
	r := embedHelloOnce(t)
	if want := "/v1/projects/p/locations/us-central1/publishers/google/models/text-embedding-005:predict"; r.Path != want {
		t.Errorf("path = %q, want %q", r.Path, want)
	}
	if r.Auth != "Bearer "+fakeToken {
		t.Errorf("Authorization = %q", r.Auth)
	}
}

func TestEmbedRequestShape(t *testing.T) {
	var body map[string]any
	if err := json.Unmarshal(embedHelloOnce(t).Body, &body); err != nil {
		t.Fatal(err)
	}
	inst := body["instances"].([]any)[0].(map[string]any)
	if inst["content"] != "hello" {
		t.Errorf("content = %v", inst["content"])
	}
	if _, ok := inst["task_type"]; ok {
		t.Error("task_type present when unset")
	}
	if _, ok := body["parameters"]; ok {
		t.Error("parameters present when unset")
	}
}

func TestEmbedRequestOptionalFields(t *testing.T) {
	c, rec := newClient(t, predictHandler, "text-embedding-005", vertex.Extension{
		TaskType:             "RETRIEVAL_DOCUMENT",
		OutputDimensionality: 256,
		AutoTruncate:         llm.Bool(false),
	})
	if _, err := c.Embed(context.Background(), "hello"); err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	if err := json.Unmarshal(rec.all()[0].Body, &body); err != nil {
		t.Fatal(err)
	}
	inst := body["instances"].([]any)[0].(map[string]any)
	if inst["task_type"] != "RETRIEVAL_DOCUMENT" {
		t.Errorf("task_type = %v", inst["task_type"])
	}
	params := body["parameters"].(map[string]any)
	if params["outputDimensionality"] != float64(256) {
		t.Errorf("outputDimensionality = %v", params["outputDimensionality"])
	}
	if v, ok := params["autoTruncate"]; !ok || v != false {
		t.Errorf("autoTruncate = %v (present %v), want false", v, ok)
	}
}

func TestEmbedBatchSplitsAndOrders(t *testing.T) {
	texts := []string{"a", "bb", "ccc", "dddd", "eeeee", "ffffff", "ggggggg"}

	c, rec := newClient(t, predictHandler, "text-embedding-005", vertex.Extension{})
	vecs, err := c.EmbedBatch(context.Background(), texts)
	if err != nil {
		t.Fatal(err)
	}
	if n := len(rec.all()); n != 2 {
		t.Fatalf("want 2 requests, got %d", n)
	}
	if len(vecs) != len(texts) {
		t.Fatalf("got %d vectors, want %d", len(vecs), len(texts))
	}
	for i, v := range vecs {
		if len(v) != 1 || v[0] != float64(len(texts[i])) {
			t.Errorf("vecs[%d] = %v, want [%d]", i, v, len(texts[i]))
		}
	}
	if u := c.Usage(); u.PromptTokens != 21 {
		t.Errorf("usage prompt tokens = %d, want 21", u.PromptTokens)
	}
}

func TestEmbedBatchOneTextPerRequestForGeminiEmbedding001(t *testing.T) {
	c, rec := newClient(t, predictHandler, "gemini-embedding-001", vertex.Extension{})
	if _, err := c.EmbedBatch(context.Background(), []string{"a", "bb", "ccc"}); err != nil {
		t.Fatal(err)
	}
	if n := len(rec.all()); n != 3 {
		t.Fatalf("want 3 requests, got %d", n)
	}
}

func TestEmbedBatchKeepsUsageOfEarlierSubBatches(t *testing.T) {
	var calls int
	var mu sync.Mutex
	c, _ := newClient(t, func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calls++
		n := calls
		mu.Unlock()
		if n == 3 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"quota exceeded"}}`))
			return
		}
		predictHandler(w, r)
	}, "gemini-embedding-001", vertex.Extension{})

	_, err := c.EmbedBatch(context.Background(), []string{"a", "b", "c"})
	if !errors.Is(err, llm.ErrRateLimit) {
		t.Fatalf("err = %v, want ErrRateLimit", err)
	}
	if u := c.Usage(); u.PromptTokens != 6 || u.TotalTokens != 6 {
		t.Errorf("usage = %+v, want the 6 tokens of the two successful sub-batches", u)
	}
}

func TestEmbedErrorMessageNamesProviderOnce(t *testing.T) {
	for name, body := range map[string]string{
		"with detail":    `{"error":{"message":"permission denied"}}`,
		"without detail": `not json`,
	} {
		c, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusForbidden)
			_, _ = w.Write([]byte(body))
		}, "text-embedding-005", vertex.Extension{})
		_, err := c.Embed(context.Background(), "x")
		if err == nil {
			t.Fatalf("%s: want error", name)
		}
		if got := strings.Count(err.Error(), "vertex"); got != 1 {
			t.Errorf("%s: error %q names the provider %d times, want 1", name, err, got)
		}
		if !strings.Contains(err.Error(), "HTTP 403") {
			t.Errorf("%s: error %q lacks the status", name, err)
		}
	}
}

func TestEmbedRequiresModel(t *testing.T) {
	c, _ := newClient(t, predictHandler, "", vertex.Extension{})
	if _, err := c.Embed(context.Background(), "x"); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Fatalf("want ErrInvalidRequest, got %v", err)
	}
}

func TestChatUsesOpenAICompatibleRoute(t *testing.T) {
	c, rec := newClient(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}, "google/gemini-2.5-flash", vertex.Extension{Location: "l"})
	resp, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hello")}})
	if err != nil {
		t.Fatal(err)
	}
	if resp == nil {
		t.Fatal("nil response")
	}
	r := rec.all()[0]
	if want := "/v1/projects/p/locations/l/endpoints/openapi/chat/completions"; r.Path != want {
		t.Errorf("path = %q, want %q", r.Path, want)
	}
	if r.Auth != "Bearer "+fakeToken {
		t.Errorf("Authorization = %q", r.Auth)
	}
	var body map[string]any
	_ = json.Unmarshal(r.Body, &body)
	if body["model"] != "google/gemini-2.5-flash" {
		t.Errorf("model = %v", body["model"])
	}
}

func TestChatNeverCallsResponsesAPI(t *testing.T) {
	c, rec := newClient(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"This model is only supported in v1/responses and not in v1/chat/completions.","type":"invalid_request_error"}}`))
	}, "google/gemini-2.5-flash", vertex.Extension{})
	_, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hello")}})
	if err == nil {
		t.Fatal("want error")
	}
	for _, r := range rec.all() {
		if strings.Contains(r.Path, "/responses") {
			t.Errorf("unexpected request to %s", r.Path)
		}
	}
}

func unauthorised(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusUnauthorized)
	_, _ = w.Write([]byte(`{"error":{"message":"bad credentials"}}`))
}

func checkVertexAuthError(t *testing.T, err error) {
	t.Helper()
	var pe *llm.ProviderError
	if !errors.As(err, &pe) {
		t.Fatalf("want *llm.ProviderError, got %T: %v", err, err)
	}
	if pe.Provider != "vertex" {
		t.Errorf("Provider = %q, want vertex", pe.Provider)
	}
	if !errors.Is(err, llm.ErrAuthentication) {
		t.Errorf("want ErrAuthentication, got %v", err)
	}
}

func TestChatErrorNamesVertex(t *testing.T) {
	c, _ := newClient(t, unauthorised, "google/gemini-2.5-flash", vertex.Extension{})
	_, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	checkVertexAuthError(t, err)
}

func TestChatStreamErrorNamesVertex(t *testing.T) {
	c, _ := newClient(t, unauthorised, "google/gemini-2.5-flash", vertex.Extension{})
	s, err := c.ChatStream(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	if err == nil {
		_, err = s.Recv()
	}
	checkVertexAuthError(t, err)
}

func TestChatStreamWorks(t *testing.T) {
	c, _ := newClient(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
			"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"))
	}, "google/gemini-2.5-flash", vertex.Extension{})
	s, err := c.ChatStream(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	if err != nil {
		t.Fatal(err)
	}
	resp, err := s.Collect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	var text string
	for _, b := range resp.Content {
		text += b.Text
	}
	if text != "hi" {
		t.Errorf("collected text = %q, want %q", text, "hi")
	}
}

func TestChatStreamCancelReportsError(t *testing.T) {
	release := make(chan struct{})
	c, _ := newClient(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for i := 0; i < 3; i++ {
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n"))
		}
		w.(http.Flusher).Flush()
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}, "google/gemini-2.5-flash", vertex.Extension{})
	t.Cleanup(func() { close(release) })

	ctx, cancel := context.WithCancel(context.Background())
	s, err := c.ChatStream(ctx, llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	if err != nil {
		t.Fatal(err)
	}
	cancel()
	for {
		if _, err = s.Recv(); err != nil {
			break
		}
	}
	if errors.Is(err, io.EOF) {
		t.Fatal("cancelled stream ended with io.EOF instead of an error")
	}
}

func TestEmbedErrorNamesVertex(t *testing.T) {
	c, _ := newClient(t, unauthorised, "text-embedding-005", vertex.Extension{})
	_, err := c.Embed(context.Background(), "x")
	checkVertexAuthError(t, err)
}

func TestCredentialErrorNamesVertex(t *testing.T) {
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { hits++ }))
	t.Cleanup(srv.Close)
	c, err := vertex.New(llm.Options{
		Model:       "text-embedding-005",
		BaseURL:     srv.URL,
		TokenSource: fakeSource{err: errors.New("token expired")},
		Extensions:  []llm.ProviderExtension{vertex.Extension{Project: "p", Location: "l"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Embed(context.Background(), "x")
	checkVertexAuthError(t, err)
	if !strings.Contains(err.Error(), "credentials: token expired") {
		t.Errorf("message = %v", err)
	}
	_, err = c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	checkVertexAuthError(t, err)
	checkVertexAuthError(t, c.Ping(context.Background()))
	if hits != 0 {
		t.Errorf("server was hit %d times", hits)
	}
}

func TestPingFetchesTokenWithoutHTTP(t *testing.T) {
	c, rec := newClient(t, predictHandler, "text-embedding-005", vertex.Extension{})
	if err := c.Ping(context.Background()); err != nil {
		t.Fatal(err)
	}
	if n := len(rec.all()); n != 0 {
		t.Errorf("Ping made %d HTTP requests", n)
	}
}

func TestListModelsEmbeddingCatalogue(t *testing.T) {
	c, _ := newClient(t, predictHandler, "", vertex.Extension{})
	names, err := c.ListModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"gemini-embedding-001", "gemini-embedding-2", "text-embedding-005", "text-multilingual-embedding-002"}
	if strings.Join(names, ",") != strings.Join(want, ",") {
		t.Errorf("names = %v, want %v", names, want)
	}
	infos, err := c.ListModelsWithMetadata(context.Background(), llm.WithCapabilities(llm.ModelCapabilityChat))
	if err != nil || len(infos) != 0 {
		t.Fatalf("chat filter: infos = %v, err = %v", infos, err)
	}
}

func TestListModelsMetadata(t *testing.T) {
	c, _ := newClient(t, predictHandler, "", vertex.Extension{})
	infos, err := c.ListModelsWithMetadata(context.Background(), llm.WithCapabilities(llm.ModelCapabilityEmbeddings))
	if err != nil || len(infos) != 4 {
		t.Fatalf("infos = %v, err = %v", infos, err)
	}
	wantInfo := map[string][2]int{ // dimensions, context window
		"gemini-embedding-001":            {3072, 2048},
		"gemini-embedding-2":              {3072, 8192},
		"text-embedding-005":              {768, 2048},
		"text-multilingual-embedding-002": {768, 2048},
	}
	for _, info := range infos {
		w := wantInfo[info.ID]
		if info.Dimensions != w[0] || info.ContextWindow != w[1] {
			t.Errorf("%s: dimensions %d, context window %d; want %d, %d",
				info.ID, info.Dimensions, info.ContextWindow, w[0], w[1])
		}
	}
}

func TestUnsupportedMethods(t *testing.T) {
	c, _ := newClient(t, predictHandler, "text-embedding-005", vertex.Extension{})
	ctx := context.Background()
	if _, err := c.Rerank(ctx, llm.RerankRequest{}); !errors.Is(err, llm.ErrNotSupported) {
		t.Errorf("Rerank: %v", err)
	}
	if _, err := c.Decide(ctx, llm.DecisionRequest{}); !errors.Is(err, llm.ErrNotSupported) {
		t.Errorf("Decide: %v", err)
	}
	if _, err := c.EmbedMultimodal(ctx, llm.MultimodalEmbedRequest{}); !errors.Is(err, llm.ErrNotSupported) {
		t.Errorf("EmbedMultimodal: %v", err)
	}
}

// TestRefreshAfterUnauthorised checks that a 401 invalidates the token
// cache shared by the embed and chat paths, so that the next call, on
// either path, fetches a new token and succeeds with it.
func TestRefreshAfterUnauthorised(t *testing.T) {
	embed := func(c llm.Client) error { _, err := c.Embed(context.Background(), "x"); return err }
	chat := func(c llm.Client) error {
		_, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
		return err
	}
	for name, calls := range map[string][2]func(llm.Client) error{
		"embed":           {embed, embed},
		"chat":            {chat, chat},
		"embed then chat": {embed, chat},
	} {
		t.Run(name, func(t *testing.T) {
			var fetches atomic.Int32
			src := llm.TokenSourceFunc(func(context.Context) (llm.Token, error) {
				return llm.Token{Value: fmt.Sprintf("fake-token-%d", fetches.Add(1))}, nil
			})
			var hits atomic.Int32
			rec := &recorder{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				rec.add(r)
				switch {
				case hits.Add(1) == 1:
					unauthorised(w, r)
				case strings.HasSuffix(r.URL.Path, ":predict"):
					predictHandler(w, r)
				default:
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`))
				}
			}))
			t.Cleanup(srv.Close)
			c, err := vertex.New(llm.Options{
				Model:       "text-embedding-005",
				BaseURL:     srv.URL,
				TokenSource: src,
				Retry:       llm.RetryConfig{Disabled: true},
				Extensions:  []llm.ProviderExtension{vertex.Extension{Project: "p", Location: "l"}},
			})
			if err != nil {
				t.Fatal(err)
			}

			checkVertexAuthError(t, calls[0](c))
			if err := calls[1](c); err != nil {
				t.Fatalf("call after refresh: %v", err)
			}
			reqs := rec.all()
			auths := make([]string, 0, len(reqs))
			for _, r := range reqs {
				auths = append(auths, r.Auth)
			}
			if len(auths) != 2 || auths[0] != "Bearer fake-token-1" || auths[1] != "Bearer fake-token-2" {
				t.Errorf("Authorization headers = %v, want fake-token-1 then fake-token-2", auths)
			}
			if n := fetches.Load(); n != 2 {
				t.Errorf("token fetches = %d, want 2", n)
			}
		})
	}
}
