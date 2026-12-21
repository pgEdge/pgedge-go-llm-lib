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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"

	"github.com/pgEdge/pgedge-go-llm-lib/llm"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/internal/httpclient"
	"github.com/pgEdge/pgedge-go-llm-lib/llm/provider/openai"
)

type recorded struct {
	Path   string
	Header http.Header
	Body   []byte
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
	r.reqs = append(r.reqs, recorded{Path: req.URL.Path, Header: req.Header.Clone(), Body: b})
}

func (r *recorder) all() []recorded {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]recorded(nil), r.reqs...)
}

// isolateAWSEnv clears every AWS_* variable and points the shared
// config and credentials files at paths that do not exist, so that
// config.LoadDefaultConfig never reads the developer's machine or
// contacts the instance metadata service.
func isolateAWSEnv(t *testing.T) {
	t.Helper()
	for _, kv := range os.Environ() {
		if name, _, _ := strings.Cut(kv, "="); strings.HasPrefix(name, "AWS_") {
			t.Setenv(name, "")
			_ = os.Unsetenv(name) // t.Setenv restores it afterwards
		}
	}
	dir := t.TempDir()
	t.Setenv("AWS_CONFIG_FILE", filepath.Join(dir, "no-config"))
	t.Setenv("AWS_SHARED_CREDENTIALS_FILE", filepath.Join(dir, "no-credentials"))
	t.Setenv("AWS_EC2_METADATA_DISABLED", "true")
}

func newServer(t *testing.T, h http.HandlerFunc) (*httptest.Server, *recorder) {
	t.Helper()
	rec := &recorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec.add(r)
		h(w, r)
	}))
	t.Cleanup(srv.Close)
	return srv, rec
}

func newClient(t *testing.T, h http.HandlerFunc, model string, ext Extension) (llm.Client, *recorder) {
	t.Helper()
	srv, rec := newServer(t, h)
	if ext.Endpoint == "" {
		ext.Endpoint = "ep"
	}
	if ext.Region == "" {
		ext.Region = "us-west-2"
	}
	if ext.Credentials == nil {
		ext.Credentials = staticCreds()
	}
	c, err := New(llm.Options{
		Model:      model,
		BaseURL:    srv.URL,
		Retry:      llm.RetryConfig{Disabled: true},
		Extensions: []llm.ProviderExtension{ext},
	})
	if err != nil {
		t.Fatal(err)
	}
	return c, rec
}

func writeJSON(w http.ResponseWriter, s string) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(s))
}

func chatOK(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, `{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
}

func unauthorised(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusUnauthorized)
	_, _ = w.Write([]byte(`{"message":"bad credentials"}`))
}

func checkAuthError(t *testing.T, err error) {
	t.Helper()
	var pe *llm.ProviderError
	if !errors.As(err, &pe) {
		t.Fatalf("want *llm.ProviderError, got %T: %v", err, err)
	}
	if pe.Provider != "sagemaker" {
		t.Errorf("Provider = %q, want sagemaker", pe.Provider)
	}
	if !errors.Is(err, llm.ErrAuthentication) {
		t.Errorf("want ErrAuthentication, got %v", err)
	}
}

func TestSageMakerRegistered(t *testing.T) {
	for _, n := range llm.RegisteredProviders() {
		if n == "sagemaker" {
			return
		}
	}
	t.Fatal("sagemaker not registered")
}

func embedOpenAIOnce(t *testing.T) (llm.Client, recorded) {
	t.Helper()
	c, rec := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, `{"data":[{"index":1,"embedding":[2,2]},{"index":0,"embedding":[1,1]}],"usage":{"prompt_tokens":4,"total_tokens":4}}`)
	}, "m", Extension{})
	vecs, err := c.EmbedBatch(context.Background(), []string{"a", "b"})
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(vecs) != "[[1 1] [2 2]]" {
		t.Errorf("vecs = %v, want ordered by index", vecs)
	}
	return c, rec.all()[0]
}

func TestEmbedOpenAIFormat(t *testing.T) {
	c, r := embedOpenAIOnce(t)
	if u := c.Usage(); u.PromptTokens != 4 || u.TotalTokens != 4 {
		t.Errorf("usage = %+v", u)
	}
	if r.Path != "/endpoints/ep/invocations" {
		t.Errorf("path = %q", r.Path)
	}
	if string(r.Body) != `{"model":"m","input":["a","b"]}` {
		t.Errorf("body = %s", r.Body)
	}
}

func TestEmbedOpenAIFormatHeaders(t *testing.T) {
	_, r := embedOpenAIOnce(t)
	if a := r.Header.Get("Authorization"); !strings.HasPrefix(a, "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/") ||
		!strings.Contains(a, "/us-west-2/sagemaker/aws4_request") {
		t.Errorf("Authorization = %q", a)
	}
	if r.Header.Get("X-Amz-Date") == "" {
		t.Error("X-Amz-Date not set")
	}
	if r.Header.Get("Content-Type") != "application/json" || r.Header.Get("Accept") != "application/json" {
		t.Errorf("Content-Type %q, Accept %q", r.Header.Get("Content-Type"), r.Header.Get("Accept"))
	}
	if r.Header.Get("X-Amzn-Sagemaker-Inference-Component") != "" {
		t.Error("inference component header sent when unset")
	}
}

func TestEmbedOpenAIFormatOmitsEmptyModel(t *testing.T) {
	c, rec := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, `{"data":[{"index":0,"embedding":[1]}]}`)
	}, "", Extension{})
	if _, err := c.Embed(context.Background(), "a"); err != nil {
		t.Fatal(err)
	}
	if b := string(rec.all()[0].Body); b != `{"input":["a"]}` {
		t.Errorf("body = %s", b)
	}
}

func TestEmbedTEIFormat(t *testing.T) {
	c, rec := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, `[[1,2]]`)
	}, "m", Extension{EmbeddingFormat: FormatTEI})
	v, err := c.Embed(context.Background(), "a")
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(v) != "[1 2]" {
		t.Errorf("vector = %v", v)
	}
	if b := string(rec.all()[0].Body); b != `{"inputs":["a"]}` {
		t.Errorf("body = %s", b)
	}
}

func TestEmbedCountMismatch(t *testing.T) {
	c, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, `[[1,2]]`)
	}, "m", Extension{EmbeddingFormat: FormatTEI})
	_, err := c.EmbedBatch(context.Background(), []string{"a", "b"})
	if !errors.Is(err, llm.ErrProviderError) {
		t.Fatalf("want ErrProviderError, got %v", err)
	}
}

func TestEmbedCustomCodec(t *testing.T) {
	var gotModel string
	var gotTexts []string
	c, rec := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, `{"vectors":[[7]]}`)
	}, "m", Extension{
		EncodeEmbeddings: func(model string, texts []string) ([]byte, error) {
			gotModel, gotTexts = model, texts
			return []byte(`{"text_inputs":["custom"]}`), nil
		},
		DecodeEmbeddings: func(body []byte) ([][]float64, llm.TokenUsage, error) {
			var v struct{ Vectors [][]float64 }
			err := json.Unmarshal(body, &v)
			return v.Vectors, llm.TokenUsage{PromptTokens: 9, TotalTokens: 9}, err
		},
	})
	v, err := c.Embed(context.Background(), "a")
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(v) != "[7]" || gotModel != "m" || fmt.Sprint(gotTexts) != "[a]" {
		t.Errorf("vector %v, model %q, texts %v", v, gotModel, gotTexts)
	}
	if b := string(rec.all()[0].Body); b != `{"text_inputs":["custom"]}` {
		t.Errorf("body = %s", b)
	}
	if u := c.Usage(); u.PromptTokens != 9 {
		t.Errorf("usage = %+v", u)
	}
}

func TestEmbedCustomCodecErrors(t *testing.T) {
	c, rec := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, `{}`)
	}, "m", Extension{
		EncodeEmbeddings: func(string, []string) ([]byte, error) { return nil, errors.New("cannot encode") },
		DecodeEmbeddings: func([]byte) ([][]float64, llm.TokenUsage, error) { return nil, llm.TokenUsage{}, nil },
	})
	if _, err := c.Embed(context.Background(), "a"); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Errorf("encode failure: want ErrInvalidRequest, got %v", err)
	}
	if n := len(rec.all()); n != 0 {
		t.Errorf("encode failure sent %d requests", n)
	}

	c2, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, `{}`)
	}, "m", Extension{
		EncodeEmbeddings: func(string, []string) ([]byte, error) { return []byte(`{}`), nil },
		DecodeEmbeddings: func([]byte) ([][]float64, llm.TokenUsage, error) {
			return nil, llm.TokenUsage{}, errors.New("cannot decode")
		},
	})
	if _, err := c2.Embed(context.Background(), "a"); !errors.Is(err, llm.ErrProviderError) {
		t.Errorf("decode failure: want ErrProviderError, got %v", err)
	}
}

func TestEmbedInferenceComponentHeader(t *testing.T) {
	c, rec := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, `[[1]]`)
	}, "", Extension{EmbeddingFormat: FormatTEI, InferenceComponent: "ic"})
	if _, err := c.Embed(context.Background(), "a"); err != nil {
		t.Fatal(err)
	}
	r := rec.all()[0]
	if got := r.Header.Get("X-Amzn-SageMaker-Inference-Component"); got != "ic" {
		t.Errorf("inference component header = %q", got)
	}
	if !strings.Contains(r.Header.Get("Authorization"), "x-amzn-sagemaker-inference-component") {
		t.Errorf("inference component header is not signed: %q", r.Header.Get("Authorization"))
	}
	if r.Path != "/endpoints/ep/invocations" {
		t.Errorf("path = %q", r.Path)
	}
}

func TestEmbedErrorStatus(t *testing.T) {
	c, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"message":"input too long"}`))
	}, "m", Extension{})
	_, err := c.Embed(context.Background(), "a")
	if !errors.Is(err, llm.ErrInvalidRequest) || !strings.Contains(err.Error(), "input too long") {
		t.Fatalf("err = %v", err)
	}
	var pe *llm.ProviderError
	if !errors.As(err, &pe) || pe.Provider != "sagemaker" || pe.StatusCode != http.StatusBadRequest {
		t.Errorf("error = %#v", err)
	}
}

func TestEmbedErrorMessageNamesProviderOnce(t *testing.T) {
	for name, body := range map[string]string{
		"with detail":    `{"message":"input too long"}`,
		"without detail": `not json`,
	} {
		c, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(body))
		}, "m", Extension{})
		_, err := c.Embed(context.Background(), "x")
		if err == nil {
			t.Fatalf("%s: want error", name)
		}
		if got := strings.Count(err.Error(), "sagemaker"); got != 1 {
			t.Errorf("%s: error %q names the provider %d times, want 1", name, err, got)
		}
		if !strings.Contains(err.Error(), "HTTP 400") {
			t.Errorf("%s: error %q lacks the status", name, err)
		}
	}
}

func TestEmbedErrorNamesSageMaker(t *testing.T) {
	c, _ := newClient(t, unauthorised, "m", Extension{})
	_, err := c.Embed(context.Background(), "x")
	checkAuthError(t, err)
}

func TestSigningPerAttempt(t *testing.T) {
	var n atomic.Int32
	var mu sync.Mutex
	var dates []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if string(b) != `{"x":1}` {
			t.Errorf("attempt body = %q", b)
		}
		mu.Lock()
		dates = append(dates, r.Header.Get("X-Amz-Date"))
		mu.Unlock()
		if n.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	}))
	t.Cleanup(srv.Close)

	var tick atomic.Int64
	clock := func() time.Time { return fixedTime.Add(time.Duration(tick.Add(1)) * time.Second) }
	hc := httpclient.New(nil, nil,
		httpclient.RetryConfig{MaxRetries: 1, InitialBackoff: time.Millisecond, MaxBackoff: time.Millisecond},
		0, 0, httpclient.WithInnerTransport(signingTransport(staticCreds(), "us-west-2", clock)))
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, srv.URL, strings.NewReader(`{"x":1}`))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := hc.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(dates) != 2 || dates[0] == "" || dates[0] == dates[1] {
		t.Errorf("X-Amz-Date per attempt = %v, want two distinct values", dates)
	}
}

func TestSigningCredentialErrorNotRetried(t *testing.T) {
	calls := 0
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { hits++ }))
	t.Cleanup(srv.Close)
	c, err := New(llm.Options{
		Model:   "m",
		BaseURL: srv.URL,
		Retry:   llm.RetryConfig{MaxRetries: 3, InitialBackoff: time.Millisecond, MaxBackoff: time.Millisecond},
		Extensions: []llm.ProviderExtension{Extension{
			Endpoint: "ep", Region: "us-west-2", Credentials: failingCreds{calls: &calls},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Embed(context.Background(), "x")
	checkAuthError(t, err)
	if calls != 1 || hits != 0 {
		t.Errorf("credential retrievals %d, server hits %d; want 1 and 0", calls, hits)
	}
}

// TestSigningCancelledRetrievalIsContextError checks that credential
// retrieval cut short by the request's context returns the context's
// error rather than a CredentialError.
func TestSigningCancelledRetrievalIsContextError(t *testing.T) {
	started := make(chan struct{})
	creds := aws.CredentialsProviderFunc(func(ctx context.Context) (aws.Credentials, error) {
		close(started)
		<-ctx.Done()
		return aws.Credentials{}, errors.New("retrieval abandoned")
	})
	hc := httpclient.New(nil, nil,
		httpclient.RetryConfig{MaxRetries: 3, InitialBackoff: time.Millisecond, MaxBackoff: time.Millisecond},
		0, 0, httpclient.WithInnerTransport(signingTransport(creds, "us-west-2", time.Now)))
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-started
		cancel()
	}()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://example.invalid/", strings.NewReader(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	_, err = hc.Do(req)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	var ce *httpclient.CredentialError
	if errors.As(err, &ce) {
		t.Errorf("err = %v, reported as a credential failure", err)
	}
}

func TestChatRouteAndBearer(t *testing.T) {
	for _, tc := range []struct {
		ic, path string
	}{
		{"", "/endpoints/ep/openai/v1/chat/completions"},
		{"ic", "/endpoints/ep/inference-components/ic/openai/v1/chat/completions"},
	} {
		c, rec := newClient(t, chatOK, "m", Extension{InferenceComponent: tc.ic})
		if _, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hello")}}); err != nil {
			t.Fatal(err)
		}
		r := rec.all()[0]
		if r.Path != tc.path {
			t.Errorf("path = %q, want %q", r.Path, tc.path)
		}
		auth := r.Header.Get("Authorization")
		if !strings.HasPrefix(auth, "Bearer sagemaker-api-key-") {
			t.Errorf("Authorization = %q", auth)
		}
		if u := c.Usage(); u.TotalTokens != 2 {
			t.Errorf("usage = %+v, want chat usage counted", u)
		}
	}
}

func TestChatNeverCallsResponsesAPI(t *testing.T) {
	c, rec := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"This model is only supported in v1/responses and not in v1/chat/completions.","type":"invalid_request_error"}}`))
	}, "m", Extension{})
	if _, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hello")}}); err == nil {
		t.Fatal("want error")
	}
	for _, r := range rec.all() {
		if strings.Contains(r.Path, "/responses") {
			t.Errorf("unexpected request to %s", r.Path)
		}
	}
}

func TestChatErrorNamesSageMaker(t *testing.T) {
	c, _ := newClient(t, unauthorised, "m", Extension{})
	_, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	checkAuthError(t, err)

	s, err := c.ChatStream(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	if err == nil {
		_, err = s.Recv()
	}
	checkAuthError(t, err)
}

func TestChatStreamWorks(t *testing.T) {
	c, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
			"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"))
	}, "m", Extension{})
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
		t.Errorf("collected text = %q", text)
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
	}, "m", Extension{})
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

func TestCredentialErrorNamesSageMaker(t *testing.T) {
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { hits++ }))
	t.Cleanup(srv.Close)
	c, err := New(llm.Options{
		Model:   "m",
		BaseURL: srv.URL,
		Extensions: []llm.ProviderExtension{&Extension{
			Endpoint: "ep", Region: "us-west-2", Credentials: failingCreds{},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for name, err := range map[string]error{
		"embed": func() error { _, e := c.Embed(context.Background(), "x"); return e }(),
		"chat": func() error {
			_, e := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
			return e
		}(),
		"ping": c.Ping(context.Background()),
	} {
		checkAuthError(t, err)
		if !strings.Contains(err.Error(), "credentials: aws credentials: no credentials found") {
			t.Errorf("%s: message = %v", name, err)
		}
	}
	if hits != 0 {
		t.Errorf("server was hit %d times", hits)
	}
}

func TestNewValidation(t *testing.T) {
	isolateAWSEnv(t)
	creds := staticCreds()
	dec := func([]byte) ([][]float64, llm.TokenUsage, error) { return nil, llm.TokenUsage{}, nil }
	enc := func(string, []string) ([]byte, error) { return nil, nil }
	cases := map[string]llm.Options{
		"no extension":   {},
		"no endpoint":    {Extensions: []llm.ProviderExtension{Extension{Region: "r", Credentials: creds}}},
		"api key":        {APIKey: "fake-key", Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Region: "r", Credentials: creds}}},
		"unknown format": {Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Region: "r", Credentials: creds, EmbeddingFormat: "bert"}}},
		"encode only":    {Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Region: "r", Credentials: creds, EncodeEmbeddings: enc}}},
		"decode only":    {Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Region: "r", Credentials: creds, DecodeEmbeddings: dec}}},
		"token source":   {TokenSource: llm.TokenSourceFunc(func(context.Context) (llm.Token, error) { return llm.Token{}, nil }), Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Region: "r", Credentials: creds}}},
		"api key file":   {APIKeyFile: "/nonexistent/key", Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Region: "r", Credentials: creds}}},
		"no region":      {Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Credentials: creds}}},
	}
	for name, opts := range cases {
		_, err := New(opts)
		if !errors.Is(err, llm.ErrInvalidRequest) {
			t.Errorf("%s: want ErrInvalidRequest, got %v", name, err)
		}
		if name == "no region" && (err == nil || !strings.Contains(err.Error(), "AWS_REGION")) {
			t.Errorf("no region: error %v does not name AWS_REGION", err)
		}
	}
}

func TestNewLoadsDefaultConfig(t *testing.T) {
	isolateAWSEnv(t)
	t.Setenv("AWS_REGION", "eu-west-2")
	t.Setenv("AWS_ACCESS_KEY_ID", testAccessKey)
	t.Setenv("AWS_SECRET_ACCESS_KEY", testSecret)
	srv, rec := newServer(t, func(w http.ResponseWriter, _ *http.Request) { writeJSON(w, `[[1]]`) })
	c, err := New(llm.Options{
		BaseURL:    srv.URL,
		Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", EmbeddingFormat: FormatTEI}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Embed(context.Background(), "a"); err != nil {
		t.Fatal(err)
	}
	if a := rec.all()[0].Header.Get("Authorization"); !strings.Contains(a, "Credential=AKIDEXAMPLE/") ||
		!strings.Contains(a, "/eu-west-2/sagemaker/aws4_request") {
		t.Errorf("Authorization = %q", a)
	}
}

func TestNewDefaultConfigRegionOverride(t *testing.T) {
	isolateAWSEnv(t)
	t.Setenv("AWS_REGION", "eu-west-2")
	c, err := New(llm.Options{Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Region: "ap-south-1"}}})
	if err != nil {
		t.Fatal(err)
	}
	cl := c.(*client)
	if cl.region != "ap-south-1" {
		t.Errorf("region = %q", cl.region)
	}
	if want := "https://runtime.sagemaker.ap-south-1.amazonaws.com/endpoints/ep/invocations"; cl.embedURL != want {
		t.Errorf("embedURL = %q, want %q", cl.embedURL, want)
	}
	// No credentials are available, and retrieval fails without any
	// network access.
	err = c.Ping(context.Background())
	checkAuthError(t, err)
	if !strings.Contains(err.Error(), "aws credentials: ") {
		t.Errorf("Ping error = %v", err)
	}
}

func TestPingMakesNoHTTPCall(t *testing.T) {
	c, rec := newClient(t, chatOK, "m", Extension{Endpoint: "my-endpoint"})
	if err := c.Ping(context.Background()); err != nil {
		t.Fatal(err)
	}
	if n := len(rec.all()); n != 0 {
		t.Errorf("Ping made %d HTTP requests", n)
	}
}

func TestListModels(t *testing.T) {
	c, rec := newClient(t, chatOK, "m", Extension{Endpoint: "my-endpoint"})
	names, err := c.ListModels(context.Background())
	if err != nil || fmt.Sprint(names) != "[my-endpoint]" {
		t.Errorf("names = %v, err = %v", names, err)
	}
	if n := len(rec.all()); n != 0 {
		t.Errorf("ListModels made %d HTTP requests", n)
	}
}

func TestListModelsWithMetadata(t *testing.T) {
	c, rec := newClient(t, chatOK, "m", Extension{Endpoint: "my-endpoint"})
	infos, err := c.ListModelsWithMetadata(context.Background())
	if err != nil || len(infos) != 1 || infos[0].ID != "my-endpoint" || len(infos[0].Capabilities) != 0 {
		t.Errorf("infos = %+v, err = %v", infos, err)
	}
	infos, err = c.ListModelsWithMetadata(context.Background(), llm.WithCapabilities(llm.ModelCapabilityChat))
	if err != nil || len(infos) != 0 {
		t.Errorf("chat filter: infos = %+v, err = %v", infos, err)
	}
	if n := len(rec.all()); n != 0 {
		t.Errorf("ListModels made %d HTTP requests", n)
	}
}

func TestUnsupportedMethods(t *testing.T) {
	c, _ := newClient(t, chatOK, "m", Extension{})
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

func TestCallerOpenAIExtensionWins(t *testing.T) {
	srv, rec := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
	})
	c, err := New(llm.Options{
		Model:   "m",
		BaseURL: srv.URL,
		Retry:   llm.RetryConfig{Disabled: true},
		Extensions: []llm.ProviderExtension{
			Extension{Endpoint: "ep", Region: "us-west-2", Credentials: staticCreds()},
			openai.Extension{ResponsesAPI: llm.Bool(true)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}})
	reqs := rec.all()
	if len(reqs) == 0 || reqs[0].Path != "/endpoints/ep/openai/v1/responses" {
		t.Fatalf("requests = %+v, want the caller's ResponsesAPI setting to route to /responses", reqs)
	}
}

func TestEmbedOpenAIFormatRejectsBadIndices(t *testing.T) {
	for name, body := range map[string]string{
		"duplicate":    `{"data":[{"index":0,"embedding":[1]},{"index":0,"embedding":[2]}]}`,
		"out of range": `{"data":[{"index":0,"embedding":[1]},{"index":2,"embedding":[2]}]}`,
		"negative":     `{"data":[{"index":-1,"embedding":[1]},{"index":0,"embedding":[2]}]}`,
	} {
		c, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) { writeJSON(w, body) }, "m", Extension{})
		if _, err := c.EmbedBatch(context.Background(), []string{"a", "b"}); !errors.Is(err, llm.ErrProviderError) {
			t.Errorf("%s: want ErrProviderError, got %v", name, err)
		}
	}
}

// TestChatRefreshAfterUnauthorised checks that a 401 on the bearer path
// invalidates the cached token, so that the next call asks the AWS
// credentials provider again and sends a new bearer token.
func TestChatRefreshAfterUnauthorised(t *testing.T) {
	var retrievals atomic.Int32
	creds := aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
		n := retrievals.Add(1)
		return aws.Credentials{AccessKeyID: fmt.Sprintf("%s%d", testAccessKey, n), SecretAccessKey: testSecret}, nil
	})
	var hits atomic.Int32
	c, rec := newClient(t, func(w http.ResponseWriter, r *http.Request) {
		if hits.Add(1) == 1 {
			unauthorised(w, r)
			return
		}
		chatOK(w, r)
	}, "m", Extension{Credentials: creds})

	req := llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}}
	_, err := c.Chat(context.Background(), req)
	checkAuthError(t, err)
	if _, err := c.Chat(context.Background(), req); err != nil {
		t.Fatalf("call after refresh: %v", err)
	}

	reqs := rec.all()
	if len(reqs) != 2 {
		t.Fatalf("server saw %d requests, want 2", len(reqs))
	}
	first, second := reqs[0].Header.Get("Authorization"), reqs[1].Header.Get("Authorization")
	if !strings.HasPrefix(second, "Bearer sagemaker-api-key-") || first == second {
		t.Errorf("bearer tokens = %q then %q, want a new token after the 401", first, second)
	}
	if n := retrievals.Load(); n != 2 {
		t.Errorf("credential retrievals = %d, want 2", n)
	}
}

func TestStatusToErr(t *testing.T) {
	cases := map[int]error{
		http.StatusUnauthorized:        llm.ErrAuthentication,
		http.StatusForbidden:           llm.ErrAuthentication,
		http.StatusTooManyRequests:     llm.ErrRateLimit,
		http.StatusBadRequest:          llm.ErrInvalidRequest,
		http.StatusNotFound:            llm.ErrNotFound,
		http.StatusInternalServerError: llm.ErrProviderError,
		http.StatusBadGateway:          llm.ErrProviderError,
	}
	for status, want := range cases {
		if got := statusToErr(status); !errors.Is(got, want) {
			t.Errorf("statusToErr(%d) = %v, want %v", status, got, want)
		}
	}
}

func TestAccessorsAndResetUsage(t *testing.T) {
	c, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, `{"data":[{"index":0,"embedding":[1]}],"usage":{"prompt_tokens":3,"total_tokens":3}}`)
	}, "m", Extension{})
	if c.Provider() != "sagemaker" || c.Model() != "m" {
		t.Errorf("Provider %q, Model %q", c.Provider(), c.Model())
	}
	if _, err := c.Embed(context.Background(), "a"); err != nil {
		t.Fatal(err)
	}
	if u := c.Usage(); u.TotalTokens != 3 {
		t.Fatalf("usage = %+v, want 3 tokens", u)
	}
	c.ResetUsage()
	if u := c.Usage(); u.TotalTokens != 0 {
		t.Errorf("usage after reset = %+v", u)
	}
}

func TestEmbedResponseProblems(t *testing.T) {
	cases := map[string]struct {
		ext  Extension
		body string
		want string
	}{
		"TEI not JSON":        {Extension{EmbeddingFormat: FormatTEI}, `nope`, "decode embeddings"},
		"OpenAI not JSON":     {Extension{}, `nope`, "decode embeddings"},
		"duplicate index":     {Extension{}, `{"data":[{"index":0,"embedding":[1]},{"index":0,"embedding":[2]}]}`, "duplicate"},
		"empty embedding":     {Extension{EmbeddingFormat: FormatTEI}, `[[]]`, "missing embedding at index 0"},
		"error without text":  {Extension{}, ``, ""},
		"error with Message":  {Extension{}, `{"Message":"upper"}`, ""},
		"error without JSON":  {Extension{}, `<html>`, ""},
		"error with message":  {Extension{}, `{"message":"lower"}`, ""},
		"error JSON no field": {Extension{}, `{"other":1}`, ""},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			c, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
				if strings.HasPrefix(name, "error") {
					w.WriteHeader(http.StatusInternalServerError)
				}
				_, _ = w.Write([]byte(tc.body))
			}, "m", tc.ext)
			_, err := c.Embed(context.Background(), "a")
			if !errors.Is(err, llm.ErrProviderError) {
				t.Fatalf("err = %v, want ErrProviderError", err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("err = %v, want it to contain %q", err, tc.want)
			}
		})
	}
}

func TestErrorMessageDetail(t *testing.T) {
	cases := map[string]string{
		`{"message":"lower"}`: "HTTP 500: lower",
		`{"Message":"upper"}`: "HTTP 500: upper",
		`<html>`:              "HTTP 500",
		``:                    "HTTP 500",
	}
	for body, want := range cases {
		if got := errorMessage(500, []byte(body)); got != want {
			t.Errorf("errorMessage(%q) = %q, want %q", body, got, want)
		}
	}
}

func TestEmbedTransportError(t *testing.T) {
	c, _ := newClient(t, func(w http.ResponseWriter, _ *http.Request) {
		hj, ok := w.(http.Hijacker)
		if !ok {
			t.Error("response writer cannot be hijacked")
			return
		}
		conn, _, err := hj.Hijack()
		if err == nil {
			_ = conn.Close()
		}
	}, "m", Extension{})
	_, err := c.Embed(context.Background(), "a")
	if !errors.Is(err, llm.ErrProviderError) {
		t.Fatalf("err = %v, want ErrProviderError", err)
	}
}

func TestEmbedCustomEncoderInvalidJSON(t *testing.T) {
	c, _ := newClient(t, chatOK, "m", Extension{
		EncodeEmbeddings: func(string, []string) ([]byte, error) { return []byte(`{`), nil },
		DecodeEmbeddings: func([]byte) ([][]float64, llm.TokenUsage, error) { return nil, llm.TokenUsage{}, nil },
	})
	if _, err := c.Embed(context.Background(), "a"); !errors.Is(err, llm.ErrInvalidRequest) {
		t.Errorf("err = %v, want ErrInvalidRequest", err)
	}
}

func TestNewRejectsBadBaseURL(t *testing.T) {
	_, err := New(llm.Options{
		BaseURL:    "ftp://example.invalid",
		Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Region: "us-west-2", Credentials: staticCreds()}},
	})
	if err == nil || !strings.Contains(err.Error(), "base URL") {
		t.Errorf("err = %v", err)
	}
}

func TestNewInferenceComponentChatPath(t *testing.T) {
	c, rec := newClient(t, chatOK, "m", Extension{InferenceComponent: "ic 1"})
	if _, err := c.Chat(context.Background(), llm.ChatRequest{Messages: []llm.Message{llm.UserText("hi")}}); err != nil {
		t.Fatal(err)
	}
	if got, want := rec.all()[0].Path, "/endpoints/ep/inference-components/ic 1/openai/v1/chat/completions"; got != want {
		t.Errorf("path = %q, want %q", got, want)
	}
}

func TestOnRetryHookIsCalled(t *testing.T) {
	var attempts atomic.Int32
	srv, _ := newServer(t, func(w http.ResponseWriter, _ *http.Request) {
		if attempts.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		writeJSON(w, `{"data":[{"index":0,"embedding":[1]}]}`)
	})
	var retries atomic.Int32
	c, err := New(llm.Options{
		BaseURL: srv.URL,
		Retry:   llm.RetryConfig{MaxRetries: 2, InitialBackoff: time.Millisecond, MaxBackoff: time.Millisecond},
		OnRetry: func(llm.RetryEvent) { retries.Add(1) },
		Extensions: []llm.ProviderExtension{Extension{
			Endpoint: "ep", Region: "us-west-2", Credentials: staticCreds(),
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Embed(context.Background(), "a"); err != nil {
		t.Fatal(err)
	}
	if retries.Load() != 1 {
		t.Errorf("OnRetry called %d times, want 1", retries.Load())
	}
}

func TestFindExtension(t *testing.T) {
	var nilPtr *Extension
	if findExtension(nil) != nil {
		t.Error("found an extension in nothing")
	}
	if findExtension([]llm.ProviderExtension{openai.Extension{}, nilPtr}) != nil {
		t.Error("found an extension among a foreign one and a nil pointer")
	}
	if e := findExtension([]llm.ProviderExtension{&Extension{Endpoint: "p"}}); e == nil || e.Endpoint != "p" {
		t.Errorf("pointer extension: %+v", e)
	}
	if e := findExtension([]llm.ProviderExtension{Extension{Endpoint: "v"}}); e == nil || e.Endpoint != "v" {
		t.Errorf("value extension: %+v", e)
	}
}

func TestChatExtensions(t *testing.T) {
	var nilOpenAI *openai.Extension
	exts := []llm.ProviderExtension{nil, nilOpenAI, (*Extension)(nil), Extension{}}
	got := chatExtensions(exts)
	if len(got) != len(exts)+1 {
		t.Fatalf("got %d extensions, want %d", len(got), len(exts)+1)
	}
	if first, ok := got[0].(openai.Extension); !ok || first.ResponsesAPI == nil || *first.ResponsesAPI {
		t.Errorf("first extension = %#v, want openai.Extension with ResponsesAPI false", got[0])
	}

	caller := &openai.Extension{ExtraBody: map[string]any{"k": "v"}}
	got = chatExtensions([]llm.ProviderExtension{caller})
	first, ok := got[0].(openai.Extension)
	if !ok || first.ResponsesAPI == nil || *first.ResponsesAPI || first.ExtraBody["k"] != "v" {
		t.Errorf("first extension = %#v, want a copy of the caller's with ResponsesAPI false", got[0])
	}
	if caller.ResponsesAPI != nil {
		t.Error("caller's extension was modified")
	}

	for _, want := range []bool{true, false} {
		got = chatExtensions([]llm.ProviderExtension{&openai.Extension{ResponsesAPI: llm.Bool(want)}})
		if len(got) != 1 || *got[0].(*openai.Extension).ResponsesAPI != want {
			t.Errorf("ResponsesAPI %v: got %#v", want, got)
		}
	}
}

// TestNewSkipsNilExtensions checks that nil entries and typed-nil
// pointers among the extensions do not panic.
func TestNewSkipsNilExtensions(t *testing.T) {
	ext := Extension{Endpoint: "ep", Region: "us-west-2", Credentials: staticCreds()}
	c, err := New(llm.Options{Extensions: []llm.ProviderExtension{ext, nil, (*openai.Extension)(nil), (*Extension)(nil)}})
	if err != nil {
		t.Fatal(err)
	}
	if c.Provider() != "sagemaker" {
		t.Errorf("Provider = %q", c.Provider())
	}
}

// TestNewCustomCodecAcceptsAnyFormat checks that a complete custom
// codec pair overrides EmbeddingFormat, whatever it holds.
func TestNewCustomCodecAcceptsAnyFormat(t *testing.T) {
	dec := func([]byte) ([][]float64, llm.TokenUsage, error) { return nil, llm.TokenUsage{}, nil }
	enc := func(string, []string) ([]byte, error) { return nil, nil }
	for _, format := range []string{"custom", "bert", FormatTEI} {
		ext := Extension{Endpoint: "ep", Region: "us-west-2", Credentials: staticCreds(),
			EmbeddingFormat: format, EncodeEmbeddings: enc, DecodeEmbeddings: dec}
		if _, err := New(llm.Options{Extensions: []llm.ProviderExtension{ext}}); err != nil {
			t.Errorf("EmbeddingFormat %q: %v", format, err)
		}
	}
}

// TestPingReturnsContextError checks that Ping reports an ended
// context as itself, not as an authentication failure.
func TestPingReturnsContextError(t *testing.T) {
	started := make(chan struct{})
	creds := aws.CredentialsProviderFunc(func(ctx context.Context) (aws.Credentials, error) {
		close(started)
		<-ctx.Done()
		return aws.Credentials{}, errors.New("retrieval abandoned")
	})
	c, err := New(llm.Options{Extensions: []llm.ProviderExtension{Extension{Endpoint: "ep", Region: "us-west-2", Credentials: creds}}})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-started
		cancel()
	}()
	err = c.Ping(ctx)
	if !errors.Is(err, context.Canceled) || errors.Is(err, llm.ErrAuthentication) {
		t.Errorf("err = %v, want context.Canceled", err)
	}
}
