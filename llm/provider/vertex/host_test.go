//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package vertex

import "testing"

func TestHostForLocation(t *testing.T) {
	cases := map[string]string{
		"global":       "https://aiplatform.googleapis.com",
		"europe-west4": "https://europe-west4-aiplatform.googleapis.com",
		"us-central1":  "https://us-central1-aiplatform.googleapis.com",
	}
	for loc, want := range cases {
		if got := hostForLocation(loc); got != want {
			t.Errorf("hostForLocation(%q) = %q, want %q", loc, got, want)
		}
	}
}
