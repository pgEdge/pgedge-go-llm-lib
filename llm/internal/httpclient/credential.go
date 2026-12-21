//-------------------------------------------------------------------------
//
// pgEdge Go LLM Library
//
// Copyright (c) 2025 - 2026, pgEdge, Inc.
// This software is released under The PostgreSQL License
//
//-------------------------------------------------------------------------

package httpclient

// CredentialError reports that a request's credentials could not be
// obtained. The retry layer returns it at once, because retrying would
// only repeat the failed lookup.
type CredentialError struct {
	Err error
}

// Error implements the error interface.
func (e *CredentialError) Error() string {
	return "credentials: " + e.Err.Error()
}

// Unwrap returns the underlying error.
func (e *CredentialError) Unwrap() error { return e.Err }
