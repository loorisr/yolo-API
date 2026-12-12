package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"yolo-api/internal/config"
)

func testModelConfig(t *testing.T) (*config.Config, []byte) {
	t.Helper()
	payload := bytes.Repeat([]byte{0x5a}, minModelBytes+17)
	sum := sha256.Sum256(payload)
	return &config.Config{
		ModelPath:   filepath.Join(t.TempDir(), "model.onnx"),
		ModelSHA256: hex.EncodeToString(sum[:]),
	}, payload
}

func TestEnsureModelExistingWithChecksum(t *testing.T) {
	cfg, payload := testModelConfig(t)
	if err := os.WriteFile(cfg.ModelPath, payload, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := ensureModel(context.Background(), cfg, slog.New(slog.DiscardHandler)); err != nil {
		t.Fatalf("ensureModel: %v", err)
	}
}

func TestEnsureModelChecksumMismatchNoURLIsPermanent(t *testing.T) {
	cfg, payload := testModelConfig(t)
	if err := os.WriteFile(cfg.ModelPath, payload, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg.ModelSHA256 = strings.Repeat("0", 64)
	err := ensureModel(context.Background(), cfg, slog.New(slog.DiscardHandler))
	if err == nil || !isPermanent(err) {
		t.Fatalf("want permanent checksum error, got %v", err)
	}
}

func TestEnsureModelDownloadsAndVerifies(t *testing.T) {
	cfg, payload := testModelConfig(t)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(payload)
	}))
	defer ts.Close()
	cfg.ModelURL = ts.URL

	if err := ensureModel(context.Background(), cfg, slog.New(slog.DiscardHandler)); err != nil {
		t.Fatalf("ensureModel: %v", err)
	}
	got, err := os.ReadFile(cfg.ModelPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, payload) {
		t.Fatal("downloaded model does not match the served payload")
	}
	if _, err := os.Stat(cfg.ModelPath + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("temporary file left behind: %v", err)
	}
}

func TestEnsureModelTooSmallRejected(t *testing.T) {
	cfg, _ := testModelConfig(t)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("tiny"))
	}))
	defer ts.Close()
	cfg.ModelURL = ts.URL
	cfg.ModelSHA256 = ""

	err := ensureModel(context.Background(), cfg, slog.New(slog.DiscardHandler))
	if err == nil || !strings.Contains(err.Error(), "too small") {
		t.Fatalf("want too-small error, got %v", err)
	}
	if _, statErr := os.Stat(cfg.ModelPath); !os.IsNotExist(statErr) {
		t.Fatalf("partial model installed: %v", statErr)
	}
}

func TestEnsureModelHTTP404IsPermanent(t *testing.T) {
	cfg, _ := testModelConfig(t)
	ts := httptest.NewServer(http.NotFoundHandler())
	defer ts.Close()
	cfg.ModelURL = ts.URL

	err := ensureModel(context.Background(), cfg, slog.New(slog.DiscardHandler))
	if err == nil || !isPermanent(err) {
		t.Fatalf("want permanent 404 error, got %v", err)
	}
}

func TestEnsureModelMissingWithoutURLIsPermanent(t *testing.T) {
	cfg, _ := testModelConfig(t)
	err := ensureModel(context.Background(), cfg, slog.New(slog.DiscardHandler))
	if err == nil || !isPermanent(err) {
		t.Fatalf("want permanent missing-model error, got %v", err)
	}
}
