// Command server wires config → detector → HTTP and serves the NVR Vision API.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"log/slog"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"yolo-api/internal/config"
	"yolo-api/internal/detector"
	"yolo-api/internal/httpapi"
)

// maxLoadAttempts bounds the startup retries before the process exits non-zero
// so Docker's restart policy can start it over with a clean state.
const maxLoadAttempts = 5

// minModelBytes rejects empty/truncated model files and HTML error pages.
const minModelBytes = 1 << 20

// permanentError marks failures that will not fix themselves (bad path,
// missing ORT library, unsupported model layout). They abort startup at once
// instead of burning the retry budget.
type permanentError struct{ err error }

func (e *permanentError) Error() string { return e.err.Error() }
func (e *permanentError) Unwrap() error { return e.err }

func permanent(err error) error { return &permanentError{err: err} }

func isPermanent(err error) bool {
	var p *permanentError
	return errors.As(err, &p)
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "fatal:", err)
		os.Exit(1)
	}
}

func run() error {
	cfg, err := config.Load()
	if err != nil {
		return err
	}
	log := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: cfg.LogLevel}))
	applyContainerMemoryLimit(log)

	// Signal handling is set up before the loader so a SIGTERM during a slow
	// model download cancels the retry loop instead of waiting for it.
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	modelsDir := dedupe([]string{filepath.Dir(cfg.ModelPath), "/models_custom", "./models", "./models_custom"})
	srv := httpapi.New(cfg, shortModelName(cfg.ModelPath), log, modelsDir)

	// activeDet is closed after graceful shutdown once all handlers (and thus
	// in-flight Detect calls) have drained. shuttingDown tells a loader that
	// finishes late to close its detector itself instead of installing it.
	var activeMu sync.Mutex
	var activeDet detector.Detector
	var shuttingDown bool

	// Load the model in the background so /health answers immediately and
	// /ready reports 503 until the ORT pool is up. Transient failures (model
	// download, smoke inference) are retried with exponential backoff; a
	// definitive failure exits non-zero so Docker restarts the container.
	loadErrCh := make(chan error, 1)
	go func() {
		det, err := loadDetector(ctx, cfg, log)
		if err != nil {
			select {
			case loadErrCh <- err:
			case <-ctx.Done():
			}
			return
		}
		log.Info("ort loaded", "version", det.Version())
		activeMu.Lock()
		defer activeMu.Unlock()
		if shuttingDown {
			_ = det.Close()
			return
		}
		activeDet = det
		srv.SetDetector(det)
		srv.MarkReady()
	}()

	httpSrv := &http.Server{
		Addr:              cfg.Addr,
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		WriteTimeout:      60 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Info("listening", "addr", cfg.Addr, "model", cfg.ModelPath)
		if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
		close(errCh)
	}()

	var d detector.Detector
	select {
	case <-ctx.Done():
		log.Info("shutting down")
		// Restore default signal handling: a second Ctrl-C kills immediately.
		stop()
		// MarkUnready under activeMu, after shuttingDown is set: a loader
		// finishing concurrently would otherwise MarkReady after us and leave
		// /ready at 200 for the whole drain.
		activeMu.Lock()
		shuttingDown = true
		srv.MarkUnready()
		d = activeDet
		activeMu.Unlock()
		// Refuse queued Detect calls right away; in-flight sessions finish.
		if d != nil {
			if dr, ok := d.(interface{ Drain() }); ok {
				dr.Drain()
			}
		}
	case err := <-errCh:
		if err != nil {
			return fmt.Errorf("listen: %w", err)
		}
		return nil
	case err := <-loadErrCh:
		return fmt.Errorf("model load: %w", err)
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := httpSrv.Shutdown(shutdownCtx); err != nil {
		// Some handlers may still be inside Detect: closing the ORT runtime
		// under them would be a use-after-free. The process is exiting
		// anyway, so let the OS reclaim it. A slow drain is not a fatal error.
		log.Warn("graceful shutdown incomplete, skipping ORT cleanup", "error", err)
		return nil
	}
	// In-flight handlers have drained; release the ORT sessions/runtime.
	if d != nil {
		_ = d.Close()
	}
	return nil
}

// loadDetector retries transient startup failures with capped exponential
// backoff. Permanent errors (missing ORT library, invalid model layout, bad
// configuration) abort immediately; either way the caller exits non-zero so
// the container is restarted instead of staying up and unready forever.
func loadDetector(ctx context.Context, cfg *config.Config, log *slog.Logger) (*detector.ORTDetector, error) {
	backoff := 2 * time.Second
	var lastErr error
	for attempt := 1; attempt <= maxLoadAttempts; attempt++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		det, err := loadDetectorOnce(ctx, cfg, log)
		if err == nil {
			return det, nil
		}
		lastErr = err
		if isPermanent(err) || attempt == maxLoadAttempts {
			return nil, err
		}
		log.Error("model load failed, retrying",
			"attempt", attempt, "max_attempts", maxLoadAttempts,
			"retry_in", backoff.String(), "error", err)
		select {
		case <-time.After(backoff):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		backoff = min(backoff*2, 60*time.Second)
	}
	return nil, lastErr
}

func loadDetectorOnce(ctx context.Context, cfg *config.Config, log *slog.Logger) (*detector.ORTDetector, error) {
	if err := ensureModel(ctx, cfg, log); err != nil {
		return nil, err
	}
	det, err := detector.New(cfg.ModelPath, cfg.ORTLibPath, cfg.ImgSize, cfg.PoolSize, cfg.IntraThreads, log)
	if err != nil {
		// Bad ORT install or model shape will not change on retry.
		return nil, permanent(err)
	}
	// Startup smoke test: one real inference so the logs prove end-to-end
	// detection works (and show what the model sees), not just library
	// load. /ready stays 503 until this succeeds. A failure here is retried.
	if err := smokeDetect(ctx, det, cfg, log); err != nil {
		_ = det.Close()
		return nil, fmt.Errorf("startup smoke detection: %w", err)
	}
	return det, nil
}

// smokeDetect runs a single inference at startup and logs every detected
// object (label, confidence, pixel box). It proves the full pipeline —
// image decode → ORT session → postprocess — works before /ready flips.
func smokeDetect(ctx context.Context, det detector.Detector, cfg *config.Config, log *slog.Logger) error {
	img, src := smokeImage(log)
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	dets, inferMs, err := det.Detect(ctx, img, float32(cfg.MinConf), nil)
	if err != nil {
		return err
	}
	b := img.Bounds()
	objs := make([]any, 0, len(dets))
	for _, d := range dets {
		objs = append(objs, map[string]any{
			"label":      d.Label,
			"confidence": math.Round(d.Confidence*10000) / 10000,
			"box":        d.Box,
		})
	}
	log.Info("startup smoke detection",
		"image", src,
		"size", fmt.Sprintf("%dx%d", b.Dx(), b.Dy()),
		"objects", len(dets),
		"inference_ms", math.Round(inferMs*10)/10,
		"detections", objs,
	)
	return nil
}

// smokeImage loads the bundled sample snapshot (/app/smoke.jpg in Docker,
// tests/testdata/bus.jpg for local runs), falling back to a synthetic
// gradient when neither exists (expect 0 objects in that case).
func smokeImage(log *slog.Logger) (image.Image, string) {
	for _, p := range []string{"/app/smoke.jpg", "tests/testdata/bus.jpg"} {
		if img, err := loadImageFile(p); err == nil {
			return img, p
		}
	}
	log.Warn("no sample snapshot found, smoke test uses a synthetic image")
	return syntheticImage(), "synthetic 640x640 gradient"
}

func loadImageFile(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, err
	}
	return img, nil
}

// syntheticImage builds a deterministic gradient frame for the smoke test
// when no sample snapshot is available.
func syntheticImage() image.Image {
	const w, h = 640, 640
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{uint8(x * 255 / w), uint8(y * 255 / h), 114, 255})
		}
	}
	return img
}

// ensureModel verifies MODEL_PATH, downloading MODEL_URL if the file is
// missing or fails the optional MODEL_SHA256 check. Without MODEL_URL a bad
// file is a permanent startup error.
func ensureModel(ctx context.Context, cfg *config.Config, log *slog.Logger) error {
	needDownload := false
	if st, err := os.Stat(cfg.ModelPath); err == nil {
		if st.IsDir() {
			return permanent(fmt.Errorf("model path %q is a directory", cfg.ModelPath))
		}
		if st.Size() < minModelBytes {
			log.Warn("model file is suspiciously small", "path", cfg.ModelPath, "bytes", st.Size())
			needDownload = true
		} else if cfg.ModelSHA256 != "" {
			sum, err := fileSHA256(cfg.ModelPath)
			if err != nil {
				return permanent(fmt.Errorf("checksum model %q: %w", cfg.ModelPath, err))
			}
			if sum != cfg.ModelSHA256 {
				log.Warn("model checksum mismatch",
					"path", cfg.ModelPath, "want", cfg.ModelSHA256, "got", sum)
				needDownload = true
			} else {
				return nil
			}
		} else {
			return nil
		}
	} else if !os.IsNotExist(err) {
		return permanent(fmt.Errorf("stat model %q: %w", cfg.ModelPath, err))
	} else {
		needDownload = true
	}
	if !needDownload {
		return nil
	}
	if cfg.ModelURL == "" {
		return permanent(fmt.Errorf("model file %q missing, too small or checksum-mismatched and MODEL_URL is empty", cfg.ModelPath))
	}
	return downloadModel(ctx, cfg, log)
}

func downloadModel(ctx context.Context, cfg *config.Config, log *slog.Logger) error {
	log.Info("downloading model", "url", cfg.ModelURL, "dest", cfg.ModelPath)
	if err := os.MkdirAll(filepath.Dir(cfg.ModelPath), 0o755); err != nil {
		return permanent(fmt.Errorf("create model directory (read-only volume?): %w", err))
	}
	ctx, cancel := context.WithTimeout(ctx, 15*time.Minute)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, cfg.ModelURL, nil)
	if err != nil {
		return permanent(fmt.Errorf("model URL %q: %w", cfg.ModelURL, err))
	}
	client := &http.Client{
		Transport: &http.Transport{
			// Fail fast on a dead DNS/TLS endpoint instead of waiting for the
			// 15-minute overall deadline.
			DialContext:           (&net.Dialer{Timeout: 10 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
			TLSHandshakeTimeout:   10 * time.Second,
			ResponseHeaderTimeout: 30 * time.Second,
			IdleConnTimeout:       90 * time.Second,
		},
	}
	defer client.CloseIdleConnections()
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("model download: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		err := fmt.Errorf("model download: %s", resp.Status)
		if resp.StatusCode >= 400 && resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests {
			return permanent(err)
		}
		return err
	}
	tmp := cfg.ModelPath + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return permanent(fmt.Errorf("create %q (is MODEL_PATH on a read-only volume?): %w", tmp, err))
	}
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, h), resp.Body)
	if err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	// Reject trivially small payloads (e.g. HTML error pages with status 200).
	if n < minModelBytes {
		_ = f.Close()
		_ = os.Remove(tmp)
		return fmt.Errorf("model download: file too small (%d bytes)", n)
	}
	sum := hex.EncodeToString(h.Sum(nil))
	if cfg.ModelSHA256 != "" && sum != cfg.ModelSHA256 {
		_ = f.Close()
		_ = os.Remove(tmp)
		return permanent(fmt.Errorf("model download: checksum mismatch (want %s, got %s)", cfg.ModelSHA256, sum))
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, cfg.ModelPath); err != nil {
		_ = os.Remove(tmp)
		return permanent(fmt.Errorf("install model %q (read-only volume?): %w", cfg.ModelPath, err))
	}
	log.Info("model downloaded", "bytes", n, "sha256", sum)
	return nil
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// applyContainerMemoryLimit derives a soft Go memory limit from the cgroup
// limit when the operator did not set GOMEMLIMIT explicitly. This lets the GC
// react before the kernel OOM killer under a container memory cap.
func applyContainerMemoryLimit(log *slog.Logger) {
	if os.Getenv("GOMEMLIMIT") != "" {
		return
	}
	limit, ok := cgroupMemoryLimit()
	if !ok {
		return
	}
	soft := int64(float64(limit) * 0.9)
	if soft <= 0 {
		return
	}
	debug.SetMemoryLimit(soft)
	log.Info("memory limit from cgroup", "cgroup_bytes", limit, "gomemlimit_bytes", soft)
}

func cgroupMemoryLimit() (int64, bool) {
	for _, path := range []string{
		"/sys/fs/cgroup/memory.max",                   // cgroup v2
		"/sys/fs/cgroup/memory/memory.limit_in_bytes", // cgroup v1
	} {
		raw, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		s := strings.TrimSpace(string(raw))
		if s == "" || s == "max" {
			continue
		}
		n, err := strconv.ParseInt(s, 10, 64)
		if err != nil || n <= 0 || n > 1<<60 {
			continue // unlimited is reported as a huge sentinel
		}
		return n, true
	}
	return 0, false
}

func shortModelName(p string) string {
	base := filepath.Base(p)
	name := strings.TrimSuffix(base, filepath.Ext(base))
	return strings.TrimSuffix(name, "-e2e")
}

func dedupe(in []string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(in))
	for _, s := range in {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}
