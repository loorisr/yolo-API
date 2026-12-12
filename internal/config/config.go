package config

import (
	"encoding/hex"
	"fmt"
	"log/slog"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
)

// Config holds all server configuration, parsed from the environment.
// See API.md (configuration table) and docker-compose.yml.
type Config struct {
	Addr         string
	ModelPath    string
	ModelURL     string
	ModelSHA256  string
	ORTLibPath   string
	ImgSize      int
	MinConf      float64
	IntraThreads int
	PoolSize     int
	APIKey       string
	MaxBodyMB    int
	LogLevel     slog.Level
}

func getenv(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func getint(key string, def int) (int, error) {
	v := getenv(key, "")
	if v == "" {
		return def, nil
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil {
		return 0, fmt.Errorf("invalid %s=%q: %w", key, v, err)
	}
	return n, nil
}

func getfloat(key string, def float64) (float64, error) {
	v := getenv(key, "")
	if v == "" {
		return def, nil
	}
	f, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
	if err != nil {
		return 0, fmt.Errorf("invalid %s=%q: %w", key, v, err)
	}
	return f, nil
}

// Load parses the environment into a Config, applying the documented defaults.
func Load() (*Config, error) {
	c := &Config{
		Addr:        getenv("ADDR", ":8080"),
		ModelPath:   getenv("MODEL_PATH", "/models/yolo26n.onnx"),
		ModelURL:    getenv("MODEL_URL", ""),
		ModelSHA256: strings.ToLower(strings.TrimSpace(getenv("MODEL_SHA256", ""))),
		ORTLibPath:  getenv("ORT_LIB_PATH", "/usr/lib/libonnxruntime.so.1"),
		APIKey:      getenv("API_KEY", ""),
	}
	var err error
	if c.ImgSize, err = getint("IMG_SIZE", 640); err != nil {
		return nil, err
	}
	if c.MinConf, err = getfloat("MIN_CONF", 0.25); err != nil {
		return nil, err
	}
	if c.IntraThreads, err = getint("INTRA_THREADS", 0); err != nil {
		return nil, err
	}
	if c.PoolSize, err = getint("POOL_SIZE", 0); err != nil {
		return nil, err
	}
	if c.MaxBodyMB, err = getint("MAX_BODY_MB", 8); err != nil {
		return nil, err
	}
	// GOMAXPROCS(0) rather than NumCPU: it honours the container CPU limit
	// (cgroup quota), so `docker run --cpus 2` on a 32-core host sizes the
	// pool for 2 CPUs instead of 32.
	cpus := max(1, runtime.GOMAXPROCS(0))
	if c.PoolSize < 0 {
		return nil, fmt.Errorf("invalid POOL_SIZE=%d (must be 1..64, or 0 for auto)", c.PoolSize)
	}
	if c.PoolSize == 0 {
		c.PoolSize = min(cpus, 64)
	}
	switch lvl := strings.ToLower(strings.TrimSpace(getenv("LOG_LEVEL", "info"))); lvl {
	case "", "info":
		c.LogLevel = slog.LevelInfo
	case "debug":
		c.LogLevel = slog.LevelDebug
	case "warn", "warning":
		c.LogLevel = slog.LevelWarn
	case "error":
		c.LogLevel = slog.LevelError
	default:
		return nil, fmt.Errorf("invalid LOG_LEVEL=%q (must be debug/info/warn/error)", getenv("LOG_LEVEL", ""))
	}

	if c.ImgSize <= 0 || c.ImgSize > 2048 {
		return nil, fmt.Errorf("invalid IMG_SIZE=%d (must be 1..2048)", c.ImgSize)
	}
	if c.MinConf < 0 || c.MinConf > 1 || math.IsNaN(c.MinConf) || math.IsInf(c.MinConf, 0) {
		return nil, fmt.Errorf("invalid MIN_CONF=%v (must be 0..1)", c.MinConf)
	}
	if c.MaxBodyMB <= 0 || c.MaxBodyMB > 64 {
		return nil, fmt.Errorf("invalid MAX_BODY_MB=%d (must be 1..64)", c.MaxBodyMB)
	}
	if c.ModelSHA256 != "" {
		if len(c.ModelSHA256) != 64 {
			return nil, fmt.Errorf("invalid MODEL_SHA256: want 64 hex characters, got %d", len(c.ModelSHA256))
		}
		if _, err := hex.DecodeString(c.ModelSHA256); err != nil {
			return nil, fmt.Errorf("invalid MODEL_SHA256: %w", err)
		}
	}
	if c.IntraThreads == 0 {
		// Split the cores across sessions. Leaving 0 would let ORT give every
		// session all cores, oversubscribing the CPU POOL_SIZE times over.
		c.IntraThreads = max(1, cpus/c.PoolSize)
	}
	if c.IntraThreads < 0 {
		return nil, fmt.Errorf("invalid INTRA_THREADS=%d (must be >= 0)", c.IntraThreads)
	}
	if c.PoolSize > 64 {
		return nil, fmt.Errorf("invalid POOL_SIZE=%d (must be 1..64, or 0 for auto)", c.PoolSize)
	}
	return c, nil
}

// MaxBodyBytes returns the max request body size in bytes.
func (c *Config) MaxBodyBytes() int64 { return int64(c.MaxBodyMB) << 20 }
