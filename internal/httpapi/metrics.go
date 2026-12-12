package httpapi

import (
	"fmt"
	"io"
	"sort"
	"sync"
)

// metrics holds the small set of counters exposed on /metrics. Labels are
// limited to known paths so an arbitrary 404 cannot grow cardinality.
type metrics struct {
	mu         sync.Mutex
	requests   map[requestKey]uint64
	detections uint64
	inferSecs  float64
	rejections uint64
}

type requestKey struct {
	path   string
	status int
}

func (m *metrics) observeRequest(path string, status int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.requests == nil {
		m.requests = map[requestKey]uint64{}
	}
	m.requests[requestKey{metricPath(path), status}]++
}

func (m *metrics) observeDetect(detections int, inferMs float64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.detections += uint64(detections)
	m.inferSecs += inferMs / 1000
}

func (m *metrics) observeRejection() {
	m.mu.Lock()
	m.rejections++
	m.mu.Unlock()
}

// metricPath collapses unknown routes to "other" to keep label cardinality low.
func metricPath(path string) string {
	switch path {
	case "/health", "/ready", "/v1/models", "/v1/detect", "/metrics":
		return path
	default:
		return "other"
	}
}

func (m *metrics) write(w io.Writer, ready bool) {
	m.mu.Lock()
	type sample struct {
		key   requestKey
		count uint64
	}
	samples := make([]sample, 0, len(m.requests))
	for k, v := range m.requests {
		samples = append(samples, sample{k, v})
	}
	sort.Slice(samples, func(i, j int) bool {
		if samples[i].key.path != samples[j].key.path {
			return samples[i].key.path < samples[j].key.path
		}
		return samples[i].key.status < samples[j].key.status
	})
	detections, inferSecs, rejections := m.detections, m.inferSecs, m.rejections
	m.mu.Unlock()

	fmt.Fprintln(w, "# HELP yolo_api_requests_total HTTP requests by path and status.")
	fmt.Fprintln(w, "# TYPE yolo_api_requests_total counter")
	for _, s := range samples {
		fmt.Fprintf(w, "yolo_api_requests_total{path=%q,status=%q} %d\n", s.key.path, fmt.Sprint(s.key.status), s.count)
	}
	fmt.Fprintln(w, "# HELP yolo_api_detections_total Total detections returned.")
	fmt.Fprintln(w, "# TYPE yolo_api_detections_total counter")
	fmt.Fprintf(w, "yolo_api_detections_total %d\n", detections)
	fmt.Fprintln(w, "# HELP yolo_api_inference_seconds_total Cumulative ORT Session.Run time.")
	fmt.Fprintln(w, "# TYPE yolo_api_inference_seconds_total counter")
	fmt.Fprintf(w, "yolo_api_inference_seconds_total %s\n", formatFloat(inferSecs))
	fmt.Fprintln(w, "# HELP yolo_api_rejections_total Requests rejected for load shedding.")
	fmt.Fprintln(w, "# TYPE yolo_api_rejections_total counter")
	fmt.Fprintf(w, "yolo_api_rejections_total %d\n", rejections)
	fmt.Fprintln(w, "# HELP yolo_api_ready Whether the model is loaded and ready.")
	fmt.Fprintln(w, "# TYPE yolo_api_ready gauge")
	readyV := 0
	if ready {
		readyV = 1
	}
	fmt.Fprintf(w, "yolo_api_ready %d\n", readyV)
}

func formatFloat(v float64) string {
	return fmt.Sprintf("%.6f", v)
}
