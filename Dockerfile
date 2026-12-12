# syntax=docker/dockerfile:1
# NVR Vision API — multi-stage build (SPEC §7).
# Bakes ONLY yolo26n; mount yolo26s via ./models_custom + MODEL_PATH.
# ORT comes from Alpine (musl-native .so, no glibc shim needed).
# Stable (3.24) only carries ORT 1.24.x, so the runtime rides edge to track
# latest. The edge digest and the ORT package version are pinned so a moving
# edge cannot silently break ortAPIVersion = 23 or libonnxruntime.so.1.

FROM golang:1.27-alpine AS builder
RUN apk add --no-cache ca-certificates
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -o /out/server ./cmd/server

FROM alpine:edge@sha256:2dea97a48e36f00d50cb2bb9dda99384da355affd1e2041e85dcf20321d9cc83 AS runtime
RUN apk add --no-cache \
      onnxruntime=1.30.0-r0 \
      ca-certificates libstdc++ libgomp \
 && adduser -D -u 10001 app \
 && mkdir -p /models /app && chown app:app /models /app
COPY --from=builder --chown=app:app /out/server /app/server
# Bake ONLY the n model (keeps the image small); mount yolo26s separately.
COPY --chown=app:app models/yolo26n.onnx /models/yolo26n.onnx
# Sample snapshot for the startup smoke detection (see smokeDetect).
COPY --chown=app:app tests/testdata/bus.jpg /app/smoke.jpg
USER app
ENV ADDR=:8080 \
    MODEL_PATH=/models/yolo26n.onnx \
    ORT_LIB_PATH=/usr/lib/libonnxruntime.so.1 \
    IMG_SIZE=640 \
    MIN_CONF=0.25 \
    INTRA_THREADS=0 \
    POOL_SIZE=0 \
    MAX_BODY_MB=8 \
    LOG_LEVEL=info
EXPOSE 8080
# Probe readiness, not liveness: a model that never loaded must make the
# container unhealthy, and the loader exits non-zero after its retry budget
# so restart: unless-stopped can act. start-period covers the first load,
# model download and smoke inference.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD wget -qO- http://127.0.0.1:8080/ready | grep -q '"ready":true'
ENTRYPOINT ["/app/server"]
