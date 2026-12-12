# Custom models

Put additional YOLO `.onnx` files here. They are ignored by git and mounted
read-only at `/models_custom` by `docker-compose.yml`; select one with
`MODEL_PATH=/models_custom/<name>.onnx`.

The baked `models/yolo26n.onnx` stays at `/models`; never mount over
`/models`, which would hide it.
