# Image Recognition API in Go using TensorFlow

<p align="center">
  <img src="./cover.jpg"/>
</p>

This is the underlying code for article [Build an Image Recognition API with Go and TensorFlow](https://outcrawl.com/image-recognition-api-go-tensorflow).

## Running the service

Build the image.

```
$ docker build -t localhost/recognition .
```

Run service in a container.

```
$ docker run -p 8080:8080 --rm localhost/recognition
```

Call the service.

```
$ curl localhost:8080/recognize -F 'image=@./cat.jpg'
{
  "filename": "cat.jpg",
  "labels": [
    { "label": "tabby", "probability": 0.45087516 },
    { "label": "Egyptian cat", "probability": 0.26096493 },
    { "label": "tiger cat", "probability": 0.23208225 },
    { "label": "lynx", "probability": 0.050698064 },
    { "label": "grey fox", "probability": 0.0019019963 }
  ]
}
```

## Custom models

Place a JSON config at `/model/model.json` or point `MODEL_CONFIG` at it. Example:

```json
{
  "model_path": "/model/flowers_graph.pb",
  "labels_path": "/model/flowers_labels.txt",
  "input_tensor_name": "Mul",
  "output_tensor_name": "final_result:0",
  "input_width": 224,
  "input_height": 224,
  "input_mean": 128,
  "input_scale": 128
}
```

If the config file is missing, the service falls back to the original Inception defaults.

To switch models at runtime, POST to `/reload` with an optional `config_path`:

```bash
curl -X POST localhost:8080/reload -H 'Content-Type: application/json' -d '{"config_path":"/model/model.json"}'
```

If the reload fails, the server keeps serving the previously active model.
