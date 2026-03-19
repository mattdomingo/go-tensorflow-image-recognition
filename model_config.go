package main

import (
	"encoding/json"
	"fmt"
	"os"
)

// ModelConfig holds configuration for a TensorFlow model.
type ModelConfig struct {
	ModelPath    string  `json:"model_path"`
	LabelsPath   string  `json:"labels_path"`
	InputTensor  string  `json:"input_tensor"`
	OutputTensor string  `json:"output_tensor"`
	InputHeight  int32   `json:"input_height"`
	InputWidth   int32   `json:"input_width"`
	InputMean    float32 `json:"input_mean"`
	InputStd     float32 `json:"input_std"`
}

func defaultModelConfig() *ModelConfig {
	return &ModelConfig{
		ModelPath:    "/model/tensorflow_inception_graph.pb",
		LabelsPath:   "/model/imagenet_comp_graph_label_strings.txt",
		InputTensor:  "input",
		OutputTensor: "output",
		InputHeight:  224,
		InputWidth:   224,
		InputMean:    117.0,
		InputStd:     1.0,
	}
}

// validate returns an error describing the first invalid field it finds.
// Called after JSON decode so that a partial config (which inherits defaults
// for omitted fields) is still checked against the merged result.
func (cfg *ModelConfig) validate() error {
	if cfg.ModelPath == "" {
		return fmt.Errorf("model_path must not be empty")
	}
	if cfg.LabelsPath == "" {
		return fmt.Errorf("labels_path must not be empty")
	}
	if cfg.InputTensor == "" {
		return fmt.Errorf("input_tensor must not be empty")
	}
	if cfg.OutputTensor == "" {
		return fmt.Errorf("output_tensor must not be empty")
	}
	if cfg.InputHeight <= 0 {
		return fmt.Errorf("input_height must be > 0, got %d", cfg.InputHeight)
	}
	if cfg.InputWidth <= 0 {
		return fmt.Errorf("input_width must be > 0, got %d", cfg.InputWidth)
	}
	// input_std == 0 causes division by zero in the preprocessing graph.
	// TF does not error; it silently produces +Inf for every pixel, making
	// every prediction garbage without any log output.
	if cfg.InputStd == 0 {
		return fmt.Errorf("input_std must not be 0 (would cause division by zero in preprocessing)")
	}
	return nil
}

// loadModelConfig reads and parses the config file at path. It always returns
// an error if the file does not exist — callers that want a startup fallback
// should handle os.IsNotExist themselves (see main).
func loadModelConfig(path string) (*ModelConfig, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	cfg := defaultModelConfig()
	if err := json.NewDecoder(f).Decode(cfg); err != nil {
		return nil, fmt.Errorf("invalid config %q: %v", path, err)
	}
	if err := cfg.validate(); err != nil {
		return nil, fmt.Errorf("invalid config %q: %v", path, err)
	}
	return cfg, nil
}
