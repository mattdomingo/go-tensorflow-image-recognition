//go:build tensorflow
// +build tensorflow

package main

import (
	"io/ioutil"
	"os"
	"path/filepath"
	"testing"
)

func TestLoadModelConfigAppliesDefaults(t *testing.T) {
	dir, err := ioutil.TempDir("", "model-test")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "model.json")
	if err := ioutil.WriteFile(path, []byte(`{"model_path":"/tmp/custom.pb"}`), 0600); err != nil {
		t.Fatal(err)
	}

	cfg, err := loadModelConfig(path)
	if err != nil {
		t.Fatal(err)
	}

	if cfg.ModelPath != "/tmp/custom.pb" {
		t.Fatalf("unexpected model path: %q", cfg.ModelPath)
	}
	if cfg.InputWidth != 224 || cfg.InputHeight != 224 {
		t.Fatalf("defaults were not applied: %#v", cfg)
	}
	if cfg.InputTensorName != "input" || cfg.OutputTensorName != "output" {
		t.Fatalf("unexpected tensor defaults: %#v", cfg)
	}
}
