package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io/ioutil"
	"log"
	"os"
	"strconv"
	"strings"
	"sync"

	tf "github.com/tensorflow/tensorflow/tensorflow/go"
)

const defaultModelConfigPath = "/model/model.json"

type ModelConfig struct {
	ModelPath        string  `json:"model_path"`
	LabelsPath       string  `json:"labels_path"`
	InputTensorName  string  `json:"input_tensor_name"`
	OutputTensorName string  `json:"output_tensor_name"`
	InputWidth       int     `json:"input_width"`
	InputHeight      int     `json:"input_height"`
	InputMean        float32 `json:"input_mean"`
	InputScale       float32 `json:"input_scale"`
}

type Model struct {
	ConfigPath string
	Config     ModelConfig
	Graph      *tf.Graph
	Session    *tf.Session
	Input      tf.Output
	Output     tf.Output
	Labels     []string
}

type ModelSummary struct {
	ConfigPath       string  `json:"config_path"`
	ModelPath        string  `json:"model_path"`
	LabelsPath       string  `json:"labels_path,omitempty"`
	InputTensorName  string  `json:"input_tensor_name"`
	OutputTensorName string  `json:"output_tensor_name"`
	InputWidth       int     `json:"input_width"`
	InputHeight      int     `json:"input_height"`
	InputMean        float32 `json:"input_mean"`
	InputScale       float32 `json:"input_scale"`
}

type TensorSummary struct {
	Type  string  `json:"type"`
	Shape []int64 `json:"shape"`
}

var (
	modelMu     sync.RWMutex
	reloadMu    sync.Mutex
	activeModel *Model
)

func defaultModelConfig() ModelConfig {
	return ModelConfig{
		ModelPath:        "/model/tensorflow_inception_graph.pb",
		LabelsPath:       "/model/imagenet_comp_graph_label_strings.txt",
		InputTensorName:  "input",
		OutputTensorName: "output",
		InputWidth:       224,
		InputHeight:      224,
		InputMean:        117,
		InputScale:       1,
	}
}

func loadModelConfig(path string) (ModelConfig, error) {
	cfg := defaultModelConfig()
	if path == "" {
		return cfg, nil
	}

	data, err := ioutil.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return cfg, nil
		}
		return ModelConfig{}, fmt.Errorf("read model config %q: %v", path, err)
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return ModelConfig{}, fmt.Errorf("parse model config %q: %v", path, err)
	}
	cfg.applyDefaults()
	return cfg, nil
}

func modelConfigPathFromEnv() string {
	configPath := os.Getenv("MODEL_CONFIG")
	if configPath == "" {
		configPath = os.Getenv("MODEL_CONFIG_PATH")
	}
	if configPath == "" {
		configPath = defaultModelConfigPath
	}
	return configPath
}

func (c *ModelConfig) applyDefaults() {
	def := defaultModelConfig()
	if c.ModelPath == "" {
		c.ModelPath = def.ModelPath
	}
	if c.LabelsPath == "" {
		c.LabelsPath = def.LabelsPath
	}
	if c.InputTensorName == "" {
		c.InputTensorName = def.InputTensorName
	}
	if c.OutputTensorName == "" {
		c.OutputTensorName = def.OutputTensorName
	}
	if c.InputWidth <= 0 {
		c.InputWidth = def.InputWidth
	}
	if c.InputHeight <= 0 {
		c.InputHeight = def.InputHeight
	}
	if c.InputScale == 0 {
		c.InputScale = def.InputScale
	}
}

func loadModel() (*Model, error) {
	return buildModel(modelConfigPathFromEnv())
}

func buildModel(configPath string) (*Model, error) {
	if configPath == "" {
		configPath = modelConfigPathFromEnv()
	}
	cfg, err := loadModelConfig(configPath)
	if err != nil {
		return nil, err
	}

	modelBytes, err := ioutil.ReadFile(cfg.ModelPath)
	if err != nil {
		return nil, fmt.Errorf("read model graph %q: %v", cfg.ModelPath, err)
	}

	graph := tf.NewGraph()
	if err := graph.Import(modelBytes, ""); err != nil {
		return nil, fmt.Errorf("import model graph %q: %v", cfg.ModelPath, err)
	}

	session, err := tf.NewSession(graph, nil)
	if err != nil {
		return nil, fmt.Errorf("create tensorflow session: %v", err)
	}

	input, err := resolveTensorOutput(graph, cfg.InputTensorName)
	if err != nil {
		session.Close()
		return nil, err
	}
	output, err := resolveTensorOutput(graph, cfg.OutputTensorName)
	if err != nil {
		session.Close()
		return nil, err
	}

	labels, err := loadLabels(cfg.LabelsPath)
	if err != nil {
		session.Close()
		return nil, err
	}

	model := &Model{
		ConfigPath: configPath,
		Config:     cfg,
		Graph:      graph,
		Session:    session,
		Input:      input,
		Output:     output,
		Labels:     labels,
	}

	return model, nil
}

func (m *Model) Summary() ModelSummary {
	if m == nil {
		return ModelSummary{}
	}
	return ModelSummary{
		ConfigPath:       m.ConfigPath,
		ModelPath:        m.Config.ModelPath,
		LabelsPath:       m.Config.LabelsPath,
		InputTensorName:  m.Config.InputTensorName,
		OutputTensorName: m.Config.OutputTensorName,
		InputWidth:       m.Config.InputWidth,
		InputHeight:      m.Config.InputHeight,
		InputMean:        m.Config.InputMean,
		InputScale:       m.Config.InputScale,
	}
}

func (m *Model) Close() {
	if m == nil || m.Session == nil {
		return
	}
	if err := m.Session.Close(); err != nil {
		log.Printf("close tensorflow session for %q: %v", m.ConfigPath, err)
	}
}

func activateModel(model *Model) {
	modelMu.Lock()
	oldModel := activeModel
	activeModel = model
	modelMu.Unlock()

	if oldModel != nil {
		oldModel.Close()
	}
}

func reloadModel(configPath string) (*Model, error) {
	reloadMu.Lock()
	defer reloadMu.Unlock()

	model, err := buildModel(configPath)
	if err != nil {
		return nil, err
	}
	activateModel(model)
	return model, nil
}

func currentModel() (*Model, error) {
	modelMu.RLock()
	defer modelMu.RUnlock()
	if activeModel == nil {
		return nil, errors.New("model is not loaded")
	}
	return activeModel, nil
}

func resolveTensorOutput(graph *tf.Graph, tensorName string) (tf.Output, error) {
	if tensorName == "" {
		return tf.Output{}, errors.New("tensor name is empty")
	}

	opName := tensorName
	index := 0
	if strings.Contains(tensorName, ":") {
		parts := strings.Split(tensorName, ":")
		if len(parts) != 2 || parts[0] == "" {
			return tf.Output{}, fmt.Errorf("invalid tensor name %q", tensorName)
		}
		opName = parts[0]
		parsedIndex, err := strconv.Atoi(parts[1])
		if err != nil {
			return tf.Output{}, fmt.Errorf("invalid tensor index in %q: %v", tensorName, err)
		}
		index = parsedIndex
	}

	operation := graph.Operation(opName)
	if operation == nil {
		return tf.Output{}, fmt.Errorf("operation %q not found in graph", opName)
	}
	return operation.Output(index), nil
}

func loadLabels(path string) ([]string, error) {
	if path == "" {
		return nil, nil
	}

	file, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("open labels file %q: %v", path, err)
	}
	defer file.Close()

	var labels []string
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		label := strings.TrimSpace(scanner.Text())
		if label != "" {
			labels = append(labels, label)
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("read labels file %q: %v", path, err)
	}
	return labels, nil
}
