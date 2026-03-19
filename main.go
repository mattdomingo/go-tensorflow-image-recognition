package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"io/ioutil"
	"log"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"

	"github.com/julienschmidt/httprouter"
	tf "github.com/tensorflow/tensorflow/tensorflow/go"
)

type ClassifyResult struct {
	Filename string        `json:"filename"`
	Labels   []LabelResult `json:"labels"`
}

type LabelResult struct {
	Label       string  `json:"label"`
	Probability float32 `json:"probability"`
}

var (
	modelMu      sync.RWMutex
	graphModel   *tf.Graph
	sessionModel *tf.Session
	labels       []string
	modelConfig  *ModelConfig
	// Preprocessing sessions are built once per model config and reused.
	// They depend on InputHeight/InputWidth/InputMean/InputStd, so they
	// must be rebuilt and swapped atomically when the model changes.
	prepJPEG *preprocSession
	prepPNG  *preprocSession
)

func main() {
	cfg, err := loadModelConfig("/model/config.json")
	if err != nil {
		if !os.IsNotExist(err) {
			log.Fatalf("Failed to load model config: %v", err)
		}
		log.Println("No /model/config.json found, using Inception defaults")
		cfg = defaultModelConfig()
	}

	if err := loadModel(cfg); err != nil {
		log.Fatalf("Failed to load model: %v", err)
	}

	r := httprouter.New()
	r.POST("/recognize", recognizeHandler)
	r.POST("/reload", reloadHandler)

	fmt.Println("Listening on port 8080...")
	log.Fatal(http.ListenAndServe(":8080", r))
}

func loadModel(cfg *ModelConfig) error {
	// Build all state in locals first. Globals are only updated after every
	// step succeeds — a partial failure never corrupts the live model state.
	modelBytes, err := ioutil.ReadFile(cfg.ModelPath)
	if err != nil {
		return fmt.Errorf("read model %q: %v", cfg.ModelPath, err)
	}

	newGraph := tf.NewGraph()
	if err := newGraph.Import(modelBytes, ""); err != nil {
		return fmt.Errorf("import graph: %v", err)
	}

	newSession, err := tf.NewSession(newGraph, nil)
	if err != nil {
		return fmt.Errorf("create session: %v", err)
	}

	labelsFile, err := os.Open(cfg.LabelsPath)
	if err != nil {
		newSession.Close()
		return fmt.Errorf("open labels %q: %v", cfg.LabelsPath, err)
	}
	defer labelsFile.Close()

	var newLabels []string
	scanner := bufio.NewScanner(labelsFile)
	for scanner.Scan() {
		newLabels = append(newLabels, scanner.Text())
	}
	if err := scanner.Err(); err != nil {
		newSession.Close()
		return fmt.Errorf("read labels: %v", err)
	}

	// Build preprocessing sessions once. These depend on the config dimensions
	// and normalization values, so they must be rebuilt whenever the model
	// changes. Building them here (not per-request) eliminates the intermittent
	// "create session" failures caused by exhausting TF's resource tracking.
	newPrepJPEG, err := newPreprocSession("jpeg", cfg)
	if err != nil {
		newSession.Close()
		return fmt.Errorf("build JPEG preprocessing: %v", err)
	}
	newPrepPNG, err := newPreprocSession("png", cfg)
	if err != nil {
		newSession.Close()
		newPrepJPEG.close()
		return fmt.Errorf("build PNG preprocessing: %v", err)
	}

	// Atomically swap in the new model state, closing old sessions.
	modelMu.Lock()
	defer modelMu.Unlock()
	if sessionModel != nil {
		sessionModel.Close()
	}
	prepJPEG.close()
	prepPNG.close()
	graphModel = newGraph
	sessionModel = newSession
	labels = newLabels
	modelConfig = cfg
	prepJPEG = newPrepJPEG
	prepPNG = newPrepPNG
	return nil
}

func recognizeHandler(w http.ResponseWriter, r *http.Request, _ httprouter.Params) {
	defer func() {
		if rec := recover(); rec != nil {
			log.Printf("panic in recognizeHandler: %v", rec)
			responseError(w, "internal server error", http.StatusInternalServerError)
		}
	}()

	imageFile, header, err := r.FormFile("image")
	if err != nil {
		responseError(w, "Could not read image", http.StatusBadRequest)
		return
	}
	defer imageFile.Close()

	parts := strings.Split(header.Filename, ".")
	ext := strings.ToLower(parts[len(parts)-1])

	var imageBuffer bytes.Buffer
	if _, err := io.Copy(&imageBuffer, imageFile); err != nil {
		responseError(w, "Failed to read image data", http.StatusBadRequest)
		return
	}

	// Snapshot the full model state under a single read lock so all fields
	// are consistent — a concurrent reload can't partially update them.
	modelMu.RLock()
	cfg := modelConfig
	graph := graphModel
	session := sessionModel
	lbls := labels
	pJ := prepJPEG
	pP := prepPNG
	modelMu.RUnlock()

	if session == nil || graph == nil || pJ == nil || pP == nil {
		responseError(w, "Model not loaded", http.StatusServiceUnavailable)
		return
	}

	prep := pJ
	if ext == "png" {
		prep = pP
	}

	tensor, err := makeTensorFromImage(&imageBuffer, prep)
	if err != nil {
		log.Printf("makeTensorFromImage: %v", err)
		responseError(w, "Invalid image", http.StatusBadRequest)
		return
	}

	inputOp := graph.Operation(cfg.InputTensor)
	if inputOp == nil {
		log.Printf("input tensor %q not found in graph", cfg.InputTensor)
		responseError(w, "Model configuration error: input tensor not found", http.StatusInternalServerError)
		return
	}
	outputOp := graph.Operation(cfg.OutputTensor)
	if outputOp == nil {
		log.Printf("output tensor %q not found in graph", cfg.OutputTensor)
		responseError(w, "Model configuration error: output tensor not found", http.StatusInternalServerError)
		return
	}

	output, err := session.Run(
		map[tf.Output]*tf.Tensor{
			inputOp.Output(0): tensor,
		},
		[]tf.Output{
			outputOp.Output(0),
		},
		nil)
	if err != nil {
		log.Printf("session.Run: %v", err)
		responseError(w, "Could not run inference", http.StatusInternalServerError)
		return
	}

	if len(output) == 0 {
		responseError(w, "Model returned no output", http.StatusInternalServerError)
		return
	}

	probabilities, ok := output[0].Value().([][]float32)
	if !ok || len(probabilities) == 0 {
		log.Printf("unexpected output type: %T", output[0].Value())
		responseError(w, "Unexpected model output format", http.StatusInternalServerError)
		return
	}

	responseJSON(w, ClassifyResult{
		Filename: header.Filename,
		Labels:   findBestLabels(probabilities[0], lbls),
	})
}

// reloadHandler swaps the active model at runtime without restarting the server.
//
// The request body is optional JSON:
//
//	{"config_path": "/model/flowers_config.json"}
//
// If omitted or if config_path is empty, reloads from /model/config.json.
// Requests in flight continue using the old model until they complete;
// new requests see the new model immediately after the swap.
func reloadHandler(w http.ResponseWriter, r *http.Request, _ httprouter.Params) {
	defer func() {
		if rec := recover(); rec != nil {
			log.Printf("panic in reloadHandler: %v", rec)
			responseError(w, "internal server error", http.StatusInternalServerError)
		}
	}()

	configPath := "/model/config.json"
	if r.ContentLength > 0 {
		var body struct {
			ConfigPath string `json:"config_path"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			responseError(w, "invalid request body", http.StatusBadRequest)
			return
		}
		if body.ConfigPath != "" {
			configPath = body.ConfigPath
		}
	}

	cfg, err := loadModelConfig(configPath)
	if err != nil {
		log.Printf("reload: loadModelConfig(%q): %v", configPath, err)
		responseError(w, fmt.Sprintf("failed to read config: %v", err), http.StatusBadRequest)
		return
	}

	if err := loadModel(cfg); err != nil {
		log.Printf("reload: loadModel: %v", err)
		responseError(w, fmt.Sprintf("failed to load model: %v", err), http.StatusInternalServerError)
		return
	}

	modelMu.RLock()
	activeCfg := modelConfig
	labelCount := len(labels)
	modelMu.RUnlock()

	log.Printf("reload: loaded %q (%d labels)", activeCfg.ModelPath, labelCount)
	responseJSON(w, map[string]interface{}{
		"model":  activeCfg.ModelPath,
		"labels": labelCount,
	})
}

type ByProbability []LabelResult

func (a ByProbability) Len() int           { return len(a) }
func (a ByProbability) Swap(i, j int)      { a[i], a[j] = a[j], a[i] }
func (a ByProbability) Less(i, j int) bool { return a[i].Probability > a[j].Probability }

func findBestLabels(probabilities []float32, lbls []string) []LabelResult {
	var resultLabels []LabelResult
	for i, p := range probabilities {
		if i >= len(lbls) {
			break
		}
		resultLabels = append(resultLabels, LabelResult{Label: lbls[i], Probability: p})
	}
	sort.Sort(ByProbability(resultLabels))
	n := 5
	if len(resultLabels) < n {
		n = len(resultLabels)
	}
	return resultLabels[:n]
}
