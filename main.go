package main

import (
	"encoding/json"
	"fmt"
	"io"
	"io/ioutil"
	"log"
	"net/http"
	"runtime/debug"

	"github.com/julienschmidt/httprouter"
	tf "github.com/tensorflow/tensorflow/tensorflow/go"
	"github.com/tinrab/go-tensorflow-image-recognition/prediction"
)

type ClassifyResult struct {
	Filename             string                   `json:"filename"`
	Model                ModelSummary             `json:"model"`
	InputTensor          TensorSummary            `json:"input_tensor"`
	OutputTensor         TensorSummary            `json:"output_tensor"`
	OutputInterpretation string                   `json:"output_interpretation"`
	ClassCount           int                      `json:"class_count"`
	LabelCount           int                      `json:"label_count"`
	Labels               []prediction.LabelResult `json:"labels"`
}

func main() {
	model, err := loadModel()
	if err != nil {
		log.Printf("startup model load failed: %v", err)
	} else {
		activateModel(model)
		log.Printf("startup model active: %s", modelSummaryString(model))
	}

	r := httprouter.New()
	r.POST("/recognize", recognizeHandler)
	r.POST("/reload", reloadHandler)

	fmt.Println("Listening on port 8080...")
	log.Fatal(http.ListenAndServe(":8080", r))
}

type reloadRequest struct {
	ConfigPath string `json:"config_path"`
}

type reloadResponse struct {
	ConfigPath string       `json:"config_path"`
	ModelPath  string       `json:"model_path"`
	Model      ModelSummary `json:"model"`
	Status     string       `json:"status"`
}

type errorResponse struct {
	Error       string        `json:"error"`
	ActiveModel *ModelSummary `json:"active_model"`
	ModelState  string        `json:"model_state,omitempty"`
}

type outputParseErrorResponse struct {
	Error              string        `json:"error"`
	ActiveModel        *ModelSummary `json:"active_model"`
	OutputTensor       TensorSummary `json:"output_tensor"`
	LabelCount         int           `json:"label_count"`
	ExpectedClassCount *int          `json:"expected_class_count,omitempty"`
	ClassCount         int           `json:"class_count,omitempty"`
	Interpretation     string        `json:"interpretation"`
	Reason             string        `json:"reason"`
}

func recognizeHandler(w http.ResponseWriter, r *http.Request, _ httprouter.Params) {
	defer recoverRequest(w, "recognize")

	modelMu.RLock()
	model := activeModel
	if model == nil {
		modelMu.RUnlock()
		log.Printf("recognize request rejected: no active model")
		responseJSONWithCode(w, http.StatusServiceUnavailable, errorResponse{
			Error:      "Model is not loaded",
			ModelState: "unavailable",
		})
		return
	}
	defer modelMu.RUnlock()

	imageFile, header, err := r.FormFile("image")
	if err != nil {
		responseError(w, "Could not read image", http.StatusBadRequest)
		return
	}
	defer imageFile.Close()

	imageData, err := ioutil.ReadAll(imageFile)
	if err != nil {
		log.Printf("read image %q: %v", header.Filename, err)
		responseError(w, "Could not read image", http.StatusBadRequest)
		return
	}

	tensor, err := makeTensorFromImage(imageData, model.Config)
	if err != nil {
		log.Printf("unable to make tensor for %q: %v", header.Filename, err)
		responseError(w, "Invalid image", http.StatusBadRequest)
		return
	}

	output, err := model.Session.Run(
		map[tf.Output]*tf.Tensor{
			model.Input: tensor,
		},
		[]tf.Output{
			model.Output,
		},
		nil,
	)
	if err != nil {
		log.Printf("could not run inference for %q: %v", header.Filename, err)
		responseError(w, "Could not run inference", http.StatusInternalServerError)
		return
	}

	parsed, err := prediction.ParseProbabilities(output[0].Value(), output[0].Shape(), len(model.Labels))
	if err != nil {
		if parseErr, ok := err.(*prediction.OutputParseError); ok {
			outputSummary := tensorSummary(output[0])
			log.Printf("invalid output tensor for %q model=%s output=%s: %v",
				header.Filename, modelSummaryString(model), summaryString(outputSummary), err)
			responseJSONWithCode(w, http.StatusInternalServerError, outputParseErrorResponse{
				Error:              "Could not interpret model output",
				ActiveModel:        modelSummaryPtr(model),
				OutputTensor:       outputSummary,
				LabelCount:         len(model.Labels),
				ExpectedClassCount: parseErr.ExpectedClassCount,
				ClassCount:         parseErr.ClassCount,
				Interpretation:     parseErr.Interpretation,
				Reason:             parseErr.Reason,
			})
			return
		}
		log.Printf("invalid output tensor for %q: %v", header.Filename, err)
		responseError(w, "Could not interpret model output", http.StatusInternalServerError)
		return
	}

	inputSummary := tensorSummary(tensor)
	outputSummary := tensorSummary(output[0])
	log.Printf("recognize ok file=%q model=%s input_tensor=%s output_tensor=%s labels=%d classes=%d",
		header.Filename, modelSummaryString(model), summaryString(inputSummary), summaryString(outputSummary), len(model.Labels), parsed.ClassCount)

	responseJSON(w, ClassifyResult{
		Filename:             header.Filename,
		Model:                model.Summary(),
		InputTensor:          inputSummary,
		OutputTensor:         outputSummary,
		OutputInterpretation: parsed.Interpretation,
		ClassCount:           parsed.ClassCount,
		LabelCount:           parsed.LabelCount,
		Labels:               prediction.RankedLabels(model.Labels, parsed.Probabilities),
	})
}

func reloadHandler(w http.ResponseWriter, r *http.Request, _ httprouter.Params) {
	defer recoverRequest(w, "reload")

	var req reloadRequest
	if r.Body != nil {
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil && err != io.EOF {
			responseError(w, "Invalid reload request", http.StatusBadRequest)
			return
		}
	}

	model, err := reloadModel(req.ConfigPath)
	if err != nil {
		modelMu.RLock()
		current := activeModel
		modelMu.RUnlock()
		log.Printf("reload failed for %q active=%s: %v", req.ConfigPath, modelSummaryString(current), err)
		responseJSONWithCode(w, http.StatusInternalServerError, errorResponse{
			Error:       "Reload failed",
			ActiveModel: modelSummaryPtr(current),
		})
		return
	}

	log.Printf("reload ok active model: %s", modelSummaryString(model))
	responseJSON(w, reloadResponse{
		ConfigPath: model.ConfigPath,
		ModelPath:  model.Config.ModelPath,
		Model:      model.Summary(),
		Status:     "reloaded",
	})
}

func recoverRequest(w http.ResponseWriter, scope string) {
	if rec := recover(); rec != nil {
		log.Printf("panic in %s handler: %v\n%s", scope, rec, debug.Stack())
		responseError(w, "Internal server error", http.StatusInternalServerError)
	}
}

func modelSummaryPtr(model *Model) *ModelSummary {
	if model == nil {
		return nil
	}
	summary := model.Summary()
	return &summary
}

func modelSummaryString(model *Model) string {
	if model == nil {
		return "none"
	}
	return fmt.Sprintf("config=%s model=%s input=%s output=%s",
		model.ConfigPath, model.Config.ModelPath, model.Config.InputTensorName, model.Config.OutputTensorName)
}

func tensorSummary(tensor *tf.Tensor) TensorSummary {
	if tensor == nil {
		return TensorSummary{}
	}
	value := tensor.Value()
	return TensorSummary{
		Type:  fmt.Sprintf("%T", value),
		Shape: append([]int64(nil), tensor.Shape()...),
	}
}

func summaryString(summary TensorSummary) string {
	return fmt.Sprintf("type=%s shape=%v", summary.Type, summary.Shape)
}
