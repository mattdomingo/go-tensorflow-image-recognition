package prediction

import (
	"fmt"
	"reflect"
	"sort"
)

type LabelResult struct {
	Label       string  `json:"label"`
	Probability float32 `json:"probability"`
}

type ParsedOutput struct {
	Probabilities  []float32
	ClassCount     int
	LabelCount     int
	Interpretation string
}

type OutputParseError struct {
	OutputType         string  `json:"output_type"`
	OutputShape        []int64 `json:"output_shape"`
	ExpectedClassCount *int    `json:"expected_class_count,omitempty"`
	ClassCount         int     `json:"class_count,omitempty"`
	Interpretation     string  `json:"interpretation"`
	Reason             string  `json:"reason"`
}

func (e *OutputParseError) Error() string {
	if e == nil {
		return "invalid output tensor"
	}
	return fmt.Sprintf("%s: %s (type=%s shape=%v class_count=%d expected=%v)",
		e.Interpretation, e.Reason, e.OutputType, e.OutputShape, e.ClassCount, e.ExpectedClassCount)
}

func ParseProbabilities(value interface{}, shape []int64, labelCount int) (*ParsedOutput, error) {
	outputType := outputTypeString(value)
	interpretation := interpretShape(shape)
	classCount, err := deriveClassCount(shape)
	if err != nil {
		return nil, &OutputParseError{
			OutputType:         outputType,
			OutputShape:        append([]int64(nil), shape...),
			ExpectedClassCount: expectedCountPtr(labelCount),
			Interpretation:     interpretation,
			Reason:             err.Error(),
		}
	}

	if labelCount > classCount {
		return nil, &OutputParseError{
			OutputType:         outputType,
			OutputShape:        append([]int64(nil), shape...),
			ExpectedClassCount: expectedCountPtr(labelCount),
			ClassCount:         classCount,
			Interpretation:     interpretation,
			Reason:             fmt.Sprintf("label count %d exceeds output class count %d", labelCount, classCount),
		}
	}

	probabilities, err := flattenNumeric(value)
	if err != nil {
		return nil, &OutputParseError{
			OutputType:         outputType,
			OutputShape:        append([]int64(nil), shape...),
			ExpectedClassCount: expectedCountPtr(labelCount),
			ClassCount:         classCount,
			Interpretation:     interpretation,
			Reason:             err.Error(),
		}
	}

	if len(probabilities) != classCount {
		return nil, &OutputParseError{
			OutputType:         outputType,
			OutputShape:        append([]int64(nil), shape...),
			ExpectedClassCount: expectedCountPtr(labelCount),
			ClassCount:         classCount,
			Interpretation:     interpretation,
			Reason:             fmt.Sprintf("flattened %d values, expected %d from shape", len(probabilities), classCount),
		}
	}

	return &ParsedOutput{
		Probabilities:  probabilities,
		ClassCount:     classCount,
		LabelCount:     labelCount,
		Interpretation: interpretation,
	}, nil
}

func RankedLabels(labels []string, probabilities []float32) []LabelResult {
	if len(probabilities) == 0 {
		return nil
	}

	resultLabels := make([]LabelResult, 0, len(probabilities))
	for i, probability := range probabilities {
		label := fmt.Sprintf("class_%d", i)
		if i < len(labels) && labels[i] != "" {
			label = labels[i]
		}
		resultLabels = append(resultLabels, LabelResult{
			Label:       label,
			Probability: probability,
		})
	}

	sort.Slice(resultLabels, func(i, j int) bool {
		return resultLabels[i].Probability > resultLabels[j].Probability
	})
	if len(resultLabels) > 5 {
		resultLabels = resultLabels[:5]
	}
	return resultLabels
}

func interpretShape(shape []int64) string {
	if len(shape) == 0 {
		return "scalar output"
	}
	if len(shape) == 1 {
		return "rank-1 vector"
	}
	if len(shape) == 2 {
		if shape[0] == 1 {
			return "rank-2 batch=1 vector"
		}
		if shape[1] == 1 {
			return "rank-2 column vector"
		}
		return "rank-2 matrix"
	}
	return "singleton-dimension flattening"
}

func deriveClassCount(shape []int64) (int, error) {
	if len(shape) == 0 {
		return 0, fmt.Errorf("rank-0 tensors cannot be interpreted as a probability vector")
	}

	classCount := 1
	nonSingletonDims := 0
	for _, dim := range shape {
		if dim <= 0 {
			return 0, fmt.Errorf("tensor has invalid dimension %d", dim)
		}
		if dim > 1 {
			nonSingletonDims++
			maxInt := int(^uint(0) >> 1)
			if classCount > maxInt/int(dim) {
				return 0, fmt.Errorf("tensor class count overflows int")
			}
			classCount *= int(dim)
		}
	}

	if nonSingletonDims != 1 {
		return 0, fmt.Errorf("tensor has %d non-singleton dimensions", nonSingletonDims)
	}

	return classCount, nil
}

func flattenNumeric(value interface{}) ([]float32, error) {
	if value == nil {
		return nil, fmt.Errorf("tensor value is nil")
	}

	var result []float32
	if err := walkNumeric(reflect.ValueOf(value), &result); err != nil {
		return nil, err
	}
	return result, nil
}

func walkNumeric(v reflect.Value, result *[]float32) error {
	if !v.IsValid() {
		return fmt.Errorf("invalid tensor value")
	}

	for v.Kind() == reflect.Interface || v.Kind() == reflect.Ptr {
		if v.IsNil() {
			return fmt.Errorf("nil tensor value")
		}
		v = v.Elem()
	}

	switch v.Kind() {
	case reflect.Slice, reflect.Array:
		for i := 0; i < v.Len(); i++ {
			if err := walkNumeric(v.Index(i), result); err != nil {
				return err
			}
		}
		return nil
	case reflect.Float32, reflect.Float64:
		*result = append(*result, float32(v.Float()))
		return nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		*result = append(*result, float32(v.Int()))
		return nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		*result = append(*result, float32(v.Uint()))
		return nil
	default:
		return fmt.Errorf("unsupported tensor leaf type %s", v.Type())
	}
}

func outputTypeString(value interface{}) string {
	if value == nil {
		return "<nil>"
	}
	return fmt.Sprintf("%T", value)
}

func expectedCountPtr(labelCount int) *int {
	if labelCount <= 0 {
		return nil
	}
	return &labelCount
}
