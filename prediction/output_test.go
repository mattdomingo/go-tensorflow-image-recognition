package prediction

import (
	"testing"
)

func TestParseProbabilitiesRank1Vector(t *testing.T) {
	parsed, err := ParseProbabilities([]float32{0.1, 0.7, 0.2}, []int64{3}, 3)
	if err != nil {
		t.Fatal(err)
	}

	if parsed.ClassCount != 3 {
		t.Fatalf("unexpected class count: %d", parsed.ClassCount)
	}
	if parsed.Interpretation != "rank-1 vector" {
		t.Fatalf("unexpected interpretation: %q", parsed.Interpretation)
	}
	if len(parsed.Probabilities) != 3 || parsed.Probabilities[1] != 0.7 {
		t.Fatalf("unexpected probabilities: %#v", parsed.Probabilities)
	}
}

func TestParseProbabilitiesRank2BatchOne(t *testing.T) {
	parsed, err := ParseProbabilities([][]float32{{0.25, 0.75}}, []int64{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}

	if parsed.ClassCount != 2 {
		t.Fatalf("unexpected class count: %d", parsed.ClassCount)
	}
	if parsed.Interpretation != "rank-2 batch=1 vector" {
		t.Fatalf("unexpected interpretation: %q", parsed.Interpretation)
	}
}

func TestParseProbabilitiesSingletonFlattening(t *testing.T) {
	parsed, err := ParseProbabilities([][][]float32{{{0.1, 0.9}}}, []int64{1, 1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}

	if parsed.ClassCount != 2 {
		t.Fatalf("unexpected class count: %d", parsed.ClassCount)
	}
	if parsed.Interpretation != "singleton-dimension flattening" {
		t.Fatalf("unexpected interpretation: %q", parsed.Interpretation)
	}
}

func TestParseProbabilitiesRejectsAmbiguousShape(t *testing.T) {
	_, err := ParseProbabilities([][]float32{{0.1, 0.9}, {0.2, 0.8}}, []int64{2, 2}, 2)
	parseErr, ok := err.(*OutputParseError)
	if !ok {
		t.Fatalf("expected OutputParseError, got %T: %v", err, err)
	}

	if parseErr.Interpretation != "rank-2 matrix" {
		t.Fatalf("unexpected interpretation: %q", parseErr.Interpretation)
	}
	if parseErr.ExpectedClassCount == nil || *parseErr.ExpectedClassCount != 2 {
		t.Fatalf("unexpected expected class count: %#v", parseErr.ExpectedClassCount)
	}
}

func TestParseProbabilitiesAllowsLabelUndercoverage(t *testing.T) {
	parsed, err := ParseProbabilities([]float32{0.1, 0.2, 0.7}, []int64{3}, 2)
	if err != nil {
		t.Fatal(err)
	}

	if parsed.LabelCount != 2 {
		t.Fatalf("unexpected label count: %d", parsed.LabelCount)
	}
}

func TestParseProbabilitiesRejectsLabelOverflow(t *testing.T) {
	_, err := ParseProbabilities([]float32{0.1, 0.2, 0.7}, []int64{3}, 4)
	parseErr, ok := err.(*OutputParseError)
	if !ok {
		t.Fatalf("expected OutputParseError, got %T: %v", err, err)
	}

	if parseErr.ClassCount != 3 {
		t.Fatalf("unexpected class count: %d", parseErr.ClassCount)
	}
	if parseErr.ExpectedClassCount == nil || *parseErr.ExpectedClassCount != 4 {
		t.Fatalf("unexpected expected class count: %#v", parseErr.ExpectedClassCount)
	}
}

func TestRankedLabels(t *testing.T) {
	results := RankedLabels([]string{"zero", "one", "two"}, []float32{0.2, 0.9, 0.1})
	if len(results) != 3 {
		t.Fatalf("unexpected number of labels: %d", len(results))
	}
	if results[0].Label != "one" {
		t.Fatalf("unexpected top label: %q", results[0].Label)
	}
}

func TestRankedLabelsFallback(t *testing.T) {
	results := RankedLabels(nil, []float32{0.2, 0.9})
	if results[0].Label != "class_1" {
		t.Fatalf("unexpected fallback label: %q", results[0].Label)
	}
}
