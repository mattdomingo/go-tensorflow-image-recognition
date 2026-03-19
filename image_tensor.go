package main

import (
	"bytes"
	"fmt"

	tf "github.com/tensorflow/tensorflow/tensorflow/go"
	"github.com/tensorflow/tensorflow/tensorflow/go/op"
)

// preprocSession is a reusable TF session for image decoding and normalization.
// tf.Session.Run is documented as safe for concurrent calls, so a single
// preprocSession can serve multiple requests simultaneously.
type preprocSession struct {
	session *tf.Session
	input   tf.Output
	output  tf.Output
}

func (p *preprocSession) close() {
	if p != nil && p.session != nil {
		p.session.Close()
	}
}

// newPreprocSession builds the preprocessing graph for imageFormat ("jpeg" or
// "png") and creates a session for it. The graph is static — no variables —
// so the session is safe to reuse across requests indefinitely.
func newPreprocSession(imageFormat string, cfg *ModelConfig) (*preprocSession, error) {
	graph, input, output, err := makeTransformImageGraph(imageFormat, cfg)
	if err != nil {
		return nil, fmt.Errorf("build preprocessing graph (%s): %v", imageFormat, err)
	}
	session, err := tf.NewSession(graph, nil)
	if err != nil {
		return nil, fmt.Errorf("create preprocessing session (%s): %v", imageFormat, err)
	}
	return &preprocSession{session: session, input: input, output: output}, nil
}

// makeTensorFromImage decodes and normalizes the raw image bytes using a
// pre-built preprocessing session. Reusing the session avoids the per-request
// tf.NewSession call that exhausted TF's internal resource tracking under load.
func makeTensorFromImage(imageBuffer *bytes.Buffer, prep *preprocSession) (*tf.Tensor, error) {
	tensor, err := tf.NewTensor(imageBuffer.String())
	if err != nil {
		return nil, fmt.Errorf("unable to make tensor: %v", err)
	}
	normalized, err := prep.session.Run(
		map[tf.Output]*tf.Tensor{prep.input: tensor},
		[]tf.Output{prep.output},
		nil)
	if err != nil {
		return nil, fmt.Errorf("unable to normalize image: %v", err)
	}
	if len(normalized) == 0 {
		return nil, fmt.Errorf("preprocessing produced no output")
	}
	return normalized[0], nil
}

// makeTransformImageGraph builds a static TF graph that:
//  1. Decodes a raw JPEG or PNG byte string → uint8 [H, W, 3]
//  2. Casts to float32, adds a batch dim → [1, H, W, 3]
//  3. Resizes to [InputHeight, InputWidth] via bilinear interpolation.
//
// Non-square aspect ratios (e.g. 1:3 portrait) are handled correctly:
// ResizeBilinear maps any input [H, W] to the target dimensions without
// bounds errors. The image is scaled directly, matching the behavior of
// the reference TF-for-Poets Python label_image.py script which also uses
// resize_bilinear without a center-crop step.
//
//  4. Applies (pixel - InputMean) / InputStd per-pixel normalization.
//     Inception: Mean=117, Std=1   (shifts raw range)
//     MobileNet: Mean=128, Std=128 (maps [0,255] → [-1, 1])
func makeTransformImageGraph(imageFormat string, cfg *ModelConfig) (graph *tf.Graph, input, output tf.Output, err error) {
	s := op.NewScope()
	input = op.Placeholder(s, tf.String)

	var decode tf.Output
	if imageFormat == "png" {
		decode = op.DecodePng(s, input, op.DecodePngChannels(3))
	} else {
		decode = op.DecodeJpeg(s, input, op.DecodeJpegChannels(3))
	}

	// (pixel - Mean) / Std
	output = op.Div(s,
		op.Sub(s,
			op.ResizeBilinear(s,
				op.ExpandDims(s,
					op.Cast(s, decode, tf.Float),
					op.Const(s.SubScope("make_batch"), int32(0))),
				op.Const(s.SubScope("size"), []int32{cfg.InputHeight, cfg.InputWidth})),
			op.Const(s.SubScope("mean"), cfg.InputMean)),
		op.Const(s.SubScope("scale"), cfg.InputStd))

	graph, err = s.Finalize()
	return graph, input, output, err
}
