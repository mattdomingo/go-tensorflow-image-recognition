//go:build tensorflow
// +build tensorflow

package main

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"testing"
)

func TestMakeTensorFromImageHandlesExtremeAspectRatios(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 1, 100))
	for y := 0; y < 100; y++ {
		src.Set(0, y, color.RGBA{R: uint8(y), G: 10, B: 20, A: 255})
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, src); err != nil {
		t.Fatal(err)
	}

	tensor, err := makeTensorFromImage(buf.Bytes(), ModelConfig{
		InputWidth:  10,
		InputHeight: 10,
		InputMean:   0,
		InputScale:  1,
	})
	if err != nil {
		t.Fatal(err)
	}

	if tensor == nil {
		t.Fatal("expected tensor")
	}
}
