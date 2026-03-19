package main

import (
	"bytes"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"

	tf "github.com/tensorflow/tensorflow/tensorflow/go"
)

func makeTensorFromImage(imageData []byte, config ModelConfig) (*tf.Tensor, error) {
	if len(imageData) == 0 {
		return nil, fmt.Errorf("empty image data")
	}
	if config.InputWidth <= 0 || config.InputHeight <= 0 {
		return nil, fmt.Errorf("invalid input dimensions %dx%d", config.InputWidth, config.InputHeight)
	}
	if config.InputScale == 0 {
		return nil, fmt.Errorf("input scale cannot be zero")
	}

	decoded, _, err := image.Decode(bytes.NewReader(imageData))
	if err != nil {
		return nil, fmt.Errorf("decode image: %v", err)
	}

	resized := resizeImage(decoded, config.InputWidth, config.InputHeight)
	tensorData := make([][][][]float32, 1)
	tensorData[0] = make([][][]float32, config.InputHeight)

	for y := 0; y < config.InputHeight; y++ {
		tensorData[0][y] = make([][]float32, config.InputWidth)
		for x := 0; x < config.InputWidth; x++ {
			r, g, b, _ := resized.At(x, y).RGBA()
			tensorData[0][y][x] = []float32{
				(float32(r>>8) - config.InputMean) / config.InputScale,
				(float32(g>>8) - config.InputMean) / config.InputScale,
				(float32(b>>8) - config.InputMean) / config.InputScale,
			}
		}
	}

	tensor, err := tf.NewTensor(tensorData)
	if err != nil {
		return nil, fmt.Errorf("create image tensor: %v", err)
	}
	return tensor, nil
}

func resizeImage(src image.Image, width, height int) *image.RGBA {
	dst := image.NewRGBA(image.Rect(0, 0, width, height))
	bounds := src.Bounds()

	srcWidth := bounds.Dx()
	srcHeight := bounds.Dy()
	if srcWidth == 0 || srcHeight == 0 {
		return dst
	}

	for y := 0; y < height; y++ {
		srcY := bounds.Min.Y + int(math.Floor(float64(y)*float64(srcHeight)/float64(height)))
		if srcY >= bounds.Max.Y {
			srcY = bounds.Max.Y - 1
		}
		for x := 0; x < width; x++ {
			srcX := bounds.Min.X + int(math.Floor(float64(x)*float64(srcWidth)/float64(width)))
			if srcX >= bounds.Max.X {
				srcX = bounds.Max.X - 1
			}
			dst.Set(x, y, src.At(srcX, srcY))
		}
	}

	return dst
}
