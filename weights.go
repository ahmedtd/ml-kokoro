package kokoro

import (
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
	"github.com/ahmedtd/ml/toolbox/torchfile"
)

// weights are the checkpoint's tensors, as leaves shared by all graphs.  Each
// is read, checked and transformed the first time it's asked for.
type weights struct {
	file   *torchfile.File // nil once everything has been read
	leaves map[string]*autograd.Value
	isLeaf map[*autograd.Value]bool
}

// weightError is what the methods of weights panic with, for Open to recover.
type weightError struct{ err error }

func openTorch(path string) (*torchfile.File, *os.File, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	st, err := fh.Stat()
	if err != nil {
		fh.Close()
		return nil, nil, err
	}
	f, err := torchfile.Open(fh, st.Size())
	if err != nil {
		fh.Close()
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	return f, fh, nil
}

// read reads a tensor, which must have the given shape.
func (w *weights) read(name string, shape ...int) *array.AF32 {
	if w.file == nil {
		panic(fmt.Sprintf("weight %s wasn't read by Open", name))
	}
	a, err := w.file.ReadAF32(name)
	if err != nil {
		panic(weightError{err})
	}
	if !slices.Equal(a.Shape, shape) {
		panic(weightError{fmt.Errorf("tensor %s has shape %v, want %v", name, a.Shape, shape)})
	}
	return a
}

// leaf returns the leaf called name, made by load the first time.
func (w *weights) leaf(name string, load func() *array.AF32) *autograd.Value {
	v, ok := w.leaves[name]
	if !ok {
		v = autograd.Concrete(load())
		w.leaves[name] = v
		w.isLeaf[v] = true
	}
	return v
}

// get returns a tensor as it is in the checkpoint.
func (w *weights) get(name string, shape ...int) *autograd.Value {
	return w.leaf(name, func() *array.AF32 { return w.read(name, shape...) })
}

// conv returns the weights of a Conv1d (out, in, k) or a ConvTranspose1d (in,
// out, k), as those of a 2D convolution along the height: (out, k, 1, in) or
// (in, k, 1, out).  If normed, they're stored with weight normalization.
func (w *weights) conv(name string, normed bool, n, m, k int) *autograd.Value {
	return w.leaf(name+".weight", func() *array.AF32 {
		var v *array.AF32
		if normed {
			v = w.weightNorm(name, n, m, k)
		} else {
			v = w.read(name+".weight", n, m, k)
		}
		out := array.MakeAF32(n, k, 1, m)
		for a := range n {
			for b := range m {
				for c := range k {
					out.V[(a*k+c)*m+b] = v.V[(a*m+b)*k+c]
				}
			}
		}
		return out
	})
}

// weightNorm reads a weight stored as its direction v and, for each index of
// its first axis, its norm g.
func (w *weights) weightNorm(name string, n, m, k int) *array.AF32 {
	g, v := w.read(name+".weight_g", n, 1, 1), w.read(name+".weight_v", n, m, k)
	for i := range n {
		row := v.V[i*m*k:][:m*k]
		var sum float64
		for _, x := range row {
			sum += float64(x) * float64(x)
		}
		scale := float64(g.V[i]) / math.Sqrt(sum)
		for j := range row {
			row[j] = float32(float64(row[j]) * scale)
		}
	}
	return v
}
