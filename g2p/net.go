package g2p

import (
	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
)

// net is a neural network's weights, on an accelerator.
type net struct {
	acc     toolbox.Accelerator
	weights map[*autograd.Value]bool
}

// newNet uploads weights.
func newNet(acc toolbox.Accelerator, weights []*autograd.Value) (*net, error) {
	n := &net{acc, map[*autograd.Value]bool{}}
	for _, w := range weights {
		n.weights[w] = true
	}
	if err := autograd.AllocateValues(acc, weights); err != nil {
		n.close()
		return nil, err
	}
	for _, w := range weights {
		if err := w.DropInit(); err != nil {
			n.close()
			return nil, err
		}
	}
	return n, nil
}

func (n *net) close() {
	for w := range n.weights {
		autograd.Release(w)
	}
}

// eval computes a value, and frees everything that was allocated for it, other
// than weights.
func (n *net) eval(root *autograd.Value) (*array.AF32, error) {
	roots := []*autograd.Value{root}
	err := autograd.Infer(n.acc, roots)
	out := array.MakeAF32(root.Shape...)
	if err == nil {
		err = root.Get(out)
	}
	for _, v := range autograd.TopologicalSort(roots) {
		if !n.weights[v] {
			autograd.Release(v)
		}
	}
	return out, err
}

func scalar(v float32) *autograd.Value {
	return autograd.Concrete(&array.AF32{V: []float32{v}, Shape: []int{}})
}

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
