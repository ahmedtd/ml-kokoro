package g2p

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/array"
)

// decodeMsgpack decodes a MessagePack value, of the types that spaCy's files
// have: nil, bool, int64, uint64, float64, string, []byte, []any and
// map[any]any.  Integers that aren't negative are uint64.
func decodeMsgpack(b []byte) (any, error) {
	d := msgpack{b: b}
	v := d.value(0)
	if d.err == nil && len(d.b) > 0 {
		d.err = fmt.Errorf("%d bytes after the end", len(d.b))
	}
	if d.err != nil {
		return nil, fmt.Errorf("msgpack: %w", d.err)
	}
	return v, nil
}

type msgpack struct {
	b   []byte
	err error
}

func (d *msgpack) take(n uint64) []byte {
	if d.err == nil && n > uint64(len(d.b)) {
		d.err = errors.New("unexpected end")
	}
	if d.err != nil {
		return nil
	}
	b := d.b[:n]
	d.b = d.b[n:]
	return b
}

// uint reads a big-endian integer of n bytes.
func (d *msgpack) uint(n int) uint64 {
	var v [8]byte
	copy(v[8-n:], d.take(uint64(n)))
	return binary.BigEndian.Uint64(v[:])
}

func (d *msgpack) value(depth int) any {
	if depth > 100 {
		d.err = errors.New("nested too deeply")
	}
	c := d.uint(1)
	if d.err != nil {
		return nil
	}
	switch {
	case c < 0x80:
		return c
	case c < 0x90:
		return d.dict(c&0xf, depth)
	case c < 0xa0:
		return d.list(c&0xf, depth)
	case c < 0xc0:
		return string(d.take(c & 0x1f))
	case c >= 0xe0:
		return int64(int8(c))
	}
	switch c {
	case 0xc0:
		return nil
	case 0xc2, 0xc3:
		return c == 0xc3
	case 0xc4, 0xc5, 0xc6:
		return d.take(d.uint(1 << (c - 0xc4)))
	case 0xca:
		return float64(math.Float32frombits(uint32(d.uint(4))))
	case 0xcb:
		return math.Float64frombits(d.uint(8))
	case 0xcc, 0xcd, 0xce, 0xcf:
		return d.uint(1 << (c - 0xcc))
	case 0xd0, 0xd1, 0xd2, 0xd3:
		n := 1 << (c - 0xd0)
		shift := 64 - 8*n
		v := int64(d.uint(n)<<shift) >> shift
		if v >= 0 {
			return uint64(v)
		}
		return v
	case 0xd9, 0xda, 0xdb:
		return string(d.take(d.uint(1 << (c - 0xd9))))
	case 0xdc, 0xdd:
		return d.list(d.uint(2<<(c-0xdc)), depth)
	case 0xde, 0xdf:
		return d.dict(d.uint(2<<(c-0xde)), depth)
	}
	d.err = fmt.Errorf("type %#x isn't supported", c)
	return nil
}

func (d *msgpack) list(n uint64, depth int) any {
	out := []any{}
	for i := uint64(0); i < n && d.err == nil; i++ {
		out = append(out, d.value(depth+1))
	}
	return out
}

func (d *msgpack) dict(n uint64, depth int) any {
	out := map[any]any{}
	for i := uint64(0); i < n && d.err == nil; i++ {
		k := d.value(depth + 1)
		if b, ok := k.([]byte); ok {
			k = string(b)
		}
		switch k.(type) {
		case nil, bool, int64, uint64, float64, string:
			out[k] = d.value(depth + 1)
		default:
			if d.err == nil {
				d.err = fmt.Errorf("a map key is a %T", k)
			}
		}
	}
	return out
}

// numpyArray converts a float32 array, as msgpack-numpy encodes them.
func numpyArray(v any) (*array.AF32, error) {
	m, _ := v.(map[any]any)
	typ, ok := m["type"].(string)
	if b, isBytes := m["type"].([]byte); isBytes {
		typ, ok = string(b), true
	}
	data, isData := m["data"].([]byte)
	dims, isShape := m["shape"].([]any)
	if m["nd"] != true || !ok || !isData || !isShape {
		return nil, errors.New("it isn't an array")
	}
	if typ != "<f4" {
		return nil, fmt.Errorf("it's an array of %q, not float32", typ)
	}
	n := uint64(1)
	var shape []int
	for _, d := range dims {
		size, ok := d.(uint64)
		if !ok || size > uint64(len(data)) {
			return nil, fmt.Errorf("invalid shape %v", dims)
		}
		if n *= size; n > uint64(len(data)) {
			return nil, fmt.Errorf("invalid shape %v", dims)
		}
		shape = append(shape, int(size))
	}
	if 4*n != uint64(len(data)) {
		return nil, fmt.Errorf("%d bytes of data for shape %v", len(data), shape)
	}
	a := array.MakeAF32(shape...)
	for i := range a.V {
		a.V[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
	}
	return a, nil
}
