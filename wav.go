package kokoro

import (
	"bufio"
	"encoding/binary"
	"io"
	"math"
)

// WriteWAV writes audio of SampleRate as a WAV file, in 16 bits.  Samples
// outside [-1, 1] are clipped.
func WriteWAV(w io.Writer, audio []float32) error {
	b := bufio.NewWriter(w)
	size := uint32(2 * len(audio))
	b.WriteString("RIFF")
	binary.Write(b, binary.LittleEndian, 36+size)
	b.WriteString("WAVEfmt ")
	binary.Write(b, binary.LittleEndian, struct {
		Size                  uint32
		Format, Channels      uint16
		Rate, BytesPerSecond  uint32
		BlockSize, SampleBits uint16
	}{16, 1, 1, SampleRate, 2 * SampleRate, 2, 16})
	b.WriteString("data")
	binary.Write(b, binary.LittleEndian, size)
	for _, v := range audio {
		s := int16(math.Round(32767 * float64(min(max(v, -1), 1))))
		b.Write(binary.LittleEndian.AppendUint16(nil, uint16(s)))
	}
	return b.Flush() // which returns any earlier error
}
