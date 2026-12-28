# ml-kokoro

[Kokoro](https://github.com/hexgrad/kokoro), a small open-weights
text-to-speech model, in Go, on
[github.com/ahmedtd/ml](https://github.com/ahmedtd/ml). It runs on Vulkan,
WebGPU or the CPU.

    hf download hexgrad/Kokoro-82M
    go run ./cmd/kokoro -o hello.wav 'həlˈO wˈɜɹld!'

It speaks phonemes, up to 510 at a time; converting text to phonemes, which the
reference implementation does with
[misaki](https://github.com/hexgrad/misaki), isn't done yet.

`go test` compares each stage of the model with the reference implementation,
if the model is in the Hugging Face cache or `$KOKORO_DIR`. Set
`GOLDEN_VULKAN=1` to include Vulkan. `testdata/generate.py` made the reference
values.

## License

Apache 2.0; see [LICENSE](LICENSE). This is a port of
[hexgrad/kokoro](https://github.com/hexgrad/kokoro), which adapts parts of
[StyleTTS 2](https://github.com/yl4579/StyleTTS2); see [NOTICE](NOTICE).
