# ml-kokoro

[Kokoro](https://github.com/hexgrad/kokoro), a small open-weights
text-to-speech model, in Go, on
[github.com/ahmedtd/ml](https://github.com/ahmedtd/ml). It runs on Vulkan,
WebGPU or the CPU.

    hf download hexgrad/Kokoro-82M
    hf download spacy/en_core_web_sm
    hf download PeterReid/graphemes_to_phonemes_en_us
    go run ./cmd/kokoro -o hello.wav 'Hello world!'

Or try it in a browser, at <http://localhost:8080>:

    go run ./cmd/kokoro-web

Package `g2p` converts American English text to the phonemes that the model
speaks. It's a port of [misaki](https://github.com/hexgrad/misaki), which the
reference implementation uses, and of what misaki uses: the tokenizer and
part-of-speech tagger of [spaCy](https://spacy.io)'s small English model, and a
small transformer that guesses how to say words that aren't in the dictionary.
A link can say how to pronounce a word: `[Kokoro](/kˈOkəɹO/)`. Other languages
have to be given as phonemes, with `-phonemes`.

`go test ./...` compares each stage with the reference implementations, if the
models are in the Hugging Face cache, or in `$KOKORO_DIR`, `$SPACY_DIR` and
`$G2P_DIR`. Set `GOLDEN_VULKAN=1` to include Vulkan. `testdata/generate.py` and
`g2p/testdata/generate.py` made the reference values.

## License

Apache 2.0; see [LICENSE](LICENSE). This is a port of
[hexgrad/kokoro](https://github.com/hexgrad/kokoro), which adapts parts of
[StyleTTS 2](https://github.com/yl4579/StyleTTS2); see [NOTICE](NOTICE).
