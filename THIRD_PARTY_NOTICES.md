# Third-party source and model notices

## X-Voice DiT source

The files `src/x_voice/model/backbones/dit.py` and `src/x_voice/model/modules.py` are based on [sunnyxrxrx/X-Voice](https://github.com/sunnyxrxrx/X-Voice), Git commit `817bcdd9f8173eb01c7d5c895858b1d93780d9d0`; trailing whitespace has been removed. X-Voice states that its code is released under the MIT License. The upstream repository does not include a root `LICENSE` file at this revision; its license declaration is in `pyproject.toml` and its README. See the [upstream repository](https://github.com/sunnyxrxrx/X-Voice) for the current notice and terms.

The `src/x_voice/model/utils.py` file in this project is a minimal local shim for the sole helper imported by the verbatim upstream `modules.py`; it is not copied upstream code.

The upstream `modules.py` contains mel-spectrogram helper code identified in its source comment as copied from NVIDIA BigVGAN. The BigVGAN repository licenses its code under the MIT License:

```text
MIT License

Copyright (c) 2024 NVIDIA CORPORATION.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

See the [BigVGAN repository](https://github.com/NVIDIA/BigVGAN) for the source.

## X-Voice pretrained weights

The X-Voice model repository identifies the pretrained checkpoints as CC-BY-NC-4.0. This is a separate license from the source code. Check the current [Hugging Face model card](https://huggingface.co/XRXRX/X-Voice) before using or redistributing those weights.

## Mimi

Mimi is loaded from the Moshi package and Hugging Face model repository at runtime. This repository does not vendor Mimi source code or weights. See [Kyutai Moshi](https://github.com/kyutai-labs/moshi) for source and model licensing.
