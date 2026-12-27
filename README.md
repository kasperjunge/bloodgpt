# bloodGPT

**The smallest complete GPT you can train in Blood.**

[main.blood](main.blood) trains a character-level GPT on the 122 characters in
[tiny.txt](tiny.txt), then samples 120 characters starting with `D`. It runs
on the CPU and uses only [Blood](https://blood-lang.org/) and its standard library.

## Run it

I tested this on Apple Silicon with Blood 0.0.25 (store vintage `#e480e909`).
For a fresh install with Xcode Command Line Tools, unpack the
[macOS arm64 release](https://github.com/anomalyco/blood/releases/tag/v0.0.25)
into `~/.blood`. Run these commands from the repo root.

```sh
export PATH="$HOME/.blood:$PATH"
blood --version
blood run
```

Two runs with the same seeds gave the same losses and sample. The output began with

```text
1800 weights, initial loss 3.3106944826973526
final loss 0.6287762904295836
Det sad i ole byt var den ole s.
I husen lille y huiten kat.
```

Loss is mean next-character cross entropy in nats across all 114 overlapping
eight-character windows. This measures how well the model fits the training
text. There is no held-out set.

## Read the training loop

Start at `GPT.train`. Each of its 2,000 steps picks one window, computes the
loss, calls `backward` and updates all weights with SGD at a learning rate of 0.08.

- `GPT.forward` adds learned token and position embeddings of width 12. One
  attention head sees only the keys and values accumulated so far.
- The attention and feedforward layers each use RMS normalization before the
  layer and a residual connection around it. The feedforward layer expands to
  24 units, applies tanh and projects back to 12.
- A final RMS normalization, linear projection and softmax give a distribution
  over the 23 characters. Sampling draws from it and slides the context forward.
- `Tape` stores weights first, then scalar operations and their local derivatives.
  Each forward pass discards the previous operations. The backward pass walks
  the new operations in reverse and sums gradients at shared weights.

## Check it

```sh
blood check
blood lint
blood test
blood build
./bloodgpt
```

All three tests passed. They check that changing a suffix leaves earlier
probabilities unchanged, compare all 1,320 gradients in a three-character
model with central differences (absolute error below 0.000001), and verify
that 50 SGD steps more than halve the loss on a repeating sequence.
