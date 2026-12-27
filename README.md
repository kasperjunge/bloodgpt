# bloodGPT

**The smallest complete GPT you can train in Blood.**

One CPU. 1,800 weights. 122 characters of Danish.

The whole thing fits in [300 lines of Blood](main.blood), including the
autodiff engine, the sampler and three tests. The only dependency is
[Blood](https://blood-lang.org/)'s standard library.

Written entirely by **Astra 6.3**. Inspired by Andrej Karpathy's
[microGPT](https://karpathy.github.io/2026/02/12/microgpt/).

## Run it

Run `blood run` from the repo root. The model trains on
[tiny.txt](tiny.txt) for 2,000 steps, then generates 120 characters starting
with `D`. Here's the start of the output from two identical runs.

```text
1800 weights, initial loss 3.3106944826973526
final loss 0.6287762904295836
Det sad i ole byt var den ole s.
I husen lille y huiten kat.
```

Loss is mean next-character cross entropy in nats across all 114 overlapping
eight-character windows. This measures how well the model fits the training
text. There is no held-out set.

## The training loop

[`GPT.train`](main.blood#L204-L212) picks one random window per SGD step.

```blood
for i in 0..steps {
    let start = (random(mut seed) * (data.len() - CONTEXT).to_f64()).to_u64()
    let loss = m.loss(mut t, data, start)
    t.backward(loss)
    t.step(0.08)
}
```

Follow `loss` into `forward` to see the transformer, or jump to `backward`
to see how gradients reach the weights.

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

## Reproduce the run

Tested on Apple Silicon with Blood 0.0.25 (store vintage `#e480e909`).
With Xcode Command Line Tools installed, unpack the
[macOS arm64 release](https://github.com/anomalyco/blood/releases/tag/v0.0.25)
into `~/.blood` and run the following from the repo root.

```sh
export PATH="$HOME/.blood:$PATH"
blood --version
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
