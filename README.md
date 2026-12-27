# bloodGPT

**The smallest complete GPT you can train in Blood.**

The goal is to read the whole training loop in one sitting. Start with a text
file, learn to predict the next character, then sample new text from the model.

The first version targets a single transformer block on the CPU, written
entirely in [Blood](https://blood-lang.org/) using only its standard library.
