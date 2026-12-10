# Transformer Neurons

A small trained transformer drawn the way perceptrons were drawn in the 1980s: every scalar is a circle and every
weight is a line, in 3D. Each token gets its own sheet, a small MLP with skip connections, and attention is the only
set of lines that crosses between sheets. A slider at the bottom steps through generation one word at a time, each
new word read back on a new sheet.

https://zi-wa.github.io/transformer-neurons/

![The Stack view of the story prompt](screenshot.png)

The model is a tiny GPT trained on synthetic stories: 24 words, a context of 24 tokens, 2 layers, 2 heads of 8,
d_model 16, d_ff 64. Its weights, tokenizer and forward pass are in `model/`, and every number on the page comes from
running it in the browser.

## Reading it

Inputs are at the bottom of each sheet and the next-word probabilities at the top. The residual stream runs up the
left edge, and the attention and MLP branches sit to the right of it. The first token is farthest back and the last
one is in front.

A circle's fill is its value: ink for positive, red for negative. Ink and red lines carry positive and negative
contributions, and their opacity is activation times weight. Blue lines are attention weights. Each dashed pair
shows the two factors of one q·k term, which meet at an attention neuron. A graphite loop carries a generated word
back into the next sheet's input.

Keys 1 to 3 switch between the Diagram, Stack and Tokens views. Left and Right pick a token, Space replays the
forward pass, and Escape ends a trace. Click a neuron to trace its lines and list its largest inputs. Drag to orbit
and scroll to zoom.

## Building

```
npm install
node build.js
```

The build bundles `src/` with three.js into `index.html`, a single file that works offline. `test.bat` runs the unit
tests and then a headless Chrome or Edge smoke test that saves screenshots to `shots/`.
