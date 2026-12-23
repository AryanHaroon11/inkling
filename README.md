# Inkling

A convolutional neural network for handwritten digits, written from scratch with NumPy (forward pass, backpropagation, Adam), then ported to plain JavaScript so it runs in the browser with no server.

**99.24% accuracy on the 10,000-image MNIST test set, 20,522 parameters.**

## How it works
- `nn.py`: convolution, ReLU, max pooling, dense layers and softmax cross-entropy, each with its own backward pass
- `train.py`: 12 epochs, Adam with cosine learning-rate decay, random rotate/scale/shift augmentation
- `net.js`: the same forward pass in JavaScript, plus MNIST-style framing of your drawing
- `index.html`: drawing pad, live probabilities, feature maps, confusion matrix

## Run it
    python3 -m http.server      # open http://localhost:8000

## Verify it
    pip install numpy
    python3 tests/test_gradients.py   # backprop vs numerical gradients
    node tests/test_parity.mjs        # JavaScript vs NumPy

## Retrain
Put the four MNIST idx files (e.g. `train-images-idx3-ubyte`) in `data/`, then `python3 train.py`.

## Limits
MNIST digits are mostly written in one style, so some drawings (crossed sevens, very thin or off-style digits) are less reliable than the test score suggests. Test accuracy was checked after every epoch and no separate validation split was held out; the reported figure is the final epoch.
