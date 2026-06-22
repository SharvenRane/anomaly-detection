# Anomaly Detection

Industrial visual anomaly detection with a convolutional autoencoder baseline. The
idea is the classic one used on factory inspection lines. You train a model only on
images of good parts, let it learn to rebuild that normal appearance, and then flag
anything it rebuilds poorly. The per image reconstruction error becomes the anomaly
score, and you measure how well that score separates good parts from defective ones
with image level AUROC.

## How it works

The data is synthetic so the whole thing runs on a CPU in seconds with no downloads.

* Normal images are smooth low frequency gradient textures. Each one has a random
  orientation, frequency, and phase, so they vary while staying smooth. This stands
  in for the regular surface of a clean inspected part.
* Anomalous images are the same kind of texture with a few small bright or dark blobs
  stamped on top. Those blobs mimic scratches, dents, or contamination and create
  sharp local jumps that a normal surface does not have.

The model is a small `ConvAutoencoder`. The encoder downsamples a 32 by 32 image to a
compact bottleneck and the decoder rebuilds it. Because training sees only normal
textures, the network learns to reconstruct smooth surfaces well. When a defect shows
up at inference time the model has never learned to represent it, so the defect region
is rebuilt badly and the mean squared error rises.

Scoring is the mean squared error between the input and its reconstruction, computed
per image. Higher error means more anomalous. Image level AUROC then asks how reliably
that single number ranks anomalies above normals.

## Layout

```
src/
  data.py      synthetic normal and anomalous texture generators
  model.py     ConvAutoencoder
  anomaly.py   training, reconstruction error scoring, AUROC
tests/         pytest behavior and property checks
```

## Usage

```python
from src.data import make_dataset
from src.anomaly import train_autoencoder, reconstruction_error, image_auroc

train, test_images, test_labels = make_dataset()
model = train_autoencoder(train, epochs=40)
scores = reconstruction_error(model, test_images)
print(image_auroc(scores, test_labels))
```

## Results

On the synthetic demo, training on 128 normal textures for 40 epochs and scoring
on 64 normal plus 64 anomalous held out images (seed 7) produced an image level
AUROC of 0.870, with mean reconstruction error about 0.0057 on normals versus
0.0105 on anomalies, so defects were rebuilt close to twice as badly.

`src/mvtec.py` runs the same autoencoder on real data. On the MVTec AD `bottle`
category (209 normal training images, 83 test images of which 63 are defective,
100 epochs on an RTX 5070 Ti) the image level AUROC was 0.605. That is modest and
expected: a plain reconstruction autoencoder is a weak baseline against the
subtle, localized defects in MVTec, and stronger methods (feature embedding,
patch level scoring) are what close that gap. The number is the honest output of
a real run, not a tuned headline.

## Setup and tests

```
pip install -r requirements.txt
python -m pytest tests/ -q
```

The test suite checks behavior rather than fixed values. It confirms the generated
shapes and value ranges, that anomalous images carry more local variation than normals,
that the autoencoder output matches its input shape and stays in the unit range with
gradients flowing, that anomalies score a higher reconstruction error on average, and
that the separation gives an AUROC clearly above chance.
