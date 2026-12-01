Place the trained RGB Keras model here as `asl_model.h5`, or use
`python app.py --model PATH_TO_MODEL`.

The supplied project did not contain model weights or training code. The original
notebook outputs recorded input `(None, 200, 200, 3)` and output `(None, 36)`.
The original Kaggle path was `/kaggle/input/datasets/hngboon/ml-asl/asl_model.h5`;
it is a historical reference, not a bundled or verified download.

Model files are excluded from Git. Confirm that `config/class_names.json` matches
the exact class order used during training before running predictions.
