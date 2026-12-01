# Model weights

Weights are not bundled with RadiaSense. `radiasense/classifiers.py` looks for
`models/brain_tumor_cnn.pth` unless `RADIASENSE_BRAIN_MODEL` points elsewhere.

## Brain tumour classifier

```bash
python scripts/fetch_models.py --brain-tumor
```

Source: `KhalidAlHabbash/Brain-MRI-Cancer-Classification` (architecture, class
mapping and checkpoint). The repository does not declare a licence; review the
source project and the underlying Kaggle dataset terms before use.

The model is an experimental research artefact. It is not validated and must
not be used for diagnosis or treatment decisions.

## Alzheimer staging

Alzheimer's staging is not enabled: the reference project's Keras checkpoint is
large and requires TensorFlow, and its reuse terms are not clear. The pipeline
records the task as unavailable rather than producing untrained predictions.
