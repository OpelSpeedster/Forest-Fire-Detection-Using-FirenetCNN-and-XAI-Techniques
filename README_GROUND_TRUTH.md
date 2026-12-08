# FireNetCNN forest-fire classifier — repository facts

This supplemental file preserves the existing README and records details verified against `Fire_PredCopy.ipynb`, the tracked model files, and the repository contents.

## Implemented model and inputs

The notebook builds a three-class image classifier using an ImageNet-pretrained MobileNetV2 feature extractor and a softmax classification head. Its intended classes are fire, no-fire, and smoke. Training, evaluation, image/video prediction, webcam inference, and Grad-CAM visualization are notebook workflows. The notebook expects an external Kaggle dataset at `data/forestfire-classifier-dataset/{train,val,test}/`; that dataset is not included in this repository.

The repository does include `FirenetCNN.h5`, `FirenetCNN1.h5`, and `firenet_model.h5`, as well as sample image/video assets. The checked-in `requirements.txt` lists TensorFlow, OpenCV, Matplotlib, Seaborn, scikit-learn, and Pillow; it is not empty. Install those dependencies and open `Fire_PredCopy.ipynb` to run the notebook.

## Evaluation evidence

The notebook contains an embedded classification report from a prior run on **405 test images**:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| fire | 0.92 | 0.81 | 0.86 | 121 |
| no-fire | 0.76 | 0.98 | 0.86 | 146 |
| smoke | 0.84 | 0.67 | 0.75 | 138 |
| Overall accuracy |  |  | **0.82** | **405** |

These values are a saved notebook output, not a fresh evaluation performed from this checkout. The test dataset is absent, so the result cannot be independently reproduced from the repository alone. It is evidence for that recorded test run only, not a guarantee of performance on new scenes, video, or live cameras.

The notebook's evaluation cell uses `sklearn.metrics.classification_report` and `confusion_matrix`. To reproduce the report, obtain the dataset, confirm the class-directory order and label mapping, then run the notebook's model evaluation cells against the test split without shuffling. Keep the test split out of training and model selection.

## Known limitations

- This is image classification, not object localization or a validated fire alarm system.
- Performance depends on dataset composition, class mapping, image preprocessing, camera, and environmental conditions.
- A confidence value from the softmax output is not a calibrated probability of a real fire.
- Grad-CAM visualizations show model activations; they do not prove that the model used a reliable causal feature.
- The repository does not include a standalone automated test suite.
