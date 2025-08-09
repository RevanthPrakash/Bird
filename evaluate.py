import os
import argparse
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

def evaluate(model_path, data_dir, batch_size=16):
    with open(os.path.join(os.path.dirname(model_path), "class_indices.json")) as f:
        class_indices = json.load(f)
    idx2class = {v:k for k,v in class_indices.items()}
    datagen = ImageDataGenerator(rescale=1./255)
    gen = datagen.flow_from_directory(data_dir, target_size=(224,224), batch_size=batch_size,
                                      class_mode='categorical', shuffle=False)
    model = load_model(model_path, compile=False)
    preds = model.predict(gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = gen.classes
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=[idx2class[i] for i in range(len(idx2class))]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--model_name", default="ensemble.h5")
    args = parser.parse_args()
    model_path = os.path.join(args.model_dir, args.model_name)
    evaluate(model_path, args.data_dir)
