import argparse
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3, EfficientNetB4
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Concatenate, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
import json

def build_ensemble(input_shape=(224,224,3), num_classes=10, dropout_rate=0.3):
    inp = Input(shape=input_shape)
    base1 = EfficientNetB3(weights='imagenet', include_top=False, input_tensor=inp)
    base2 = EfficientNetB4(weights='imagenet', include_top=False, input_tensor=inp)
    for layer in base1.layers:
        layer.trainable = False
    for layer in base2.layers:
        layer.trainable = False
    x1 = GlobalAveragePooling2D()(base1.output)
    x2 = GlobalAveragePooling2D()(base2.output)
    merged = Concatenate()([x1, x2])
    x = Dropout(dropout_rate)(merged)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(inputs=inp, outputs=out)

def main(data_dir, model_dir, epochs=20, batch_size=16, lr=1e-4):
    train_dir = os.path.join(data_dir, "train") if os.path.exists(os.path.join(data_dir, "train")) else data_dir
    val_dir = os.path.join(data_dir, "val") if os.path.exists(os.path.join(data_dir, "val")) else None
    train_datagen = ImageDataGenerator(rescale=1./255, horizontal_flip=True,
                                       width_shift_range=0.1, height_shift_range=0.1, rotation_range=10)
    train_gen = train_datagen.flow_from_directory(train_dir, target_size=(224,224),
                                                  batch_size=batch_size, class_mode='categorical')
    num_classes = len(train_gen.class_indices)
    model = build_ensemble((224,224,3), num_classes)
    model.compile(optimizer=Adam(lr), loss='categorical_crossentropy', metrics=['accuracy'])
    os.makedirs(model_dir, exist_ok=True)
    ckpt = ModelCheckpoint(os.path.join(model_dir, "ensemble.h5"), monitor='val_accuracy' if val_dir else 'accuracy',
                           save_best_only=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss' if val_dir else 'loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1)
    early = EarlyStopping(monitor='val_loss' if val_dir else 'loss', patience=8, restore_best_weights=True, verbose=1)
    if val_dir and os.path.exists(val_dir):
        val_datagen = ImageDataGenerator(rescale=1./255)
        val_gen = val_datagen.flow_from_directory(val_dir, target_size=(224,224), batch_size=batch_size, class_mode='categorical')
        history = model.fit(train_gen, validation_data=val_gen, epochs=epochs, callbacks=[ckpt, reduce_lr, early])
    else:
        history = model.fit(train_gen, epochs=epochs, callbacks=[ckpt, reduce_lr, early])
    with open(os.path.join(model_dir, "class_indices.json"), "w") as f:
        json.dump(train_gen.class_indices, f)
    print("Training finished. Model saved to:", model_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    main(args.data_dir, args.model_dir, epochs=args.epochs, batch_size=args.batch_size)
