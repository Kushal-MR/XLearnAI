"""Train and evaluate a mask predictor on a local FracAtlas archive."""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from localization import SIZE, WEIGHTS, region_mask


def networks(backbone_path):
    source = tf.keras.applications.MobileNetV2(input_shape=(SIZE,SIZE,3), alpha=.5, include_top=False, weights=str(backbone_path))
    taps = ["block_2_add", "block_5_add", "block_12_add", "block_16_project_BN"]
    backbone = tf.keras.Model(source.input, [source.get_layer(s).output for s in taps])
    backbone.trainable = False
    gray = layers.Input((SIZE,SIZE,1), dtype="uint8")
    x = layers.Rescaling(1/127.5, offset=-1)(gray)
    maps = backbone(layers.Concatenate()([x,x,x]), training=False)
    encoder = tf.keras.Model(gray, maps)
    inputs = [layers.Input(shape=f.shape[1:]) for f in maps]
    x = None
    for feature in reversed(inputs):
        skip = layers.Conv2D(24,1,activation="relu")(feature)
        if x is not None:
            skip = layers.Concatenate()([skip,layers.UpSampling2D(interpolation="bilinear")(x)])
        x = layers.SeparableConv2D(32,3,padding="same",use_bias=False)(skip)
        x = layers.BatchNormalization(momentum=.9)(x)
        x = layers.Activation("relu")(x)
    out = layers.Conv2D(1,1,activation="sigmoid",bias_initializer=tf.keras.initializers.Constant(-4))(x)
    return encoder, tf.keras.Model(inputs,out)


def mask_loss(y, p):
    y = tf.cast(y,tf.float32)
    p = tf.clip_by_value(p,1e-6,1-1e-6)
    focal = -(8*y*(1-p)**2*tf.math.log(p) + (1-y)*p**2*tf.math.log1p(-p))
    axes = (1,2,3)
    dice = (2*tf.reduce_sum(y*p,axes)+1)/(tf.reduce_sum(y+p,axes)+1)
    return 10*tf.reduce_mean(focal) + tf.reduce_mean(1-dice)


def metrics(fields, truth, cutoff):
    hit = fp = emitted = pos = 0
    dices = []
    for field,target in zip(fields,truth):
        mask = region_mask(field.squeeze(),cutoff)
        target = target.squeeze().astype(bool)
        if target.any():
            pos += 1
            overlap = (mask & target).sum()
            hit += int(overlap > 0)
            emitted += int(mask.any())
            dices.append(float(2*overlap/(mask.sum()+target.sum())))
        else:
            fp += int(mask.any())
    return dict(positive=pos, negative=len(fields)-pos, positive_emitted=emitted,
                any_overlap=hit, mean_positive_dice=float(np.mean(dices)), negative_emitted=fp)


def train(archive, backbone_path):
    from fracatlas_data import load_splits
    tf.keras.utils.set_random_seed(87)
    tr, val, test = load_splits(archive)
    encoder, decoder = networks(backbone_path)

    def features(images):
        return encoder.predict(images,batch_size=12,verbose=0)

    x, y = tr
    val_x, val_y = val
    # Balance normal scans by sampling during data preparation. Horizontal
    # reflection is applied to both the radiograph and its target mask.
    train_features = features(np.concatenate([x,x[:,:,::-1,:]]))
    targets = np.concatenate([y,y[:,:,::-1,:]])
    valid_features = features(val_x)
    decoder.compile(optimizer=tf.keras.optimizers.Adam(.001),loss=mask_loss)
    decoder.fit(train_features,targets,validation_data=(valid_features,val_y),
                epochs=25,batch_size=16,verbose=2,callbacks=[
                    tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=5,restore_best_weights=True)])
    vf = decoder.predict(valid_features,batch_size=16,verbose=0)
    options = []
    for cutoff in np.linspace(.06,.99,48):
        result = metrics(vf,val_y,cutoff)
        if result["negative_emitted"] <= .1*result["negative"]:
            options.append((result["mean_positive_dice"],float(cutoff)))
    cutoff = max(options)[1] if options else 1.
    # A zero level set in the saved output encodes the validation-selected cutoff.
    inference_decoder = tf.keras.Model(decoder.inputs, decoder.output)
    centered = layers.Rescaling(1,offset=-cutoff,name="decision_margin")(inference_decoder(encoder.output))
    model = tf.keras.Model(encoder.input, centered)
    pending = WEIGHTS.with_name("fracture_locator_pending.keras")
    model.save(pending)
    test_x,test_y = test
    report = metrics(model.predict(test_x,batch_size=12,verbose=0),test_y,0.)
    print("VALIDATION",metrics(vf,val_y,cutoff),"THRESHOLD",cutoff,"TEST",report,flush=True)
    pending.replace(WEIGHTS)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("backbone",type=Path)
    args = parser.parse_args()
    train(args.archive,args.backbone)
