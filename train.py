import numpy as np
import os
from bulid import bulid_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

basedir=os.path.join(os.path.dirname(os.path.dirname(__file__)),"Data")

train_img=ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            zoom_range=0.2,
            shear_range=0.2,
            horizontal_flip=True,
            vertical_flip=True)


test_img=ImageDataGenerator(rescale=1./255)

train_data=train_img.flow_from_directory(os.path.join(basedir,"train"))

train_data = train_img.flow_from_directory(
    os.path.join(basedir, "train"),  
    
    target_size=(224, 224),
    class_mode="categorical",
    batch_size=32
)

test_data = test_img.flow_from_directory(
    os.path.join(basedir, "test"),
    target_size=(224, 224),
    class_mode="categorical",
    batch_size=32
)


model=bulid_model()

model.fit(train_data,epochs=10)

model.save(os.path.join(basedir,"covid_pneu_model.h5"))
# -----------------------------------------------------------------------------------------
# import numpy as np
# import os
# from build import build_model  # ✅ Corrected spelling from 'bulid' to 'build'
# from tensorflow.keras.preprocessing.image import ImageDataGenerator

# # ✅ Fix __file__ typo (double underscore!)
# basedir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Data")

# # ✅ Image augmentation for training
# train_img = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=20,
#     zoom_range=0.2,
#     shear_range=0.2,
#     horizontal_flip=True,
#     vertical_flip=True
# )

# # ✅ No augmentation for test data (just normalization)
# test_img = ImageDataGenerator(rescale=1./255)

# # ✅ Load training data
# train_data = train_img.flow_from_directory(
#     os.path.join(basedir, "train"),
#     target_size=(224, 224),
#     class_mode="categorical",
#     batch_size=32
# )-


# # ✅ Load testing data
# test_data = test_img.flow_from_directory(
#     os.path.join(basedir, "test"),
#     target_size=(224, 224),
#     class_mode="categorical",
#     batch_size=32
# )


# model = build_model() 


# model.fit(train_data, epochs=10, validation_data=test_data)

# model.save(os.path.join(basedir, "covid_pneu_model.h5"))

# print("✅ Model saved successfully as covid_pneu_model.h5")

# save_path = os.path.join(basedir, "covid_pneu_model.h5")
# model.save(save_path)

# print("✅ Model saved at:", save_path)
# print("📁 File exists:", os.path.exists(save_path))

