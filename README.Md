CUSTOM AI VISION - WINDOWS PROJECT
==================================

WHAT THIS PROJECT DOES
----------------------
Train a YOLO11 object detector using your own images for these classes:
0 person
1 mobile_phone
2 laptop
3 headphones

IMPORTANT
---------
YOLO cannot learn from unlabelled pictures alone. The included annotate.py
tool lets you draw bounding boxes manually before training.

This beginner-friendly annotation workflow assumes each source image is
stored in the folder for the class being annotated. If an image contains
multiple target classes, make a copy in each relevant class folder and
annotate the relevant class in that copy.

STEP 1 - INSTALL
----------------
1. Install Python 3.10 or newer from https://www.python.org/downloads/
2. During installation, enable "Add Python to PATH".
3. Open PowerShell in this project folder.
4. Run:

   py -m pip install --upgrade pip
   py -m pip install -r requirements.txt

STEP 2 - CREATE IMAGE FOLDERS
-----------------------------
Run:

   py setup.py

Put your pictures in:
raw_images/person/
raw_images/mobile_phone/
raw_images/laptop/
raw_images/headphones/

Use JPG, JPEG, PNG, BMP, or WEBP images.
Use varied photos, angles, backgrounds, distances, and lighting.
Do not use only near-identical images.

STEP 3 - ANNOTATE
-----------------
Run:

   py annotate.py

For each image:
- A selection window opens.
- Draw a rectangle around each instance of the class for that folder.
- Press ENTER or SPACE to accept the rectangle.
- Draw another rectangle if there is another instance.
- Press C or cancel the next selection to finish that image.
- Press Q to stop the annotation program.

The tool creates dataset/data.yaml and train/valid/test image and label folders.
Review the generated labels and YAML before training.

STEP 4 - TRAIN
--------------
Run:

   py train.py

The first run downloads the pretrained yolo11n.pt checkpoint.
Training can take a while. If you get a memory error, change batch=8 in
train.py to batch=4 or batch=2.

STEP 5 - EVALUATE
-----------------
Run:

   py validate.py

STEP 6 - DETECT A NEW IMAGE
---------------------------
Run:

   python detect.py --webcam    

Choose a new image. The annotated result is saved in detected_images/.

IMPORTANT NOTES
---------------
- Test on new pictures that were not used during training.
- A model trained on these four classes only predicts these four classes.
- More correctly labelled, varied images generally help.
- The annotation tool labels only the class matching the folder.
- The default training split is approximate; with very small datasets,
  validation and test results are not meaningful.
- If you use a GPU, ensure the correct PyTorch/CUDA setup is installed.
- This project does not perform face recognition or identify people.
