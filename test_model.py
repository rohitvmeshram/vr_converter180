<<<<<<< HEAD

from transformers import pipeline
try:
    depth_model = pipeline("depth-estimation", model="LiheYoung/depth-anything-small-hf", use_fast=True)
    print("Model loaded successfully!")
except Exception as e:
=======

from transformers import pipeline
try:
    depth_model = pipeline("depth-estimation", model="LiheYoung/depth-anything-small-hf", use_fast=True)
    print("Model loaded successfully!")
except Exception as e:
>>>>>>> 5360a18f (Your commit message describing changes)
    print(f"Error loading model: {str(e)}")