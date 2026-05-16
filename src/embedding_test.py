from deepface import DeepFace   #Loads DeepFace into your program
print("Starting embedding...")


# loads and runs a neural network model inside that function.
result = DeepFace.represent(
    img_path="../data/raw_images/1001.jpg",
    model_name="VGG-Face", #Facenet
    enforce_detection=False  #Even if face detection is weak → still try
)
#Embedding = fingerprint (but numeric) Analogy
embedding = result[0]["embedding"]

print("Number of people:", len(result))
print("Total Features of the face:", len(embedding))
print("First 5 values:", embedding[:50])


# DeepFace.represent() = wrapper

# Inside:
#    → loads brain (model)
#    → feeds face
#    → gets identity numbers