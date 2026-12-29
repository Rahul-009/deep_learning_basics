from transformers import pipeline

pipe = pipeline("image-to-text", model="microsoft/trocr-base-printed")

result = pipe(path_of_image)

print(result[0]["generated_text"])
