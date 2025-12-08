import sys, os
sys.path.append(os.path.abspath(".."))

from flask import Flask, render_template, request
from PIL import Image
from model_loader import load_model, predict

app = Flask(__name__)
model = load_model()

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        image_file = request.files["image"]
        img = Image.open(image_file.stream)
        prediction = predict(model, img)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
