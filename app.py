from flask import Flask, render_template, request
import os
from model_utils import predict_action

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    video = request.files["video"]
    path = os.path.join(UPLOAD_FOLDER, video.filename)
    video.save(path)
    result = predict_action(path)
    return render_template("result.html", label=result)

if __name__ == "__main__":
    app.run(debug=True)
