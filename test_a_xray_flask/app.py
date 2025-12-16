import time
import torch
import numpy as np
import cv2
from flask import Flask, request, render_template, jsonify


from xray_model import load_model

from preprocessing import load_and_preprocess
from explainability import generate_heatmap
from utils import validate_file

app = Flask(__name__)

# load model ONCE
model, PATHOLOGIES = load_model()

@app.route("/", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        try:
            file = request.files.get("file")
            validate_file(file)

            img_tensor, preprocess_ms = load_and_preprocess(file)
            img_tensor = img_tensor.to(next(model.parameters()).device)

            start = time.time()
            with torch.no_grad():
                outputs = model(img_tensor)
                probs = torch.sigmoid(outputs).cpu().numpy()[0]
            inference_ms = (time.time() - start) * 1000

            predictions = dict(zip(PATHOLOGIES, probs.tolist()))

       
            top_idx = int(np.argmax(probs))
            heatmap = generate_heatmap(model, img_tensor, top_idx)

            # Prepare original image 
            orig = img_tensor.cpu().numpy()[0, 0] 
            orig = (orig - orig.min()) / (orig.max() - orig.min())
            orig = (orig * 255).astype(np.uint8)
            orig = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)  

            # Prepare heatmap
            heatmap_uint8 = (heatmap * 255).astype(np.uint8)  
            heatmap_uint8 = cv2.resize(
                heatmap_uint8, (orig.shape[1], orig.shape[0])
            )

            heatmap_color = cv2.applyColorMap(
                heatmap_uint8, cv2.COLORMAP_JET
            )  

            #Safe overlay 
            overlay = cv2.addWeighted(
                orig, 0.6,
                heatmap_color, 0.4,
                0
            )

            heatmap_path = "static/outputs/heatmap.png"
            cv2.imwrite(heatmap_path, overlay)




            return render_template(
                "results.html",
                predictions=predictions,
                heatmap_path=heatmap_path,
                preprocess_ms=round(preprocess_ms, 2),
                inference_ms=round(inference_ms, 2),
                top_class=PATHOLOGIES[top_idx]
            )

        except Exception as e:
            return render_template("upload.html", error=str(e))

    return render_template("upload.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        file = request.files.get("file")
        validate_file(file)

        img_tensor, preprocess_ms = load_and_preprocess(file)
        img_tensor = img_tensor.to(next(model.parameters()).device)

        start = time.time()
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.sigmoid(outputs).cpu().numpy()[0]
        inference_ms = (time.time() - start) * 1000

        return jsonify({
            "predictions": dict(zip(PATHOLOGIES, probs.tolist())),
            "latency": {
                "preprocess_ms": round(preprocess_ms, 2),
                "inference_ms": round(inference_ms, 2)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)