
import json
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from services.model_service import predict_default

app = Flask(__name__)
CORS(app)

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Saved evaluation metrics
METRICS_PATH = (
    PROJECT_DIR
    / "outputs"
    / "results"
    / "threshold_test_metrics.json"
)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Banking XGBoost Capstone Backend",
        "status": "running"
    })


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "project": (
            "Column-Split XGBoost Safety and "
            "Retirement Decision Harness for Banking"
        )
    })


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    if not METRICS_PATH.exists():
        return jsonify({
            "error": "Evaluation metrics file not found.",
            "path": str(METRICS_PATH)
        }), 503

    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        return jsonify({
            "success": True,
            "metrics": metrics
        })

    except json.JSONDecodeError:
        return jsonify({
            "error": "Evaluation metrics JSON is invalid."
        }), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    input_data = request.get_json(silent=True)

    if not isinstance(input_data, dict):
        return jsonify({
            "error": "Request body must be a JSON object."
        }), 400

    try:
        result = predict_default(input_data)

        return jsonify({
            "success": True,
            "result": result
        })

    except ValueError as error:
        return jsonify({
            "error": str(error)
        }), 400

    except FileNotFoundError as error:
        return jsonify({
            "error": str(error)
        }), 503

    except Exception as error:
        return jsonify({
            "error": "Prediction failed.",
            "details": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
