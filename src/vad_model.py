# src/vad_model.py
#
# Wrapper for VAD multi-task ONNX model inference.
# Input  : face crop (BGR or RGB numpy array)
# Output : emotion label (str), valence (float), arousal (float), dominance (float)

import numpy as np
import onnxruntime as ort
import cv2


CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# VAD reference values per class (for display / downstream use)
VAD_REFERENCE = {
    "angry":    (-1.00,  0.75,  0.50),
    "disgust":  (-0.50,  0.25,  0.25),
    "fear":     (-0.75,  0.50, -0.75),
    "happy":    ( 0.75,  0.50,  0.25),
    "neutral":  ( 0.00,  0.00,  0.00),
    "sad":      (-0.75, -0.25, -0.50),
    "surprise": ( 0.25,  0.75, -0.25),
}

# Emotic 26 Categories VAD Centroids (Mapped from Emotic paper distributions)
# Scale: [-1, 1]
EMOTIC_26_VAD = {
    'Peace': (0.75, -0.25, 0.35),
    'Affection': (0.85, 0.25, 0.30),
    'Esteem': (0.70, 0.35, 0.75),
    'Anticipation': (0.55, 0.30, 0.35),
    'Engagement': (0.50, 0.45, 0.45),
    'Confidence': (0.80, 0.40, 0.85),
    'Pleasure': (0.90, 0.35, 0.45),
    'Excitement': (0.80, 0.85, 0.55),
    'Surprise': (0.45, 0.75, -0.15),
    'Sympathy': (0.65, -0.15, 0.15),
    'Doubt/Confusion': (-0.15, 0.35, -0.45),
    'Disconnect': (-0.25, -0.35, -0.15),
    'Suffering': (-0.85, 0.45, -0.65),
    'Pain': (-0.95, 0.65, -0.55),
    'Sadness': (-0.85, -0.35, -0.65),
    'Disquietment': (-0.45, 0.35, -0.25),
    'Shame': (-0.65, 0.15, -0.75),
    'Fear': (-0.80, 0.75, -0.85),
    'Anger': (-0.85, 0.75, 0.45),
    'Aversion': (-0.75, 0.45, -0.15),
    'Contempt': (-0.55, 0.25, 0.45),
    'Humiliation': (-0.85, 0.25, -0.85),
    'Fatigue': (-0.35, -0.75, -0.25),
    'Boredom': (-0.45, -0.65, -0.35),
    'Sensory Pleasure': (0.85, 0.25, 0.40),
    'Hunger': (-0.15, 0.25, -0.15)
}

# ImageNet normalization constants
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class VADModel:
    """
    Loads and runs the multi-task VAD ONNX model.

    Usage:
        model  = VADModel("models/vad_multitask.onnx")
        result = model.predict(face_crop_bgr)
        print(result)
        # {
        #   "emotion": "happy",
        #   "valence": 0.72,
        #   "arousal": 0.48,
        #   "dominance": 0.31,
        #   "confidence": 0.91,
        #   "emotic_labels": [{"label": "Pleasure", "score": 0.95}, ...]
        # }
    """

    INPUT_SIZE = 224

    def __init__(self, model_path: str):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)

        # Verify expected I/O
        input_names  = [i.name for i in self.session.get_inputs()]
        output_names = [o.name for o in self.session.get_outputs()]
        assert "face_crop"  in input_names,  f"Unexpected input names: {input_names}"
        assert "cls_logits" in output_names, f"Unexpected output names: {output_names}"
        assert "vad"        in output_names, f"Unexpected output names: {output_names}"

    def _preprocess(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        Converts a BGR face crop to a normalized float32 tensor.
        Shape: (1, 3, 224, 224)
        """
        rgb   = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.INPUT_SIZE, self.INPUT_SIZE),
                                interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - _MEAN) / _STD
        tensor     = normalized.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, H, W)
        return tensor

    def predict(self, bgr_face_crop: np.ndarray) -> dict:
        """
        Runs inference on a single face crop.

        Args:
            bgr_face_crop: numpy array in BGR format (from OpenCV).
                            Any size — will be resized internally.

        Returns:
            dict with keys: emotion, valence, arousal, dominance, confidence, emotic_labels
            Returns None if the input is invalid.
        """
        if bgr_face_crop is None or bgr_face_crop.size == 0:
            return None

        tensor  = self._preprocess(bgr_face_crop)
        outputs = self.session.run(
            ["cls_logits", "vad"],
            {"face_crop": tensor}
        )

        cls_logits = outputs[0][0]   # (7,)
        vad_values = outputs[1][0]   # (3,)

        # Softmax for confidence score
        exp_logits = np.exp(cls_logits - cls_logits.max())
        probs      = exp_logits / exp_logits.sum()

        class_idx  = int(np.argmax(probs))
        emotion    = CLASS_NAMES[class_idx]
        confidence = float(probs[class_idx])

        valence    = float(np.clip(vad_values[0], -1.0, 1.0))
        arousal    = float(np.clip(vad_values[1], -1.0, 1.0))
        dominance  = float(np.clip(vad_values[2], -1.0, 1.0))

        # --- "Happy" Sensitivity Reduction (Valence Gating) ---
        if emotion == "happy" and valence < 0.3:
            emotion = "neutral"
            neutral_idx = CLASS_NAMES.index("neutral")
            confidence = float(probs[neutral_idx])

        # --- "Sad" Sensitivity Boost (Valence Gating) ---
        # If the model thinks it's neutral but the valence is very negative,
        # it's likely a suppressed "sad" expression.
        if emotion == "neutral" and valence < -0.25:
            emotion = "sad"
            sad_idx = CLASS_NAMES.index("sad")
            confidence = float(probs[sad_idx])

        # --- Dynamic Mapping to 26 Emotic Labels ---
        emotic_scores = []
        for label, ref in EMOTIC_26_VAD.items():
            # Euclidean distance
            dist = np.sqrt((valence - ref[0])**2 + (arousal - ref[1])**2 + (dominance - ref[2])**2)
            # Similarity score: 1 / (1 + dist)
            score = 1.0 / (1.0 + dist)
            emotic_scores.append({"label": label, "confidence": float(score)})
        
        # Sort by confidence
        emotic_scores = sorted(emotic_scores, key=lambda x: x["confidence"], reverse=True)

        return {
            "emotion":   emotion,
            "valence":   round(valence,   3),
            "arousal":   round(arousal,   3),
            "dominance": round(dominance, 3),
            "confidence": round(confidence, 3),
            "emotic_labels": emotic_scores
        }

    def predict_batch(self, bgr_face_crops: list) -> list:
        """
        Runs inference on a list of face crops.
        Returns a list of result dicts in the same order.
        Invalid crops return None.
        """
        return [self.predict(crop) for crop in bgr_face_crops]