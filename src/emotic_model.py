# src/emotic_model.py
#
# Wrapper for Emotic Two-Stream ONNX model inference.
# Input  : Full image (Context) and Person crop (Body)
# Output : Emotion categories (list of labels), VAD values (valence, arousal, dominance)

import numpy as np
import onnxruntime as ort
import cv2

EMOTIONS = [
    'Peace', 'Affection', 'Esteem', 'Anticipation', 'Engagement', 
    'Confidence', 'Pleasure', 'Excitement', 'Surprise', 'Sympathy', 
    'Doubt/Confusion', 'Disconnect', 'Suffering', 'Pain', 'Sadness', 
    'Disquietment', 'Shame', 'Fear', 'Anger', 'Aversion', 
    'Contempt', 'Humiliation', 'Fatigue', 'Boredom', 'Sensory Pleasure', 'Hunger'
]

# ImageNet normalization constants
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

class EmoticModel:
    """
    Loads and runs the Two-Stream Emotic ONNX model.
    """

    INPUT_SIZE = 224

    def __init__(self, model_path: str):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)

        # Verify expected I/O
        input_names  = [i.name for i in self.session.get_inputs()]
        output_names = [o.name for o in self.session.get_outputs()]
        
        # Check if names match what we exported
        self.context_name = "context" if "context" in input_names else input_names[0]
        self.body_name = "body" if "body" in input_names else input_names[1]
        self.cat_name = "cats" if "cats" in output_names else output_names[0]
        self.vad_name = "vad" if "vad" in output_names else output_names[1]

    def _preprocess(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        Converts a BGR image to a normalized float32 tensor.
        Shape: (1, 3, 224, 224)
        """
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.INPUT_SIZE, self.INPUT_SIZE),
                                interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - _MEAN) / _STD
        tensor = normalized.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, H, W)
        return tensor

    def predict(self, bgr_full_img: np.ndarray, bgr_person_crop: np.ndarray, threshold: float = 0.5) -> dict:
        """
        Runs inference on context image and person crop.

        Returns:
            dict with keys: emotions (list), valence, arousal, dominance
        """
        if bgr_full_img is None or bgr_person_crop is None:
            return None

        ctx_tensor = self._preprocess(bgr_full_img)
        body_tensor = self._preprocess(bgr_person_crop)

        outputs = self.session.run(
            [self.cat_name, self.vad_name],
            {self.context_name: ctx_tensor, self.body_name: body_tensor}
        )

        cat_logits = outputs[0][0]   # (26,)
        vad_values = outputs[1][0]   # (3,)

        # Sigmoid for multi-label probabilities
        probs = 1 / (1 + np.exp(-cat_logits))
        
        detected_emotions = []
        for i, prob in enumerate(probs):
            if prob > threshold:
                detected_emotions.append({
                    "label": EMOTIONS[i],
                    "confidence": float(prob)
                })
        
        # Sort by confidence
        detected_emotions = sorted(detected_emotions, key=lambda x: x["confidence"], reverse=True)

        return {
            "emotions": detected_emotions,
            "valence": float(np.clip(vad_values[0], -1.0, 1.0)),
            "arousal": float(np.clip(vad_values[1], -1.0, 1.0)),
            "dominance": float(np.clip(vad_values[2], -1.0, 1.0)),
        }
