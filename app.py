# emofer_fusion.py
#
# Joint FER2013 + Emotic Fusion Dashboard.
# Uses FER facial micro-expressions to "sanity check" Emotic contextual predictions.
# Fixes the "Shame/Pain at a Party" problem.

import cv2
import numpy as np
import os
import sys
import argparse
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from yunet import YuNet
from emotic_model import EmoticModel
from vad_model import VADModel # This is our FER model wrapper

# --- Configuration ------------------------------------------------------------

YUNET_MODEL       = "models/face_detection_yunet_2023mar.onnx"
EMOTIC_MODEL_PATH = "models/emotic/emotic.onnx"
FER_MODEL_PATH    = "models/vad_multitask.onnx"

EMOTION_INTERVAL  = 2       
EMOTION_THRESHOLD = 0.2
SMOOTHING_WINDOW  = 12   # Increased for much smoother transitions
LABEL_STABILITY_THRESHOLD = 0.7 # New: Label must appear in 70% of history to change

# Map FER labels to Conclusion strings
FER_MAP = {
    'happy': 'Happiness',
    'sad': 'Sadness',
    'angry': 'Anger',
    'disgust': 'Aversion',
    'fear': 'Fear',
    'surprise': 'Surprise',
    'neutral': 'Neutral'
}

# Advanced Filtering Rules: What Emotic labels to suppress based on FER
SUPPRESS_RULES = {
    'happy': ['Sadness', 'Suffering', 'Pain', 'Disquietment', 'Shame', 'Humiliation', 'Aversion', 'Grief', 'Disconnect'],
    'sad':   ['Happiness', 'Pleasure', 'Excitement', 'Peace', 'Affection', 'Esteem', 'Confidence', 'Sensory Pleasure'],
    'angry': ['Peace', 'Affection', 'Happiness', 'Pleasure', 'Sympathy'],
    'fear':  ['Confidence', 'Peace', 'Happiness', 'Esteem'],
    'disgust': ['Affection', 'Happiness', 'Pleasure', 'Peace'],
    'neutral': ['Excitement', 'Pain', 'Suffering', 'Anger', 'Fear', 'Humiliation', 'Pleasure', 'Annoyance', 'Aversion', 'Shame', 'Sadness', 'Disconnect']
}

# --- UI Drawing ---------------------------------------------------------------

COLOR_FACE = (0, 255, 0)      # Green
COLOR_BODY = (255, 255, 0)    # Cyan
COLOR_PANEL = (20, 20, 20)
COLOR_TEXT = (255, 255, 255)
COLOR_BAR_V = (100, 220, 100)
COLOR_BAR_A = (100, 160, 255)
COLOR_BAR_D = (200, 130, 255)

SIDEBAR_WIDTH = 300
MIN_UI_HEIGHT = 550 

# --- UI Drawing ---------------------------------------------------------------

def draw_info_panel(frame, fer_res, emotic_res):
    h, w = frame.shape[:2]
    canvas_h = max(h, MIN_UI_HEIGHT)
    panel = np.zeros((canvas_h, SIDEBAR_WIDTH, 3), dtype=np.uint8)
    panel[:] = COLOR_PANEL
    
    if h < canvas_h:
        padded_frame = np.zeros((canvas_h, w, 3), dtype=np.uint8)
        padded_frame[0:h, 0:w] = frame
        frame = padded_frame
    
    # --- 1. CONCLUSION REPORT (The Unified Result) ---
    cv2.putText(panel, "CONCLUSION REPORT", (15, 30), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    y_offset = 60
    
    conclusion_list = []
    if fer_res:
        fer_emo = fer_res['emotion']
        fer_conf = fer_res['confidence']
        fer_v = fer_res['valence']
        
        # Rule: Lower threshold for negative emotions (sad, angry, fear)
        # because they are usually harder to detect than happy
        is_negative = fer_emo in ['sad', 'angry', 'fear', 'disgust']
        threshold = 0.3 if is_negative else 0.4
        
        if fer_conf > threshold or fer_emo == 'neutral':
            fer_label = FER_MAP.get(fer_emo, fer_emo.capitalize())
            conclusion_list.append(fer_label)
        
        if emotic_res:
            # Get suppression list for current face emotion
            suppress_list = SUPPRESS_RULES.get(fer_emo, [])
            
            # --- "Neutral" Filter Relief ---
            # If face is neutral but valence is slightly negative (feeling down),
            # don't suppress sadness/shame context.
            if fer_emo == 'neutral' and fer_v < -0.1:
                if 'Sadness' in suppress_list: suppress_list.remove('Sadness')
                if 'Shame' in suppress_list: suppress_list.remove('Shame')
                if 'Disconnect' in suppress_list: suppress_list.remove('Disconnect')

            # Add top 2 Emotic emotions that aren't suppressed by the face
            added_count = 0
            for emo in emotic_res["emotions"]:
                if added_count >= 2: break
                label = emo['label']
                
                # Bi-directional Filter check
                if label in suppress_list: continue
                if label not in conclusion_list:
                    conclusion_list.append(label)
                    added_count += 1
    
    # Format: (Happiness, Engagement, Excitement)
    report_str = "(" + ", ".join(conclusion_list) + ")" if conclusion_list else "(Analyzing...)"
    
    # Handle long strings by wrapping
    wrapped_text = [report_str[i:i+35] for i in range(0, len(report_str), 35)]
    for line in wrapped_text:
        cv2.putText(panel, line, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        y_offset += 20

    y_offset += 15
    # --- 2. FER Section (Raw 7 labels) ---
    cv2.putText(panel, "FACIAL (MICRO 7-LBL):", (15, y_offset), cv2.FONT_HERSHEY_DUPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    y_offset += 25
    if fer_res:
        cv2.putText(panel, f"{fer_res['emotion'].upper()}", (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.putText(panel, f"{fer_res['confidence']:.0%}", (SIDEBAR_WIDTH - 60, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    
    y_offset += 40
    # --- 3. Emotic Section (Raw) ---
    cv2.putText(panel, "CONTEXT (MACRO TOP 5):", (15, y_offset), cv2.FONT_HERSHEY_DUPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    y_offset += 25
    if emotic_res:
        for i, emo in enumerate(emotic_res["emotions"][:5]): # Show top 5
            cv2.putText(panel, f"- {emo['label']}", (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, f"{emo['confidence']:.0%}", (SIDEBAR_WIDTH - 60, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
            y_offset += 20

    y_offset = canvas_h - 160
    # 3. Combined VAD Section
    cv2.putText(panel, "FUSED VAD INTENSITY:", (15, y_offset), cv2.FONT_HERSHEY_DUPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    y_offset += 30
    
    if fer_res and emotic_res:
        # We average FER and Emotic VAD for maximum stability
        v = (fer_res['valence'] + emotic_res['valence']) / 2
        a = (fer_res['arousal'] + emotic_res['arousal']) / 2
        d = emotic_res['dominance'] # Only Emotic has good Dominance
        
        for label, val, color in [("Valence", v, COLOR_BAR_V), ("Arousal", a, COLOR_BAR_A), ("Dominance", d, COLOR_BAR_D)]:
            cv2.putText(panel, f"{label}: {val:+.2f}", (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TEXT, 1, cv2.LINE_AA)
            cv2.rectangle(panel, (15, y_offset + 8), (SIDEBAR_WIDTH - 30, y_offset + 18), (50, 50, 50), -1)
            fill_w = int((val + 1) / 2 * (SIDEBAR_WIDTH - 45))
            cv2.rectangle(panel, (15, y_offset + 8), (15 + fill_w, y_offset + 18), color, -1)
            y_offset += 40

    return np.hstack((frame, panel))

# --- Main Pipeline ------------------------------------------------------------

def process_frame(frame, face_det, body_det, emotic_model, fer_model, cache, count):
    h, w = frame.shape[:2]
    
    yolo_results = body_det(frame, classes=[0], verbose=False)[0]
    face_det.setInputSize([w, h])
    faces = face_det.infer(frame)

    f_res, e_res = None, None
    
    if len(yolo_results.boxes) > 0:
        # 1. Select largest body
        areas = [(b.xyxy[0][2]-b.xyxy[0][0])*(b.xyxy[0][3]-b.xyxy[0][1]) for b in yolo_results.boxes]
        main_idx = np.argmax(areas)
        p_box = yolo_results.boxes[main_idx].xyxy[0].cpu().numpy().astype(int)
        
        # 2. Find face inside that body
        matched_face = None
        if faces is not None:
            for face in faces:
                fx, fy, fw, fh = [int(v) for v in face[:4]]
                if p_box[0] <= (fx+fw//2) <= p_box[2] and p_box[1] <= (fy+fh//2) <= p_box[3]:
                    matched_face = [fx, fy, fw, fh]
                    break
        
        # 3. Predict Both Models
        if count % EMOTION_INTERVAL == 0 or "main" not in cache:
            # Emotic (Full + Body)
            new_e_res = emotic_model.predict(frame, frame[p_box[1]:p_box[3], p_box[0]:p_box[2]], threshold=EMOTION_THRESHOLD)
            
            # FER (Face)
            new_f_res = None
            if matched_face:
                new_f_res = fer_model.predict(frame[matched_face[1]:matched_face[1]+matched_face[3], matched_face[0]:matched_face[0]+matched_face[2]])
            
            # --- Smoothing Logic ---
            if "history" not in cache:
                cache["history"] = {"v": [], "a": [], "d": [], "fer_labels": [], "emotic_labels": []}
            
            # If both detected, add to history for smoothing
            if new_f_res and new_e_res:
                v_fused = (new_f_res['valence'] + new_e_res['valence']) / 2
                a_fused = (new_f_res['arousal'] + new_e_res['arousal']) / 2
                d_fused = new_e_res['dominance']
                
                # VAD Numeric Smoothing
                cache["history"]["v"].append(v_fused)
                cache["history"]["a"].append(a_fused)
                cache["history"]["d"].append(d_fused)
                # Label Smoothing (Strings)
                cache["history"]["fer_labels"].append(new_f_res['emotion'])
                # Store the list of emotic categories found in this frame
                cache["history"]["emotic_labels"].append([e['label'] for e in new_e_res["emotions"]])
                
                # Keep only SMOOTHING_WINDOW frames
                for k in cache["history"].keys():
                    if len(cache["history"][k]) > SMOOTHING_WINDOW:
                        cache["history"][k].pop(0)
                
                # 1. Average VAD (smooth movement)
                avg_v = sum(cache["history"]["v"]) / len(cache["history"]["v"])
                avg_a = sum(cache["history"]["a"]) / len(cache["history"]["a"])
                avg_d = sum(cache["history"]["d"]) / len(cache["history"]["d"])
                new_f_res['valence'], new_e_res['valence'] = avg_v, avg_v
                new_f_res['arousal'], new_e_res['arousal'] = avg_a, avg_a
                new_e_res['dominance'] = avg_d
                
                # 2. Majority Vote for FER label (prevent label flickering)
                from collections import Counter
                most_common_fer = Counter(cache["history"]["fer_labels"]).most_common(1)[0][0]
                new_f_res['emotion'] = most_common_fer
                
                # 3. Label Consistency for Emotic (filter out noise)
                # We only keep emotic labels that appeared in enough history frames
                all_emotic_seen = [lbl for sublist in cache["history"]["emotic_labels"] for lbl in sublist]
                counts = Counter(all_emotic_seen)
                
                # Filter the current emotions list by checking historical consistency
                refined_emotions = []
                for emo in new_e_res["emotions"]:
                    if counts[emo['label']] / len(cache["history"]["emotic_labels"]) >= LABEL_STABILITY_THRESHOLD:
                        refined_emotions.append(emo)
                
                new_e_res["emotions"] = refined_emotions
                
            cache["main"] = (new_f_res, new_e_res, p_box, matched_face)
        
        f_res, e_res, p_box, matched_face = cache["main"]
        
        # Draw boxes
        cv2.rectangle(frame, (p_box[0], p_box[1]), (p_box[2], p_box[3]), COLOR_BODY, 2)
        if matched_face:
            cv2.rectangle(frame, (matched_face[0], matched_face[1]), (matched_face[0]+matched_face[2], matched_face[1]+matched_face[3]), COLOR_FACE, 2)

    return draw_info_panel(frame, f_res, e_res)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str)
    parser.add_argument("--webcam", action="store_true")
    args = parser.parse_args()

    face_det = YuNet(modelPath=YUNET_MODEL, confThreshold=0.4)
    body_det = YOLO('yolov8n.pt')
    body_det.to('cpu') # Safety
    
    emotic_m = EmoticModel(EMOTIC_MODEL_PATH)
    fer_m    = VADModel(FER_MODEL_PATH)
    cache = {}

    if args.image:
        img = cv2.imread(args.image)
        if img is not None:
            cv2.imshow("AI Fusion Dashboard", process_frame(img, face_det, body_det, emotic_m, fer_m, cache, 0))
            cv2.waitKey(0)
    elif args.webcam:
        cap = cv2.VideoCapture(0)
        c = 0
        while True:
            ret, img = cap.read()
            if not ret: break
            c += 1
            cv2.imshow("AI Fusion Dashboard", process_frame(img, face_det, body_det, emotic_m, fer_m, cache, c))
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
