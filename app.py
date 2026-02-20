import streamlit as st
import cv2
import tempfile
import os
from ultralytics import YOLO
import numpy as np
import pandas as pd
from utils.centroidtracker import CentroidTracker
from utils.trackableobject import TrackableObject

st.set_page_config(page_title="Adaptive 4-Way Traffic Control", layout="wide")

EMERGENCY_CLASSES = ["ambulance", "fire_truck", "police_car"]
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]

@st.cache_resource
def load_model():
    return YOLO('yolov8n.pt')

model = load_model()

st.title("🚦 Adaptive Quadrant Traffic Control (Dynamic Signal Timing)")

# quadrant placeholders
q1, q2 = st.columns(2)
with q1: place_Q1 = st.empty()
with q2: place_Q2 = st.empty()
q3, q4 = st.columns(2)
with q3: place_Q3 = st.empty()
with q4: place_Q4 = st.empty()

col1, col2, col3, col4 = st.columns(4)
with col1: north_video = st.file_uploader("North (Q1)", type=["mp4","avi"], key="north")
with col2: south_video = st.file_uploader("South (Q2)", type=["mp4","avi"], key="south")
with col3: east_video  = st.file_uploader("East  (Q3)", type=["mp4","avi"], key="east")
with col4: west_video  = st.file_uploader("West  (Q4)", type=["mp4","avi"], key="west")

e_state = {"active": False, "lane": None}

def process_video(video_path, lane_name, placeholder):
    cap = cv2.VideoCapture(video_path)
    ct = CentroidTracker(maxDisappeared=40, maxDistance=50)
    prev_ids = set()
    unique_count = 0
    frame = 0
    emergency = False

    while True:
        ret, img = cap.read()
        if not ret:
            break
        frame += 1
        if frame % 7 != 0:
            continue
        img = cv2.resize(img, (480, 360))
        results = model(img, verbose=False)
        rects = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            label = model.names[int(box.cls[0])].lower()
            if label in EMERGENCY_CLASSES:
                emergency = True
                e_state["active"] = True
                e_state["lane"] = lane_name
            if label in VEHICLE_CLASSES:
                rects.append((x1, y1, x2, y2))
                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(img, label, (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

        objects = ct.update(rects)
        new_ids = set(objects.keys()) - prev_ids
        unique_count += len(new_ids)
        prev_ids = set(objects.keys())

        cv2.putText(img, f"{lane_name}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.putText(img, f"Unique: {unique_count}", (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        if emergency:
            cv2.putText(img, "EMERGENCY!", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        placeholder.image(img, channels="BGR", caption=f"{lane_name} — {unique_count}")
    cap.release()
    return unique_count, emergency

# Dynamic time computation based on density
def compute_signal_times(vehicle_counts):
    total = sum(vehicle_counts.values()) or 1
    times = {}
    for lane, count in vehicle_counts.items():
        # scale green time between 20 and 40 seconds
        green = 20 + int((count / total) * 20)
        yellow = 5
        times[lane] = {"green": green, "yellow": yellow}
    # compute red time = total of others’ green+yellow
    for lane in times.keys():
        red = sum(v["green"] + v["yellow"] for k, v in times.items() if k != lane)
        times[lane]["red"] = red
    return times

if st.button("▶ Start Analysis"):
    lanes = {
        "North": (north_video, place_Q1),
        "South": (south_video, place_Q2),
        "East":  (east_video,  place_Q3),
        "West":  (west_video,  place_Q4)
    }
    counts = {}

    for lane, (upload, ph) in lanes.items():
        if upload:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tmp.write(upload.read()); tmp.flush(); tmp.close()
            cnt, emer = process_video(tmp.name, lane, ph)
            counts[lane] = cnt
            os.remove(tmp.name)
        else:
            ph.text(f"No video uploaded for {lane}")
            counts[lane] = 0

    st.subheader("🚗 Vehicle Count Summary")
    st.json(counts)

    if e_state["active"]:
        lane = e_state["lane"]
        st.error(f"🚨 Emergency detected at {lane} — immediate GREEN")
        for l in lanes:
            if l == lane:
                st.success(f"{l} = GREEN (priority)")
            else:
                st.warning(f"{l} = RED")
    else:
        sorted_lanes = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        order = [l for l, _ in sorted_lanes]
        st.success("✅ Adaptive cycle computed")
        st.write("Signal priority (first → last):")
        for i, l in enumerate(order, 1):
            st.write(f"{i}. {l} — {counts[l]} vehicles")
        st.info(f"Green sequence: {' → '.join(order)}")

        # compute dynamic timing
        signal_times = compute_signal_times(counts)

        # --- DASHBOARD SECTION ---
        st.markdown("### 🚦 Traffic Signal Dashboard with Timing")

        dash_cols = st.columns(4)
        for i, lane in enumerate(["North", "South", "East", "West"]):
            with dash_cols[i]:
                if lane == order[0]:
                    color = "🟢"
                    status = "Green (Go)"
                elif lane == order[1]:
                    color = "🟡"
                    status = "Yellow (Prepare)"
                else:
                    color = "🔴"
                    status = "Red (Stop)"
                t = signal_times[lane]
                st.markdown(f"### {lane}\n{color} **{status}**")
                st.write(f"🟢 Green: {t['green']} sec")
                st.write(f"🟡 Yellow: {t['yellow']} sec")
                st.write(f"🔴 Red: {t['red']} sec")

        # --- BAR CHART ---
        st.markdown("### 📊 Vehicle Density vs Signal Timing")
        df = pd.DataFrame([
            {"Lane": l, "Vehicles": counts[l], "Green Time (sec)": signal_times[l]["green"]}
            for l in counts
        ])
        st.bar_chart(df.set_index("Lane"))
