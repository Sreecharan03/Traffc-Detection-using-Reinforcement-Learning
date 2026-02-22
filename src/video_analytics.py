# =============================================================
# FILE: src/video_analytics.py
# PURPOSE: Detect vehicles using YOLO + count per lane zone
#          using supervision PolygonZone
# SAMPLING: Every 5 seconds → average count → congestion level
# DEVICE: T4 GPU (auto fallback to CPU)
# CLASSES: bike=0, bus=1, car=2
# =============================================================

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
import os
import torch

# ─────────────────────────────────────────
# DEVICE SETUP — T4 GPU or CPU fallback
# ─────────────────────────────────────────

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n  Device selected: {DEVICE.upper()}")
if DEVICE == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

# ─────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────

MODEL_PATH     = "/teamspace/studios/this_studio/bestt.pt"
OUTPUT_PATH    = "/teamspace/studios/this_studio/results/output.mp4"

CLASS_NAMES    = ["bike", "bus", "car"]
ZONE_CAPACITY  = 20       # max vehicles per zone = 100% congestion
CONF_THRESHOLD = 0.3      # YOLO confidence threshold
INTERVAL_SEC   = 5        # sample every 5 seconds of video

# ─────────────────────────────────────────
# HARDCODED ZONE POLYGONS
# ─────────────────────────────────────────

ZONE_POLYGONS = {
    "North": np.array([[1721, 630],  [1740, 477],  [2308, 525],  [2265, 806]]),   # top → bottom
    "South": np.array([[1631, 1510], [1969, 1434], [1960, 2097], [1712, 2054]]),  # bottom → top
    "East":  np.array([[2300, 1160], [3298, 1127], [3336, 1607], [2333, 1531]]),  # right → left
    "West":  np.array([[590,  701],  [1685, 781],  [1773, 1093], [430,  1089]]),  # left → right
}

ZONE_COLORS = {
    "North": (255, 100, 0),
    "South": (0, 200, 0),
    "East":  (0, 0, 255),
    "West":  (200, 0, 200),
}


# ─────────────────────────────────────────
# HELPER: Compute congestion 0.0 → 1.0
# ─────────────────────────────────────────

def compute_congestion(avg_count):
    return round(min(avg_count / ZONE_CAPACITY, 1.0), 3)


# ─────────────────────────────────────────
# HELPER: Draw zone + label on frame
# ─────────────────────────────────────────

def draw_zone_info(frame, direction, polygon, avg_count, congestion, color):

    pts = polygon.reshape((-1, 1, 2))

    # Polygon border
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=3)

    # Semi-transparent fill
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color=color)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

    # Label at polygon center
    cx = int(np.mean(polygon[:, 0]))
    cy = int(np.mean(polygon[:, 1]))
    label = f"{direction}: {avg_count:.1f} avg ({int(congestion * 100)}%)"

    # Black bg for readability
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(frame, (cx - 85, cy - th - 8), (cx - 85 + tw, cy + 4), (0,0,0), -1)
    cv2.putText(frame, label, (cx - 85, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    return frame


# ─────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────

def run_video_analytics():

    # Step 1: Get video path
    print("\n" + "="*55)
    print("   SMART TRAFFIC SIGNAL - Video Analytics Module")
    print("="*55)
    print(f"  Sampling interval : every {INTERVAL_SEC} seconds")
    print(f"  Zone capacity     : {ZONE_CAPACITY} vehicles = 100%")
    print(f"  Device            : {DEVICE.upper()}")
    video_path = input("\nEnter full path to your traffic video file:\n> ").strip()

    # Step 2: Load YOLO model on GPU/CPU
    print(f"\n Loading YOLO model on {DEVICE.upper()}...")
    model = YOLO(MODEL_PATH)
    model.to(DEVICE)
    print(" Model loaded successfully.")

    # Step 3: Setup PolygonZones
    polygon_zones = {}
    for direction, polygon in ZONE_POLYGONS.items():
        polygon_zones[direction] = sv.PolygonZone(polygon=polygon)
        print(f"   {direction} zone → {len(polygon)} points")

    # Step 4: Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"\n ERROR: Cannot open video: {video_path}")
        return None

    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps          = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # How many frames = 1 interval
    frames_per_interval = fps * INTERVAL_SEC

    print(f"\n Video     : {frame_width}x{frame_height} @ {fps} FPS")
    print(f" Total     : {total_frames} frames (~{total_frames//fps}s)")
    print(f" Interval  : {frames_per_interval} frames per {INTERVAL_SEC}s step")
    print(f" Steps     : ~{total_frames // frames_per_interval} decision steps\n")

    # Step 5: Setup VideoWriter
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))
    print(f" Saving annotated output → {OUTPUT_PATH}")
    print(" Processing...\n")

    # ─────────────────────────────────────
    # SAMPLING LOOP
    # Accumulate counts for INTERVAL_SEC seconds
    # then compute average → one congestion reading
    # ─────────────────────────────────────

    frame_number    = 0
    interval_counts = {d: [] for d in ZONE_POLYGONS}  # list of per-frame counts
    all_steps       = []                               # stores each interval result
    last_avg        = {d: {"count": 0.0, "congestion": 0.0} for d in ZONE_POLYGONS}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1

        # YOLO detection on this frame
        results    = model(frame, conf=CONF_THRESHOLD,
                           verbose=False, device=DEVICE)[0]
        detections = sv.Detections.from_ultralytics(results)

        # Count vehicles per zone this frame
        for direction, zone in polygon_zones.items():
            mask  = zone.trigger(detections=detections)
            count = int(np.sum(mask))
            interval_counts[direction].append(count)

        # ── Every INTERVAL_SEC seconds → compute average ──
        if frame_number % frames_per_interval == 0:

            step_result = {}
            for direction in ZONE_POLYGONS:
                avg_count  = np.mean(interval_counts[direction])
                congestion = compute_congestion(avg_count)
                step_result[direction] = {
                    "count":      round(avg_count, 2),
                    "congestion": congestion            # Dt for DRL agent
                }
                # Reset buffer for next interval
                interval_counts[direction] = []

            all_steps.append(step_result)
            last_avg = step_result

            # Print this interval's result
            step_num = len(all_steps)
            print(f" Step {step_num} (t={step_num * INTERVAL_SEC}s) → ", end="")
            for d, info in step_result.items():
                print(f"{d}: {info['count']}v ({int(info['congestion']*100)}%)", end=" | ")
            print()

        # Draw last known averages on every frame
        for direction in ZONE_POLYGONS:
            info = last_avg[direction]
            frame = draw_zone_info(
                frame, direction,
                ZONE_POLYGONS[direction],
                info["count"],
                info["congestion"],
                ZONE_COLORS[direction]
            )

        # Draw YOLO bounding boxes
        for i in range(len(detections)):
            x1, y1, x2, y2 = map(int, detections.xyxy[i])
            cls_id = detections.class_id[i]
            conf   = detections.confidence[i]
            label  = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
            cv2.putText(frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        # Write annotated frame to output video
        writer.write(frame)

    # Step 6: Release
    cap.release()
    writer.release()

    # ─────────────────────────────────────
    # FINAL SUMMARY — All Steps
    # ─────────────────────────────────────

    print("\n" + "="*55)
    print(f"  CONGESTION SUMMARY — All {len(all_steps)} Steps")
    print("="*55)
    for i, step in enumerate(all_steps):
        print(f"\n  Step {i+1} (t={( i+1)*INTERVAL_SEC}s):")
        for d, info in step.items():
            bar = "#" * int(info["congestion"] * 20)
            print(f"    {d:6s} | {bar:<20} | {info['count']:5.1f} avg | {int(info['congestion']*100):3d}%")

    print("\n" + "="*55)
    print(f" Done! Output saved to:\n  {OUTPUT_PATH}")
    print(" Download from studio file browser to watch.\n")

    # Returns all_steps list → each step has congestion per zone
    # This feeds directly into environment.py (DRL agent input)
    return all_steps


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

if __name__ == "__main__":
    run_video_analytics()