# MVRP: AI-Assisted Navigation System for the Visually Impaired

An intelligent, low-latency computer vision prototype designed to help completely blind individuals navigate safely using real-time object detection and monocular depth estimation. 

The system processes real-time video streams, maps physical environments into spatial zones, filters out repetitive audio alerts, and delivers actionable, non-blocking voice directions through headphones.

---

## Features

*   **Real-Time Object Hazard Mapping:** Leverages **YOLOv8** to track structural obstacles (benches, chairs, couches) directly within the user's path.
*   **Monocular Depth Estimation:** Integrates **MiDaS (Small)** to approximate relative distances of objects on the fly without requiring specialized depth hardware.
*   **Intelligent Anti-Looping Voice Alerts:** Uses a specialized token-bucket-style alert manager that speaks a warning once, silences itself during continuous exposure to give the user time to react, and reminds them only after a custom cooldown period.
*   **Zero-Lag Audio Performance:** Employs native cross-platform C-bindings (`pyttsx3`) to speak directly to the audio hardware, completely bypassing slow process-spawning mechanisms like Windows PowerShell to maintain immediate latency.
*   **Zone-Based Navigation Logic:** Automatically divides the camera frame into Left, Center, and Right corridors to compute immediate bypass vectors.

---

## Repository Structure

```text
MVRP/
│
├── prototype.py        # Main computer vision & navigation engine
├── gpu.py             # Device hardware optimization & diagnostic script
├── requirements.txt   # System package dependencies
├── .gitignore         # Prevents heavy tracking of venv and model weights
└── README.md          # Project documentation

## Team

Built as a robotics project by Uday Mahajan and one teammate.
