# shared_autonomy
# Shared-Autonomy Grasping for a Simulated Prosthetic Hand

A MuJoCo simulation of a two-finger hand. The user sets how hard to squeeze, while vision and touch assist the grasp. A learned slip detector is compared with a fixed threshold.

## Features
- Object recognition from a simulated camera (OpenCV, three shapes)
- Grip force preset per object class
- Slip response from pad contact forces
- Blending of user command and automatic assistance
- Random forest slip detector for a noisy, delayed touch sensor

## Installation
    pip install -r requirements.txt

On headless Linux set `MUJOCO_GL=egl`. On macOS run the demo with `mjpython`.

## Usage
    python evaluate.py                              # compare the three control modes
    python evaluate.py --pull 10 --out results_pull10.csv
    python evaluate.py --help                       # all options
    python slip.py                                  # compare slip detectors
    python demo.py --object box --mode vision_touch

## Files
| File | Purpose |
|---|---|
| `sim.py` | Scene, vision, touch and control |
| `evaluate.py` | Control mode experiment |
| `slip.py` | Slip detector training and test |
| `demo.py` | Interactive viewer |
| `ros2_node.py` | Optional ROS 2 wrapper |

## Experiment 1: Do vision and touch help?
| Mode | Grip force comes from |
|---|---|
| manual | user command only |
| vision | 20% user, 80% object preset |
| vision_touch | as above, plus extra force when close to slipping |

Setup: 20 trials per object (60 per mode), random mass, random downward pull up to 6 N, noisy simulated user, clean touch sensor.

| Mode | Success | Dropped | Crushed | Mean peak force |
|---|---|---|---|---|
| manual | 57% | 42% | 2% | 6.7 N |
| vision | 80% | 20% | 0% | 6.0 N |
| vision_touch | 100% | 0% | 0% | 6.5 N |

In this test, adding vision and then touch increased grasp success.

## Experiment 2: Does learning improve slip detection?
Setup: touch noise 0.3 N, delay 20 ms. The random forest is trained on fixed-grip trials and tested on unseen ones. Closed-loop success uses 60 separate trials.

| Detector | Slip samples detected | False alarms | Success | Mean peak force |
|---|---|---|---|---|
| threshold | 51% | 13.2% | 100% | 7.0 N |
| learned | 96% | 11.8% | 100% | 6.0 N |

The learned detector found more slipping samples and used less peak force. Grasp success was the same.

![Slip detector comparison](slip_comparison.png)

## Limitations
- Simulation only; a number stands in for EMG intent decoding.
- No human participants and no real hardware.
- Three known shapes at a known position, recognised by colour.
- Contact forces and slip labels come from the simulator.
- The threshold was not re-tuned for the noisy sensor, which favours the learned detector.
- Crush limits, presets and gains were chosen by hand.
- The ROS 2 wrapper is untested.
