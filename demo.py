"""Interactive demo: you choose the grip command from the keyboard."""
import argparse
import time
import mujoco.viewer
from sim import OBJECTS, MODES, run_trial

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--object", choices=OBJECTS, default="box")
    p.add_argument("--mode", choices=MODES, default="vision_touch")
    p.add_argument("--mass", type=float, default=0.25)
    a = p.parse_args()
    force = float(input("How hard should the hand squeeze? [1-20 N]: ") or 6)
    viewer = None

    def show(model, data):
        nonlocal viewer
        if viewer is None:
            viewer = mujoco.viewer.launch_passive(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

    print(run_trial(a.object, a.mode, a.mass, lambda t: force, viewer_hook=show))
    input("Press Enter to close.")
    viewer.close()

if __name__ == "__main__":
    main()
