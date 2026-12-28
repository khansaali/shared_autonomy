"""Two-finger prosthetic hand: MuJoCo scene, vision, touch and shared control."""
import numpy as np
import cv2
import mujoco

# name: (geom type, size, half height, mass range [kg], crush limit [N])
OBJECTS = {
    "thin_cylinder": ("cylinder", "0.015 0.04", 0.04, (0.05, 0.20), 12.0),
    "box":           ("box", "0.025 0.025 0.035", 0.035, (0.10, 0.35), 18.0),
    "wide_cylinder": ("cylinder", "0.035 0.045", 0.045, (0.20, 0.50), 25.0),
}
MODES = ("manual", "vision", "vision_touch")
MU = 0.8
ALPHA = 0.8        # share of grip force from the assistance
SLIP_ON = 0.7      # slip ratio that triggers extra force
SLIP_RATE = 15.0   # extra force per second [N/s]
WINDOW = 25        # touch history given to a detector [time steps]
SLIP_SPEED = 0.003 # true slip: object falling relative to the hand [m/s]

def build_model(name, mass):
    gtype, size, h, _, _ = OBJECTS[name]
    finger = lambda side, x, sign: f"""
      <body name="{side}" pos="{x} 0 0">
        <joint name="{side}" type="slide" axis="{sign} 0 0" range="0 0.06" damping="8"/>
        <geom name="{side}_pad" type="box" size="0.006 0.015 0.025" mass="0.05"
              friction="{MU} 0.02 0.001" priority="1" rgba="0.3 0.3 0.3 1"/>
      </body>"""
    xml = f"""
    <mujoco>
      <option timestep="0.002" cone="elliptic" impratio="10"/>
      <worldbody>
        <light pos="0 0 1"/>
        <camera name="top" pos="0 0 0.6" xyaxes="1 0 0 0 1 0" fovy="30"/>
        <geom type="plane" size="0.5 0.5 0.1" rgba="0.9 0.9 0.9 1"/>
        <body name="object" pos="0 0 {h}">
          <freejoint name="object"/>
          <geom name="object" type="{gtype}" size="{size}" mass="{mass}" rgba="0.9 0.1 0.1 1"/>
        </body>
        <body name="wrist" pos="0 0 0.04" gravcomp="1">
          <joint name="lift" type="slide" axis="0 0 1" damping="60"/>
          <geom type="sphere" size="0.005" mass="0.2" contype="0" conaffinity="0" rgba="0 0 0 0"/>
          {finger("left", -0.065, 1)}
          {finger("right", 0.065, -1)}
        </body>
      </worldbody>
      <actuator>
        <motor name="left" joint="left"/>
        <motor name="right" joint="right"/>
        <position name="lift" joint="lift" kp="600" ctrlrange="0 0.15"/>
      </actuator>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)

def see_object(model, data):
    """Classify the object from the top camera. The hand is hidden from this view."""
    opt = mujoco.MjvOption()
    renderer = mujoco.Renderer(model, 240, 320)
    renderer.update_scene(data, camera="top", scene_option=opt)
    hsv = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2HSV)
    renderer.close()
    mask = cv2.inRange(hsv, (0, 80, 40), (8, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    if cv2.contourArea(c) / (w * h) > 0.9:          # fills its rectangle: a box
        return "box"
    px_per_m = 240 / (2 * 0.52 * np.tan(np.radians(15)))  # approx. top-surface depth
    return "thin_cylinder" if max(w, h) / px_per_m < 0.05 else "wide_cylinder"

def touch(model, data):
    """Mean normal and tangential contact force per pad [N]."""
    obj = model.geom("object").id
    pads = {model.geom("left_pad").id, model.geom("right_pad").id}
    normal = tangent = 0.0
    f = np.zeros(6)
    for i in range(data.ncon):
        pair = {data.contact[i].geom1, data.contact[i].geom2}
        if obj in pair and pair & pads:
            mujoco.mj_contactForce(model, data, i, f)
            normal += f[0]
            tangent += np.hypot(f[1], f[2])
    return normal / 2, tangent / 2

# Starting grip force per seen class [N]
PRESET = {"thin_cylinder": 3.0, "box": 5.0, "wide_cylinder": 7.0, None: 5.0}

def run_trial(name, mode, mass, user_force, seed=0, viewer_hook=None, pull=0.0,
              detector=None, noise=0.0, delay=0, log=None):
    """Close (0-1 s), lift (1-2.5 s), hold (2.5-4 s).
    user_force(t) returns the grip force the user asks for [N].
    pull is a surprise downward tug on the object [N], ramped in from 2.7 s.
    detector(window) -> bool replaces the threshold. noise [N] and delay
    [time steps] degrade the touch sensor. log collects (window, slipping, t)."""
    assert mode in MODES
    rng = np.random.default_rng(seed)
    model = build_model(name, mass)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    seen = see_object(model, data) if mode != "manual" else None
    force, assist, flag = 0.0, PRESET[seen], False
    peak, slip_events, slipping, grasp_time = 0.0, 0, False, None
    dt = model.opt.timestep
    sensor = np.random.default_rng(seed + 1000)
    readings, window = [], []

    for step in range(int(4.0 / dt)):
        t = step * dt
        normal, tangent = touch(model, data)
        peak = max(peak, normal)
        readings.append((normal, tangent))
        felt = np.array(readings[-1 - delay] if len(readings) > delay else (0.0, 0.0))
        if noise:
            felt = np.maximum(felt + sensor.normal(0, noise, 2), 0.0)
        readings[-1] = (normal, tangent)
        normal, tangent = felt
        window.append(felt)
        del window[:-WINDOW]
        if log is not None and step % 10 == 0 and t > 1.0 and len(window) == WINDOW:
            fall = data.joint("lift").qvel[0] - data.joint("object").qvel[2]
            log.append((np.array(window), bool(fall > SLIP_SPEED), t))
        if grasp_time is None and normal > 1.0:
            grasp_time = t
        user = user_force(t)
        if mode == "manual":
            target = user
        else:
            if mode == "vision_touch" and normal > 0.5 and len(window) == WINDOW:
                ratio = tangent / (MU * normal)      # 1.0 = about to slide
                if detector is None:
                    alarm, clear = ratio > SLIP_ON, ratio < SLIP_ON - 0.2
                else:
                    if step % 10 == 0:
                        flag = detector(np.array(window))
                    alarm, clear = flag, not flag
                if alarm:
                    assist = min(assist + SLIP_RATE * dt, 20.0)
                    if not slipping:
                        slip_events += 1
                    slipping = True
                elif clear:
                    slipping = False
            # the noisier the user signal, the more the assistance takes over
            target = 0.0 if user < 0.5 else (1 - ALPHA) * user + ALPHA * assist
        force += np.clip(target - force, -30 * dt, 30 * dt)
        data.body("object").xfrc_applied[2] = -pull * np.clip((t - 2.7) / 0.6, 0, 1)
        noisy = max(force + rng.normal(0, 0.1), 0.0)
        data.ctrl[:] = [noisy, noisy, 0.10 * np.clip((t - 1.0) / 1.5, 0, 1)]
        mujoco.mj_step(model, data)
        if viewer_hook:
            viewer_hook(model, data)

    lifted = data.body("object").xpos[2] > OBJECTS[name][2] + 0.07
    crushed = peak > OBJECTS[name][4]
    return {"object": name, "seen": seen, "mode": mode, "mass": round(mass, 3), "pull": round(pull, 2),
            "success": bool(lifted and not crushed), "lifted": bool(lifted),
            "crushed": bool(crushed), "peak_force": round(float(peak), 2),
            "slip_warnings": slip_events,
            "grasp_time": None if grasp_time is None else round(grasp_time, 3)}
