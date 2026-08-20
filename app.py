"""
RescueQuad AI — Live Simulated Demo
------------------------------------
A self-contained Streamlit app that animates a simulated search-and-rescue
quadruped exploring a synthetic rubble field, "detecting" hidden victim
markers (radar low-confidence -> visual high-confidence), and building a
live occupancy map. Everything here is a simulation for demo purposes —
there is no real robot, sensor, or hardware integration involved.

Run:
    streamlit run app.py
"""

import time
import math
import random

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(page_title="RescueQuad AI — Live Demo", layout="wide")

GRID_W, GRID_H = 40, 28          # occupancy grid resolution
FIELD_W, FIELD_H = 40.0, 28.0    # simulated field size (meters)
STEP_TIME = 0.35                 # seconds between animation ticks
ROBOT_SPEED = 1.4                # grid units per tick
RADAR_RANGE = 4.5
VISUAL_RANGE = 2.0
SECOND_ROBOT_OFFSET = (0, GRID_H - 1)


# --------------------------------------------------------------------------
# Simulation state
# --------------------------------------------------------------------------
def make_obstacles(seed=7):
    rng = random.Random(seed)
    obstacles = []
    for _ in range(14):
        x = rng.uniform(2, FIELD_W - 4)
        y = rng.uniform(2, FIELD_H - 4)
        w = rng.uniform(1.0, 3.5)
        h = rng.uniform(1.0, 3.5)
        angle = rng.uniform(0, 90)
        obstacles.append((x, y, w, h, angle))
    return obstacles


def make_victims(seed=11):
    rng = random.Random(seed)
    victims = []
    positions = [(9.0, 6.0), (30.0, 20.0)]
    for i, (x, y) in enumerate(positions):
        victims.append({
            "id": f"V{i+1}",
            "x": x + rng.uniform(-0.5, 0.5),
            "y": y + rng.uniform(-0.5, 0.5),
            "state": "undetected",   # undetected -> radar -> visual
            "confidence": 0.0,
        })
    return victims


def frontier_target(explored, current):
    """Pick a pseudo-frontier target: an unexplored cell near the
    boundary of explored space, biased outward from current position."""
    unexplored = np.argwhere(explored == 0)
    if len(unexplored) == 0:
        return current
    cx, cy = current
    # Sample a handful of candidates, weight by distance (favor moderate range)
    idxs = np.random.choice(len(unexplored), size=min(40, len(unexplored)), replace=False)
    best, best_score = None, -1e9
    for i in idxs:
        gy, gx = unexplored[i]
        d = math.hypot(gx - cx, gy - cy)
        score = -abs(d - 6.0)  # prefer targets ~6 cells away (frontier-ish)
        if score > best_score:
            best_score = score
            best = (gx, gy)
    return best if best is not None else current


def step_towards(pos, target, speed):
    x, y = pos
    tx, ty = target
    dx, dy = tx - x, ty - y
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return pos, True
    step = min(speed, dist)
    nx = x + dx / dist * step
    ny = y + dy / dist * step
    return (nx, ny), dist <= speed


def mark_explored(explored, pos, radius=3):
    gx, gy = int(round(pos[0])), int(round(pos[1]))
    y0, y1 = max(0, gy - radius), min(GRID_H, gy + radius + 1)
    x0, x1 = max(0, gx - radius), min(GRID_W, gx + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - gx) ** 2 + (yy - gy) ** 2 <= radius ** 2
    explored[y0:y1, x0:x1][mask] = 1


def init_state():
    st.session_state.obstacles = make_obstacles()
    st.session_state.victims = make_victims()
    st.session_state.explored = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
    st.session_state.robot_pos = (2.0, 2.0)
    st.session_state.robot_target = (10.0, 5.0)
    st.session_state.robot_trail = [(2.0, 2.0)]
    st.session_state.explored2 = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
    st.session_state.robot2_pos = (float(FIELD_W - 3), float(FIELD_H - 3))
    st.session_state.robot2_target = (FIELD_W - 10, FIELD_H - 8)
    st.session_state.robot2_trail = [(float(FIELD_W - 3), float(FIELD_H - 3))]
    st.session_state.mission_start = time.time()
    st.session_state.tick = 0
    st.session_state.override = False
    st.session_state.battery = 100.0
    st.session_state.log = ["Mission started. Autonomy engaged."]
    st.session_state.running = True


if "obstacles" not in st.session_state:
    init_state()


# --------------------------------------------------------------------------
# Sidebar controls
# --------------------------------------------------------------------------
st.sidebar.title("🐾 RescueQuad AI")
st.sidebar.caption("Simulated mission control — no hardware connected")

second_robot = st.sidebar.toggle("Enable second robot (multi-agent)", value=False)

override = st.sidebar.toggle("🎮 Operator override (manual control)", value=st.session_state.override)
st.session_state.override = override

if override:
    st.sidebar.info("Autonomy paused. Drag the robot with the sliders below.")
    mx = st.sidebar.slider("Robot X", 0.0, FIELD_W, st.session_state.robot_pos[0])
    my = st.sidebar.slider("Robot Y", 0.0, FIELD_H, st.session_state.robot_pos[1])
    st.session_state.robot_pos = (mx, my)
    mark_explored(st.session_state.explored, st.session_state.robot_pos, radius=3)
else:
    st.sidebar.caption("Autonomous frontier exploration running live.")

col_a, col_b = st.sidebar.columns(2)
if col_a.button("🔄 Reset mission"):
    init_state()
    st.rerun()
if col_b.button("⏸ Pause" if st.session_state.running else "▶ Resume"):
    st.session_state.running = not st.session_state.running

st.sidebar.divider()

# --------------------------------------------------------------------------
# Sidebar live mission stats
# --------------------------------------------------------------------------
elapsed = time.time() - st.session_state.mission_start
explored_pct = 100.0 * st.session_state.explored.sum() / st.session_state.explored.size
if second_robot:
    combined = np.clip(st.session_state.explored + st.session_state.explored2, 0, 1)
    explored_pct = 100.0 * combined.sum() / combined.size

st.sidebar.metric("Explored area", f"{explored_pct:0.1f}%")
st.sidebar.metric("Mission time", f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}")
st.sidebar.metric("Battery", f"{st.session_state.battery:0.0f}%")

st.sidebar.subheader("Victim tracks")
for v in st.session_state.victims:
    if v["state"] == "undetected":
        continue
    icon = "🟡" if v["state"] == "radar" else "🟢"
    label = "Radar (unconfirmed)" if v["state"] == "radar" else "Visual (confirmed)"
    st.sidebar.markdown(
        f"{icon} **{v['id']}** — {label}  \n"
        f"conf: {v['confidence']*100:0.0f}% · ({v['x']:0.1f}, {v['y']:0.1f}) m"
    )
if all(v["state"] == "undetected" for v in st.session_state.victims):
    st.sidebar.caption("No tracks yet — robot is still exploring.")

st.sidebar.subheader("Mission log")
for entry in st.session_state.log[-6:][::-1]:
    st.sidebar.text(entry)


# --------------------------------------------------------------------------
# Simulation tick (skipped while in manual override)
# --------------------------------------------------------------------------
def update_robot(pos_key, target_key, trail_key, explored_key):
    pos = st.session_state[pos_key]
    target = st.session_state[target_key]
    explored = st.session_state[explored_key]

    new_pos, reached = step_towards(pos, target, ROBOT_SPEED)
    st.session_state[pos_key] = new_pos
    st.session_state[trail_key].append(new_pos)
    if len(st.session_state[trail_key]) > 250:
        st.session_state[trail_key] = st.session_state[trail_key][-250:]

    mark_explored(explored, new_pos, radius=3)

    if reached:
        st.session_state[target_key] = frontier_target(explored, new_pos)

    return new_pos


if st.session_state.running and not override:
    robot_pos = update_robot("robot_pos", "robot_target", "robot_trail", "explored")
    if second_robot:
        # Bias second robot's frontier search toward the far side of the map
        robot2_pos = update_robot("robot2_pos", "robot2_target", "robot2_trail", "explored2")
    else:
        robot2_pos = None

    st.session_state.battery = max(0.0, st.session_state.battery - 0.08)

    # Detection logic
    for v in st.session_state.victims:
        for pos, label in [(robot_pos, "Robot-1"), (robot2_pos, "Robot-2")]:
            if pos is None:
                continue
            d = math.hypot(pos[0] - v["x"], pos[1] - v["y"])
            if v["state"] == "undetected" and d <= RADAR_RANGE:
                v["state"] = "radar"
                v["confidence"] = 0.35
                st.session_state.log.append(
                    f"[{label}] Radar micro-Doppler signature detected near {v['id']} "
                    f"(bearing/range only, unconfirmed)."
                )
            elif v["state"] == "radar" and d <= VISUAL_RANGE:
                v["state"] = "visual"
                v["confidence"] = 0.93
                st.session_state.log.append(
                    f"[{label}] Visual/thermal CONFIRMATION of {v['id']} — confidence upgraded."
                )

    st.session_state.tick += 1


# --------------------------------------------------------------------------
# Render map
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 7))
ax.set_xlim(0, FIELD_W)
ax.set_ylim(0, FIELD_H)
ax.set_aspect("equal")
ax.set_facecolor("#0e1117")
fig.patch.set_facecolor("#0e1117")
ax.tick_params(colors="#666")
for spine in ax.spines.values():
    spine.set_color("#333")

# Occupancy map shading (explored = lighter)
explored = st.session_state.explored
if second_robot:
    explored = np.clip(explored + st.session_state.explored2, 0, 1)
ax.imshow(
    explored,
    extent=(0, FIELD_W, 0, FIELD_H),
    origin="lower",
    cmap="Greys_r",
    alpha=0.25,
    vmin=0, vmax=1,
    zorder=0,
)

# Obstacles / rubble
for (x, y, w, h, angle) in st.session_state.obstacles:
    rect = patches.Rectangle(
        (x - w / 2, y - h / 2), w, h, angle=angle,
        facecolor="#8a6d3b", edgecolor="#c9a876", alpha=0.55, zorder=1
    )
    ax.add_patch(rect)

# Robot 1 trail + icon
trail = np.array(st.session_state.robot_trail)
ax.plot(trail[:, 0], trail[:, 1], color="#4fc3f7", linewidth=1.5, alpha=0.7, zorder=2)
rx, ry = st.session_state.robot_pos
ax.plot(rx, ry, marker="s", markersize=14, color="#4fc3f7", zorder=4, markeredgecolor="white")
ax.text(rx, ry + 1.1, "R1", color="#4fc3f7", ha="center", fontsize=9, weight="bold", zorder=4)

# Robot 2 trail + icon
if second_robot:
    trail2 = np.array(st.session_state.robot2_trail)
    ax.plot(trail2[:, 0], trail2[:, 1], color="#ff8a65", linewidth=1.5, alpha=0.7, zorder=2)
    rx2, ry2 = st.session_state.robot2_pos
    ax.plot(rx2, ry2, marker="s", markersize=14, color="#ff8a65", zorder=4, markeredgecolor="white")
    ax.text(rx2, ry2 + 1.1, "R2", color="#ff8a65", ha="center", fontsize=9, weight="bold", zorder=4)

# Victim markers (only once detected)
for v in st.session_state.victims:
    if v["state"] == "undetected":
        continue
    color = "#ffca28" if v["state"] == "radar" else "#66bb6a"
    ax.plot(v["x"], v["y"], marker="*", markersize=22, color=color, zorder=5, markeredgecolor="black")
    ax.text(
        v["x"], v["y"] - 1.3, f"{v['id']} {int(v['confidence']*100)}%",
        color=color, ha="center", fontsize=9, weight="bold", zorder=5
    )

ax.set_xticks([])
ax.set_yticks([])
ax.set_title(
    "Live rubble-field map — occupancy grid + victim tracks (simulated)",
    color="#ddd", fontsize=11
)

st.title("RescueQuad AI — Live Simulated Mission")
st.caption(
    "Fully synthetic demo: simulated occupancy mapping, radar→visual victim "
    "confirmation, and multi-robot coordination. No real robot or sensors involved."
)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

status_cols = st.columns(4)
status_cols[0].metric("Robots active", "2" if second_robot else "1")
status_cols[1].metric("Confirmed victims", sum(1 for v in st.session_state.victims if v["state"] == "visual"))
status_cols[2].metric("Radar-only tracks", sum(1 for v in st.session_state.victims if v["state"] == "radar"))
status_cols[3].metric("Mode", "MANUAL OVERRIDE" if override else "AUTONOMOUS")

st.markdown("---")
with st.expander("About this demo"):
    st.write(
        "This app simulates the RescueQuad AI autonomy stack end-to-end in a "
        "synthetic rubble field: frontier-based exploration, a two-branch "
        "victim-detection model (radar micro-motion for through-debris "
        "detection, followed by visual/thermal confirmation), live occupancy "
        "mapping, and optional multi-robot map sharing. Toggle 'Operator "
        "override' in the sidebar at any time to take manual control, just "
        "like the human hand-off mode in the full system design."
    )

# --------------------------------------------------------------------------
# Auto-refresh loop (continuous animation without user input)
# --------------------------------------------------------------------------
if st.session_state.running and not override:
    time.sleep(STEP_TIME)
    st.rerun()