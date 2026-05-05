"""Stream AudioMimic G1 motions into SONIC via ZMQ Protocol v1.

SONIC ZMQ Protocol v1 (joint-based) requires:
  - joint_pos  [N, 29]  f32   — joint positions in IsaacLab order
  - joint_vel  [N, 29]  f32   — joint velocities in IsaacLab order
  - body_quat  [N, 4]   f32   — root quaternion (w, x, y, z)
  - frame_index [N]     i32   — monotonically increasing frame counter

The message format uses a 1280-byte JSON header + binary payload, sent over
ZMQ PUB on topic "pose" (default port 5556).

Usage (three terminals, all from ~/GR00T-WholeBodyControl):

  Terminal 1 — MuJoCo simulator:
    source .venv_sim/bin/activate
    python gear_sonic/scripts/run_sim_loop.py

  Terminal 2 — C++ deployment (from gear_sonic_deploy/):
    bash deploy.sh --input-type zmq --zmq-host localhost --zmq-port 5556 --zmq-topic pose sim

  Terminal 3 — This streamer:
    source .venv_sim/bin/activate
    python stream_audiomimic.py --pkl ~/AudioMimic/eval/g1_motions/test_0_test_beat_g1.pkl
"""

import argparse
import json
import pickle
import struct
import time

import numpy as np
import zmq

HEADER_SIZE = 1280


def pack_zmq_message(fields_dict: dict, topic: str = "pose", version: int = 1) -> bytes:
    """Pack numpy arrays into the SONIC ZMQ binary format.

    Format: <topic_bytes> + <1280-byte JSON header padded with NULs> + <binary blobs>
    """
    fields_meta = []
    binary_parts = []

    for name, arr in fields_dict.items():
        arr = np.ascontiguousarray(arr)
        if np.issubdtype(arr.dtype, np.floating):
            dtype_str = "f32" if arr.dtype == np.float32 else "f64"
        elif np.issubdtype(arr.dtype, np.integer):
            dtype_str = "i32" if arr.dtype == np.int32 else "i64"
        else:
            raise ValueError(f"Unsupported dtype: {arr.dtype}")

        fields_meta.append({
            "name": name,
            "dtype": dtype_str,
            "shape": list(arr.shape),
        })

        if arr.dtype.byteorder == ">":
            arr = arr.astype(arr.dtype.newbyteorder("<"))
        binary_parts.append(arr.tobytes())

    header = {
        "v": version,
        "endian": "le",
        "count": 1,
        "fields": fields_meta,
    }
    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes = header_json.ljust(HEADER_SIZE, b"\x00")

    return topic.encode("utf-8") + header_bytes + b"".join(binary_parts)


def load_motion(pkl_path: str):
    """Load AudioMimic G1 pkl → (root_rot [T,4], dof_pos [T,29], fps)."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    dof_pos = data["dof_pos"]   # [T, 29]
    root_rot = data["root_rot"] # [T, 4]  quaternion
    fps = float(data.get("fps", 30.0))

    # Handle torch tensors
    if hasattr(dof_pos, "numpy"):
        dof_pos = dof_pos.numpy()
    if hasattr(root_rot, "numpy"):
        root_rot = root_rot.numpy()

    dof_pos = np.asarray(dof_pos, dtype=np.float32)
    root_rot = np.asarray(root_rot, dtype=np.float32)

    print(f"Loaded {pkl_path}")
    print(f"  frames   : {dof_pos.shape[0]}")
    print(f"  DOFs     : {dof_pos.shape[1]}")
    print(f"  FPS      : {fps}")
    print(f"  duration : {dof_pos.shape[0] / fps:.1f}s")

    return root_rot, dof_pos, fps


def compute_joint_vel(dof_pos: np.ndarray, fps: float) -> np.ndarray:
    """Finite-difference joint velocities, zero-padded at the end."""
    dt = 1.0 / fps
    vel = np.zeros_like(dof_pos)
    vel[:-1] = (dof_pos[1:] - dof_pos[:-1]) / dt
    return vel


def stream(pkl_path: str, port: int = 5556, topic: str = "pose",
           loop: bool = False, fps_override: float = None):
    """Publish AudioMimic motions over ZMQ using SONIC Protocol v1."""

    root_rot, dof_pos, fps = load_motion(pkl_path)
    if fps_override:
        fps = fps_override
    joint_vel = compute_joint_vel(dof_pos, fps)
    num_frames = dof_pos.shape[0]
    dt = 1.0 / fps

    # IsaacLab mapping for ZMQ:
    # We must remap the MuJoCo/AudioMimic joint order to IsaacLab order
    # so the SONIC WBC encoder (which was trained in IsaacLab) can correctly 
    # track the observations.
    mujoco_to_isaaclab = [
        0,  6,  12, 1,  7,  13, 2,  8,  14, 3,  9,  15, 22, 4,  10,
        16, 23, 5,  11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28
    ]
    print("  Mapping joints: MuJoCo → IsaacLab order for SONIC encoder")
    dof_pos = dof_pos[:, mujoco_to_isaaclab]
    joint_vel = joint_vel[:, mujoco_to_isaaclab]

    # Check root_rot quaternion convention:
    # AudioMimic uses [x, y, z, w], SONIC expects [w, x, y, z]
    # Detect by checking if the w component (last or first) is close to 1 at frame 0
    if abs(root_rot[0, 3]) > abs(root_rot[0, 0]):
        # w is likely at index 3 (xyzw), convert to wxyz
        print("  quat fmt : xyzw → converting to wxyz for SONIC")
        root_rot = root_rot[:, [3, 0, 1, 2]]
    else:
        print("  quat fmt : already wxyz")

    # Setup ZMQ PUB
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.bind(f"tcp://*:{port}")
    print(f"\nZMQ PUB bound on tcp://*:{port}, topic='{topic}'")
    print("Waiting 2s for subscribers …")
    time.sleep(2.0)

    global_frame = 0
    playing = True

    print(f"Streaming {num_frames} frames at {fps} FPS …\n")

    try:
        while playing:
            for i in range(num_frames):
                t0 = time.monotonic()

                # Build Protocol v1 fields (batch N=1)
                fields = {
                    "joint_pos":   dof_pos[i:i+1],              # [1, 29] f32
                    "joint_vel":   joint_vel[i:i+1],            # [1, 29] f32
                    "body_quat":   root_rot[i:i+1],             # [1, 4]  f32
                    "frame_index": np.array([global_frame], dtype=np.int32),  # [1] i32
                }

                msg = pack_zmq_message(fields, topic=topic, version=1)
                sock.send(msg)

                global_frame += 1

                if i % int(fps) == 0:
                    print(f"  frame {i:4d}/{num_frames}  t={i/fps:.1f}s")

                elapsed = time.monotonic() - t0
                remaining = dt - elapsed
                if remaining > 0:
                    time.sleep(remaining)

            if loop:
                print("  ↺ looping …")
            else:
                playing = False

    except KeyboardInterrupt:
        print("\nInterrupted.")

    print("Playback finished.")
    sock.close()
    ctx.term()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Stream AudioMimic G1 motion → SONIC ZMQ v1")
    p.add_argument("--pkl", required=True, help="Path to AudioMimic .pkl")
    p.add_argument("--port", type=int, default=5556, help="ZMQ PUB port (default 5556)")
    p.add_argument("--topic", default="pose", help="ZMQ topic (default 'pose')")
    p.add_argument("--fps", type=float, default=None, help="Override FPS")
    p.add_argument("--loop", action="store_true", help="Loop the motion")
    args = p.parse_args()

    stream(args.pkl, port=args.port, topic=args.topic, loop=args.loop, fps_override=args.fps)
