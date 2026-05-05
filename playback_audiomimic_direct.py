"""直接回放 AudioMimic 动作到 MuJoCo sim（跳过 SONIC WBC 策略）。

通过 DDS 直接发送 LowCmd（PD 位置控制）给 MuJoCo sim，
不需要 C++ deploy / SONIC 策略。适合快速验证动作效果。

用法（只需 2 个终端）：

  Terminal 1 — MuJoCo 仿真器：
    cd ~/GR00T-WholeBodyControl
    source .venv_sim/bin/activate
    python gear_sonic/scripts/run_sim_loop.py

  Terminal 2 — 直接回放：
    cd ~/GR00T-WholeBodyControl
    source .venv_sim/bin/activate
    python playback_audiomimic_direct.py --pkl ~/AudioMimic/eval/g1_motions/test_0_test_beat_g1.pkl --loop
"""

import argparse
import pickle
import time

import numpy as np

# Unitree SDK2 Python imports
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_


# G1 default standing joint positions (29 DOFs)
G1_DEFAULT_POS = np.zeros(29, dtype=np.float64)

# PD gains for G1 joints (reasonable defaults for tracking)
# Lower body (legs): higher stiffness for stability
# Upper body (arms): lower stiffness for compliance
G1_KP = np.array([
    # Left leg (6): hip_yaw, hip_roll, hip_pitch, knee, ankle_pitch, ankle_roll
    200.0, 200.0, 200.0, 300.0, 40.0, 40.0,
    # Right leg (6)
    200.0, 200.0, 200.0, 300.0, 40.0, 40.0,
    # Waist (3): yaw, roll, pitch
    200.0, 200.0, 200.0,
    # Left arm (7): shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw
    80.0, 80.0, 40.0, 80.0, 20.0, 20.0, 20.0,
    # Right arm (7)
    80.0, 80.0, 40.0, 80.0, 20.0, 20.0, 20.0,
], dtype=np.float64)

G1_KD = np.array([
    # Left leg
    5.0, 5.0, 5.0, 8.0, 2.0, 2.0,
    # Right leg
    5.0, 5.0, 5.0, 8.0, 2.0, 2.0,
    # Waist
    5.0, 5.0, 5.0,
    # Left arm
    2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0,
    # Right arm
    2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0,
], dtype=np.float64)


def load_motion(pkl_path: str):
    """Load AudioMimic G1 pkl → (dof_pos [T,29], fps)."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    dof_pos = data["dof_pos"]  # [T, 29]
    fps = float(data.get("fps", 30.0))

    if hasattr(dof_pos, "numpy"):
        dof_pos = dof_pos.numpy()
    dof_pos = np.asarray(dof_pos, dtype=np.float64)

    print(f"Loaded {pkl_path}")
    print(f"  frames   : {dof_pos.shape[0]}")
    print(f"  DOFs     : {dof_pos.shape[1]}")
    print(f"  FPS      : {fps}")
    print(f"  duration : {dof_pos.shape[0] / fps:.1f}s")

    return dof_pos, fps


def playback(pkl_path: str, loop: bool = False, fps_override: float = None,
             kp_scale: float = 1.0, kd_scale: float = 1.0):
    """直接通过 DDS LowCmd 回放动作到 MuJoCo sim。"""

    dof_pos, fps = load_motion(pkl_path)
    if fps_override:
        fps = fps_override
    num_frames = dof_pos.shape[0]
    dt = 1.0 / fps

    kp = G1_KP * kp_scale
    kd = G1_KD * kd_scale

    # Initialize DDS
    ChannelFactoryInitialize(0, "lo")
    cmd_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    cmd_pub.Init()

    print(f"\n直接 DDS 回放模式（跳过 SONIC WBC）")
    print(f"KP scale: {kp_scale}, KD scale: {kd_scale}")
    print(f"等待 2 秒让 MuJoCo sim 连接…")
    time.sleep(2.0)

    print(f"开始回放 {num_frames} 帧 @ {fps} FPS\n")

    playing = True
    try:
        while playing:
            for i in range(num_frames):
                t0 = time.monotonic()

                # Build LowCmd message
                cmd = unitree_hg_msg_dds__LowCmd_()

                # Set each motor's target position + PD gains
                for j in range(min(29, len(cmd.motor_cmd))):
                    cmd.motor_cmd[j].mode = 1  # servo mode
                    cmd.motor_cmd[j].q = float(dof_pos[i, j])
                    cmd.motor_cmd[j].dq = 0.0
                    cmd.motor_cmd[j].tau = 0.0
                    cmd.motor_cmd[j].kp = float(kp[j])
                    cmd.motor_cmd[j].kd = float(kd[j])

                cmd_pub.Write(cmd)

                if i % int(fps) == 0:
                    print(f"  frame {i:4d}/{num_frames}  t={i / fps:.1f}s")

                elapsed = time.monotonic() - t0
                remaining = dt - elapsed
                if remaining > 0:
                    time.sleep(remaining)

            if loop:
                print("  ↺ 循环回放 …")
            else:
                playing = False

    except KeyboardInterrupt:
        print("\n中断。")

    # 停止：发送零力矩命令
    cmd = unitree_hg_msg_dds__LowCmd_()
    for j in range(29):
        cmd.motor_cmd[j].mode = 1
        cmd.motor_cmd[j].q = float(dof_pos[-1, j])  # hold last pose
        cmd.motor_cmd[j].kp = float(kp[j])
        cmd.motor_cmd[j].kd = float(kd[j])
    cmd_pub.Write(cmd)

    print("回放结束。")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="直接回放 AudioMimic 动作到 MuJoCo（跳过 SONIC WBC）")
    p.add_argument("--pkl", required=True, help="AudioMimic .pkl 路径")
    p.add_argument("--fps", type=float, default=None, help="覆盖 FPS")
    p.add_argument("--loop", action="store_true", help="循环回放")
    p.add_argument("--kp-scale", type=float, default=1.0, help="KP 增益缩放 (default 1.0)")
    p.add_argument("--kd-scale", type=float, default=1.0, help="KD 增益缩放 (default 1.0)")
    args = p.parse_args()

    playback(args.pkl, loop=args.loop, fps_override=args.fps,
             kp_scale=args.kp_scale, kd_scale=args.kd_scale)
