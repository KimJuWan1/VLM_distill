#!/usr/bin/env python3
"""
Step 6: Xavier 실시간 추론 ROS 노드
실행 환경: Jetson Xavier AGX (ROS1 Noetic, Python 3.8, CUDA)

xai_vlm 패턴 기반:
  - /xai/event_log 수신 즉시 회피 감지 (이벤트 드리븐)
  - VLM 추론은 백그라운드 워커 스레드 (maxsize=1 큐)
  - 출력: /xai/vlm_log (xavier_deploy와 동일 토픽/포맷)

사용법 (Xavier에서):
  python3 step6_inference_node.py \
    --model-path /path/to/qwen25vl_3b_obstacle_lora \
    --model-size 3b

  또는 ROS launch:
    <node pkg="..." type="step6_inference_node.py" name="distill_inference">
      <param name="model_path" value="/path/to/lora"/>
      <param name="model_size" value="3b"/>
    </node>

구독 토픽 (10개):
  /xai/event_log
  /xai/planner_snapshot
  /camera/color/image_raw
  /camera/aligned_depth_to_color/image_raw
  /camera/color/camera_info
  /planning/near_field_stop_hits
  /planning/emergency_stop
  /astar/path_blocked
  /lio_localizer/odometry/optimization
  /astar/path

발행 토픽:
  /xai/vlm_log  (std_msgs/String, JSON)
"""
import json
import math
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as point_cloud2
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as NavPath
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Bool, String

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    build_output_sentence,
    decode_depth_msg,
    decode_rgb_msg,
    extract_avoid_info,
    extract_centroid,
    extract_closest_dist,
    is_avoidance_active,
    make_bbox_image,
    parse_camera_info,
    parse_event_log,
)

# ──────────────────────────────────────────────────────────
# 파라미터
# ──────────────────────────────────────────────────────────

MODEL_IDS = {
    "3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "7b": "Qwen/Qwen2.5-VL-7B-Instruct",
}

MAX_IMAGE_AGE_S = 0.30
MAX_PLANNER_AGE_S = 0.80
INFER_QUEUE_SIZE = 1
ODOM_WINDOW_SIZE = 20
NORMAL_PUB_INTERVAL_S = 2.0   # 정상 주행 메시지 최소 발행 간격

# ──────────────────────────────────────────────────────────
# VLM 추론 엔진
# ──────────────────────────────────────────────────────────

class VLMEngine:
    def __init__(self, model_path, model_size, device):
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        model_id = MODEL_IDS[model_size]
        rospy.loginfo("[distill] 베이스 모델 로드: %s", model_id)

        self.processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True
        )

        dtype = torch.float16 if device != "cpu" else torch.float32
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
            trust_remote_code=True,
        )

        # LoRA 어댑터 로드
        lora_path = Path(model_path).expanduser().resolve()
        if lora_path.exists() and (lora_path / "adapter_config.json").exists():
            rospy.loginfo("[distill] LoRA 어댑터 로드: %s", lora_path)
            self.model = PeftModel.from_pretrained(base_model, str(lora_path))
        else:
            rospy.logwarn("[distill] LoRA 어댑터 없음. 베이스 모델로 실행: %s", lora_path)
            self.model = base_model

        self.model = self.model.to(device)
        self.model.eval()
        self.device = device
        self.torch = torch
        rospy.loginfo("[distill] 모델 준비 완료 (device=%s)", device)

    def infer(self, pil_image):
        """
        PIL 이미지 → 장애물 라벨 (사람/차단봉/벽/기타장애물)
        반환값: (label_str, infer_ms)
        """
        from PIL import Image as PILImage

        question = (
            "이 이미지에서 자율주행 로봇 정면의 주요 장애물 종류는? "
            "반드시 다음 중 하나만 답하시오: 사람, 차단봉, 벽, 기타장애물"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": question},
                ],
            }
        ]

        t0 = time.perf_counter()
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=[pil_image],
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with self.torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                temperature=1.0,
                pad_token_id=self.processor.tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        generated = output_ids[0][input_len:]
        result = self.processor.decode(generated, skip_special_tokens=True).strip()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # 라벨 정규화
        from common import normalize_label
        label = normalize_label(result)
        return label, infer_ms


# ──────────────────────────────────────────────────────────
# 오도메트리 유틸
# ──────────────────────────────────────────────────────────

def quaternion_to_yaw(quat):
    x = float(getattr(quat, "x", 0.0))
    y = float(getattr(quat, "y", 0.0))
    z = float(getattr(quat, "z", 0.0))
    w = float(getattr(quat, "w", 1.0))
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def compute_motion(odom_window):
    if len(odom_window) < 2:
        return {"motion_ko": "정보없음", "linear_speed_mps": 0.0, "yaw_rate_radps": 0.0}
    first, last = odom_window[0], odom_window[-1]
    dt = max(1e-3, float(last["stamp"] - first["stamp"]))
    dx = float(last["x"] - first["x"])
    dy = float(last["y"] - first["y"])
    dist = math.hypot(dx, dy)
    speed = dist / dt
    dyaw = normalize_angle(float(last["yaw"] - first["yaw"]))
    yaw_rate = dyaw / dt
    if speed < 0.008 and abs(yaw_rate) < 0.03:
        motion_ko = "정지"
    elif yaw_rate > 0.08:
        motion_ko = "전진 좌회전"
    elif yaw_rate < -0.08:
        motion_ko = "전진 우회전"
    else:
        motion_ko = "전진"
    return {
        "motion_ko": motion_ko,
        "linear_speed_mps": speed,
        "yaw_rate_radps": yaw_rate,
    }


# ──────────────────────────────────────────────────────────
# 메인 노드
# ──────────────────────────────────────────────────────────

class DistillInferenceNode(object):
    def __init__(self, model_path, model_size, output_topic):
        self._bridge = CvBridge()
        self._lock = threading.Lock()

        # 최신 센서 상태
        self._latest_rgb = None         # {"ts": float, "msg": Image}
        self._latest_depth = None       # {"ts": float, "msg": Image}
        self._camera_info = None        # dict (fx,fy,cx,cy,width,height)
        self._latest_planner = None     # {"ts": float, "data": dict}
        self._latest_stop_hits = None   # {"ts": float, "centroid_x": float, ...}
        self._emergency_stop = False
        self._path_blocked = False
        self._odom_window = deque(maxlen=ODOM_WINDOW_SIZE)
        self._latest_goal = None        # {"ts": float, "x": float, "y": float}

        # 회피 방향 상태 유지
        self._current_avoid_dir = None
        self._safety_mode_latched = False

        # 정상 주행 메시지 마지막 발행 시각 (rate-limit용)
        self._last_normal_pub_time = 0.0

        # 추론 큐 (maxsize=1: 항상 최신 이벤트만)
        self._infer_queue = queue.Queue(maxsize=INFER_QUEUE_SIZE)

        # VLM 엔진 로드
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._engine = VLMEngine(model_path, model_size, device)

        # 발행자
        self._pub = rospy.Publisher(output_topic, String, queue_size=20)

        # 구독자
        rospy.Subscriber("/xai/event_log", String, self._on_event, queue_size=50)
        rospy.Subscriber("/xai/planner_snapshot", String, self._on_planner, queue_size=20)
        rospy.Subscriber("/camera/color/image_raw", Image, self._on_rgb, queue_size=2)
        rospy.Subscriber(
            "/camera/aligned_depth_to_color/image_raw", Image, self._on_depth, queue_size=2
        )
        rospy.Subscriber(
            "/camera/color/camera_info", CameraInfo, self._on_camera_info, queue_size=1
        )
        rospy.Subscriber(
            "/planning/near_field_stop_hits", PointCloud2, self._on_stop_hits, queue_size=2
        )
        rospy.Subscriber(
            "/planning/emergency_stop", Bool, self._on_emergency_stop, queue_size=20
        )
        rospy.Subscriber(
            "/astar/path_blocked", Bool, self._on_path_blocked, queue_size=20
        )
        rospy.Subscriber(
            "/lio_localizer/odometry/optimization", Odometry, self._on_odom, queue_size=20
        )
        rospy.Subscriber("/astar/path", NavPath, self._on_global_path, queue_size=2)

        # 워커 스레드 시작
        self._worker_thread = threading.Thread(
            target=self._infer_loop, daemon=True
        )
        self._worker_thread.start()

        rospy.loginfo(
            "[distill_inference] 노드 시작 | model_size=%s | output=%s",
            model_size, output_topic
        )

    # ── 토픽 콜백 ──

    def _on_rgb(self, msg):
        with self._lock:
            self._latest_rgb = {"ts": float(msg.header.stamp.to_sec()), "msg": msg}

    def _on_depth(self, msg):
        with self._lock:
            self._latest_depth = {"ts": float(msg.header.stamp.to_sec()), "msg": msg}

    def _on_camera_info(self, msg):
        with self._lock:
            if self._camera_info is None:
                self._camera_info = parse_camera_info(msg)
                rospy.loginfo("[distill_inference] camera_info 수신: %s", self._camera_info)

    def _on_planner(self, msg):
        try:
            data = json.loads(str(msg.data or "{}"))
        except Exception:
            data = {}
        stamp = data.get("stamp") or rospy.Time.now().to_sec()
        try:
            stamp = float(stamp)
        except Exception:
            stamp = rospy.Time.now().to_sec()
        with self._lock:
            self._latest_planner = {"ts": stamp, "data": data}

    def _on_stop_hits(self, msg):
        ts = float(msg.header.stamp.to_sec())
        # PointCloud2에서 centroid 추출
        points = []
        for p in point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True):
            points.append((float(p[0]), float(p[1]), float(p[2])))
        if not points:
            return
        arr = np.array(points, dtype=np.float32)
        centroid_x = float(np.mean(arr[:, 0]))
        centroid_y = float(np.mean(arr[:, 1]))
        ranges = np.linalg.norm(arr[:, :2], axis=1)
        min_range = float(np.min(ranges))
        with self._lock:
            self._latest_stop_hits = {
                "ts": ts,
                "centroid_x": centroid_x,
                "centroid_y": centroid_y,
                "min_range_m": min_range,
                "point_count": len(points),
            }

    def _on_emergency_stop(self, msg):
        with self._lock:
            self._emergency_stop = bool(getattr(msg, "data", False))

    def _on_path_blocked(self, msg):
        with self._lock:
            self._path_blocked = bool(getattr(msg, "data", False))

    def _on_odom(self, msg):
        pose = msg.pose.pose
        entry = {
            "stamp": float(msg.header.stamp.to_sec()),
            "x": float(pose.position.x),
            "y": float(pose.position.y),
            "yaw": quaternion_to_yaw(pose.orientation),
        }
        with self._lock:
            self._odom_window.append(entry)

    def _on_global_path(self, msg):
        if not msg.poses:
            return
        goal = msg.poses[-1].pose.position
        with self._lock:
            self._latest_goal = {
                "ts": float(msg.header.stamp.to_sec()),
                "x": float(goal.x),
                "y": float(goal.y),
                "points": int(len(msg.poses)),
            }

    def _on_event(self, msg):
        """
        event_log 수신 시 즉시 호출.
        회피 이벤트면 VLM 추론 큐에 넣고,
        정상 주행이면 rate-limit 후 '정상 주행 중입니다.' 발행.
        """
        d = parse_event_log(getattr(msg, "data", ""))
        if not d:
            return

        if not is_avoidance_active(d):
            # 정상 주행 상태 — 2초에 1번만 발행
            now = time.time()
            if now - self._last_normal_pub_time >= NORMAL_PUB_INTERVAL_S:
                self._last_normal_pub_time = now
                event_ts = d.get("stamp")
                try:
                    event_ts = float(event_ts) if event_ts is not None else now
                except Exception:
                    event_ts = now
                payload = {
                    "stamp": event_ts,
                    "primary_object_ko": None,
                    "avoidance_active": False,
                    "sentence": "정상 주행 중입니다.",
                }
                self._pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
                rospy.loginfo("[distill_inference] event=normal_route | mode=정상 경로 | 정상 주행 중입니다.")
            return

        event_ts = d.get("stamp")
        try:
            event_ts = float(event_ts) if event_ts is not None else rospy.Time.now().to_sec()
        except Exception:
            event_ts = rospy.Time.now().to_sec()

        with self._lock:
            # 이미지 freshness 체크
            if self._latest_rgb is None:
                return
            if abs(event_ts - self._latest_rgb["ts"]) > MAX_IMAGE_AGE_S:
                return

            state = {
                "event_data": d,
                "event_ts": event_ts,
                "rgb_msg": self._latest_rgb["msg"],
                "depth_msg": (
                    self._latest_depth["msg"]
                    if self._latest_depth is not None
                    and abs(event_ts - self._latest_depth["ts"]) <= MAX_IMAGE_AGE_S
                    else None
                ),
                "camera_info": self._camera_info,
                "planner_data": (
                    self._latest_planner["data"] if self._latest_planner else {}
                ),
                "stop_hits": self._latest_stop_hits,
                "emergency_stop": self._emergency_stop,
                "path_blocked": self._path_blocked,
                "odom_window": list(self._odom_window),
                "goal": self._latest_goal,
            }

        # 큐에 넣기 (꽉 차있으면 이전 것 버리고 최신으로 교체)
        try:
            self._infer_queue.put_nowait(state)
        except queue.Full:
            try:
                self._infer_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._infer_queue.put_nowait(state)
            except queue.Full:
                pass

    # ── 워커 스레드 ──

    def _infer_loop(self):
        while not rospy.is_shutdown():
            try:
                state = self._infer_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self._process(state)
            except Exception as e:
                rospy.logerr("[distill_inference] 추론 오류: %s", e)

    def _process(self, state):
        t_start = time.perf_counter()

        d = state["event_data"]
        event_ts = state["event_ts"]

        # ── centroid 추출 ──
        cent_x, cent_y = extract_centroid(d)
        closest_dist = extract_closest_dist(d)
        avoid_info = extract_avoid_info(d)

        # stop_hits에서 보완
        stop_hits = state.get("stop_hits")
        if cent_x is None and stop_hits is not None:
            cent_x = stop_hits.get("centroid_x")
            cent_y = stop_hits.get("centroid_y")
        if closest_dist is None and stop_hits is not None:
            closest_dist = stop_hits.get("min_range_m")

        # ── 회피 방향 결정 ──
        avoid_dir = avoid_info["avoid_direction"]
        if not avoid_dir and cent_y is not None:
            if float(cent_y) > 0.25:
                avoid_dir = "right"  # 장애물이 왼쪽 → 오른쪽으로 회피
            elif float(cent_y) < -0.25:
                avoid_dir = "left"   # 장애물이 오른쪽 → 왼쪽으로 회피

        if avoid_dir in ("left", "right"):
            self._current_avoid_dir = avoid_dir
        elif avoid_info["action_taken"] != "follow_avoidance":
            self._current_avoid_dir = None

        resolved_avoid_dir = (
            avoid_dir or self._current_avoid_dir or ""
        )

        # ── RGB 디코딩 ──
        rgb_bgr = decode_rgb_msg(state["rgb_msg"])
        if rgb_bgr is None:
            rospy.logwarn("[distill_inference] RGB 디코딩 실패")
            return

        # ── depth 디코딩 ──
        depth_arr = None
        if state["depth_msg"] is not None:
            depth_arr = decode_depth_msg(state["depth_msg"])

        # ── bbox 이미지 생성 ──
        cam_info = state["camera_info"]
        bbox_bgr, bbox_drawn = make_bbox_image(
            rgb_bgr, cent_x, cent_y, cam_info, depth_arr
        )

        # ── PIL 변환 ──
        from PIL import Image as PILImage
        pil_image = PILImage.fromarray(cv2.cvtColor(bbox_bgr, cv2.COLOR_BGR2RGB))

        # ── VLM 추론 ──
        label, vlm_ms = self._engine.infer(pil_image)

        # ── 긴급정지 판단 ──
        emergency_stop = state.get("emergency_stop", False)
        actual_motion = compute_motion(state["odom_window"])
        actual_moving = (
            actual_motion["linear_speed_mps"] > 0.015
            or abs(actual_motion["yaw_rate_radps"]) > 0.03
        )
        if emergency_stop:
            self._safety_mode_latched = True
        elif actual_moving:
            self._safety_mode_latched = False

        # ── 출력 문장 조립 ──
        sentence = build_output_sentence(
            label=label,
            cent_x_fwd=cent_x,
            cent_y_left=cent_y,
            closest_dist=closest_dist,
            avoid_direction=resolved_avoid_dir,
            action_taken=avoid_info["action_taken"],
            emergency_stop=self._safety_mode_latched,
            lateral_shift_m=avoid_info.get("lateral_shift_m"),
            path_change_dir=avoid_info.get("path_change_dir", ""),
        )

        total_ms = (time.perf_counter() - t_start) * 1000.0

        # ── 발행 ──
        payload = {
            "stamp": event_ts,
            "primary_object_ko": label,
            "centroid_x_fwd_m": cent_x,
            "centroid_y_left_m": cent_y,
            "closest_obstacle_dist_m": closest_dist,
            "avoid_direction": resolved_avoid_dir,
            "action_taken": avoid_info["action_taken"],
            "event_type": avoid_info["event_type"],
            "emergency_stop": self._safety_mode_latched,
            "path_blocked": state.get("path_blocked", False),
            "actual_motion": actual_motion,
            "bbox_drawn": bbox_drawn,
            "vlm_infer_ms": vlm_ms,
            "total_ms": total_ms,
            "sentence": sentence or "",
        }
        self._pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

        rospy.loginfo(
            "[distill_inference] event=avoidance | mode=%s | object=%s | bbox=%s | infer=%.1fms | total=%.1fms | %s",
            avoid_info.get("action_taken", "follow_avoidance"),
            label,
            "O" if bbox_drawn else "X",
            vlm_ms,
            total_ms,
            sentence or "위치 정보 없음",
        )


# ──────────────────────────────────────────────────────────
# 실행 진입점
# ──────────────────────────────────────────────────────────

def _parse_private_args():
    explicit = {}
    for arg in sys.argv[1:]:
        if not arg.startswith("_") or ":=" not in arg:
            continue
        name, val = arg[1:].split(":=", 1)
        explicit[name] = val
    return explicit


def main():
    rospy.init_node("distill_inference_node")

    explicit = _parse_private_args()

    def get_param(name, default):
        full = rospy.resolve_name("~" + name)
        if name in explicit:
            return rospy.get_param(full, default)
        return default

    # CLI 인자 또는 ROS 파라미터
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="")
    parser.add_argument("--model-size", choices=["3b", "7b"], default="3b")
    parser.add_argument("--output-topic", default="/xai/vlm_log")
    args, _ = parser.parse_known_args()

    model_path = get_param("model_path", args.model_path) or args.model_path
    model_size = get_param("model_size", args.model_size) or args.model_size
    output_topic = get_param("output_topic", args.output_topic) or args.output_topic

    if not model_path:
        rospy.logerr("[distill_inference] --model-path 지정 필요")
        sys.exit(1)

    DistillInferenceNode(model_path, model_size, output_topic)
    rospy.spin()


if __name__ == "__main__":
    main()
