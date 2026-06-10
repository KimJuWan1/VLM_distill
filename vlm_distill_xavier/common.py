#!/usr/bin/env python3
"""
공유 유틸리티 모듈
- 이미지 디코딩 (cv_bridge 없이)
- 핀홀 투영
- depth bbox 계산
- event_log 파싱
- 회피 이벤트 판정
- 출력 문장 조립
"""
import json
import math

import cv2
import numpy as np

# ──────────────────────────────────────────────────────────
# 라벨 정의
# ──────────────────────────────────────────────────────────

LABELS = ["사람", "차단봉", "벽", "기타장애물"]

# Teacher 라벨링 기준 (이 것들은 모두 → 해당 라벨로 통합)
LABEL_MAP = {
    "사람": "사람",
    "차단봉": "차단봉",
    "주차콘": "차단봉",
    "라바콘": "차단봉",
    "안전봉": "차단봉",
    "오렌지색 차단봉": "차단봉",
    "입간판": "차단봉",
    "벽": "벽",
    "담장": "벽",
    "건물 외벽": "벽",
    "석재 구조물": "벽",
    "콘크리트 벽": "벽",
}


def normalize_label(raw):
    """Teacher 출력 라벨을 4개 중 하나로 정규화."""
    text = str(raw or "").strip()
    if text in LABEL_MAP:
        return LABEL_MAP[text]
    for key, val in LABEL_MAP.items():
        if key in text:
            return val
    if text in LABELS:
        return text
    return "기타장애물"


# ──────────────────────────────────────────────────────────
# Event log 파싱 & 회피 판정
# ──────────────────────────────────────────────────────────

def parse_event_log(msg_data):
    """
    std_msgs/String 메시지 데이터에서 JSON 파싱.
    JSON은 첫 번째 '{' 위치부터 시작 (표준 ROS String 포맷 아님).
    """
    raw = str(msg_data or "").strip()
    brace = raw.find("{")
    if brace < 0:
        return {}
    try:
        return json.loads(raw[brace:])
    except Exception:
        return {}


def is_avoidance_active(d):
    """6가지 신호 중 하나라도 해당하면 회피/정지 활성으로 판정."""
    if not d:
        return False
    xpl = d.get("explainability", {}) or {}
    path_mode_val = d.get("planning", {}).get("path_mode", {}).get("value", "")
    emergency_stop = bool(
        (d.get("decision", {}).get("emergency_stop") or {}).get("value", False)
    )
    return bool(
        d.get("signature", {}).get("avoidance_path_active")
        or path_mode_val == "follow_avoidance"
        or xpl.get("event_type") == "AVOIDANCE_ACTIVE"
        or xpl.get("action_taken") == "follow_avoidance"
        or xpl.get("event_type") == "HOLD"
        or emergency_stop
    )


def extract_centroid(d):
    """
    event_log JSON에서 장애물 centroid 추출.
    x = 전방 거리(m), y = 좌측(m, 양수=왼쪽, 음수=오른쪽)
    """
    # 1차: near_field_stop_hits
    hits = (d.get("obstacle_evidence") or {}).get("near_field_stop_hits") or {}
    centroid = hits.get("sample_centroid") or {}
    x = centroid.get("x")
    y = centroid.get("y")

    # 2차 fallback: near_field_raw_overlay_hits
    if x is None:
        near = (d.get("obstacle_evidence") or {}).get("near_field_raw_overlay_hits") or {}
        c2 = near.get("sample_centroid") or {}
        x = c2.get("x")
        y = c2.get("y")

    return x, y


def extract_closest_dist(d):
    """explainability.closest_obstacle_dist_m 추출."""
    return (d.get("explainability") or {}).get("closest_obstacle_dist_m")


def extract_avoid_info(d):
    """회피 방향, action_taken, event_type, 경로 이동량 추출."""
    xpl = d.get("explainability") or {}
    pc  = (d.get("planning") or {}).get("path_change", {}).get("latest", {})

    # 경로 이동량: planning.path_change.latest.lateral_shift_m (로봇 전진 방향 기준 좌우)
    raw_shift = pc.get("lateral_shift_m", 0.0)
    pc_dir    = pc.get("direction", "")
    try:
        raw_shift = float(raw_shift)
    except (TypeError, ValueError):
        raw_shift = 0.0

    # 방향이 확정된 경우만 채택 (direction=="unknown" or shift==0 → None)
    if pc_dir not in ("left", "right") or abs(raw_shift) < 0.01:
        lateral_shift_m = None
        path_change_dir = ""
    else:
        lateral_shift_m = abs(raw_shift)
        path_change_dir = pc_dir        # "left" or "right"

    return {
        "avoid_direction": xpl.get("avoid_direction", ""),
        "action_taken": xpl.get("action_taken", ""),
        "event_type": xpl.get("event_type", ""),
        "trigger_reason": xpl.get("trigger_reason", ""),
        "lateral_shift_m": lateral_shift_m,   # float(m) or None
        "path_change_dir": path_change_dir,   # "left"/"right"/""
    }


# ──────────────────────────────────────────────────────────
# 이미지 디코딩 (cv_bridge 없이)
# ──────────────────────────────────────────────────────────

def decode_rgb_msg(msg):
    """
    sensor_msgs/Image → BGR numpy array (cv_bridge 없이).
    encoding을 확인하여 RGB↔BGR 변환을 정확히 처리.
    반환값: BGR numpy array (H, W, 3) uint8 또는 None
    """
    encoding = str(getattr(msg, "encoding", "") or "").lower().strip()
    try:
        data = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    except Exception:
        return None

    if encoding in ("rgb8", "bgr8"):
        image = data.reshape(msg.height, msg.width, 3)
        if encoding == "rgb8":
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image.copy()
    elif encoding == "mono8":
        gray = data.reshape(msg.height, msg.width)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif encoding == "bayer_rggb8":
        bayer = data.reshape(msg.height, msg.width)
        return cv2.cvtColor(bayer, cv2.COLOR_BAYER_RG2BGR)
    elif encoding == "bayer_bggr8":
        bayer = data.reshape(msg.height, msg.width)
        return cv2.cvtColor(bayer, cv2.COLOR_BAYER_BG2BGR)
    elif encoding == "bayer_gbrg8":
        bayer = data.reshape(msg.height, msg.width)
        return cv2.cvtColor(bayer, cv2.COLOR_BAYER_GB2BGR)
    elif encoding == "bayer_grbg8":
        bayer = data.reshape(msg.height, msg.width)
        return cv2.cvtColor(bayer, cv2.COLOR_BAYER_GR2BGR)
    else:
        # 알 수 없는 인코딩: 3채널로 reshape 시도
        try:
            image = data.reshape(msg.height, msg.width, 3)
            return image.copy()
        except Exception:
            return None


def decode_depth_msg(msg):
    """
    sensor_msgs/Image (depth) → uint16 numpy array (mm 단위).
    16UC1: 그대로 uint16
    32FC1: float32 미터 → uint16 밀리미터 변환
    반환값: (H, W) uint16 또는 None
    """
    encoding = str(getattr(msg, "encoding", "") or "").lower().strip()
    try:
        raw_bytes = bytes(msg.data)
    except Exception:
        return None

    if encoding in ("16uc1", "mono16"):
        data = np.frombuffer(raw_bytes, dtype=np.uint16)
        return data.reshape(msg.height, msg.width).copy()
    elif encoding == "32fc1":
        data = np.frombuffer(raw_bytes, dtype=np.float32)
        depth_m = data.reshape(msg.height, msg.width)
        return (np.clip(depth_m, 0, 65.0) * 1000.0).astype(np.uint16)
    else:
        # 시도: uint16
        try:
            data = np.frombuffer(raw_bytes, dtype=np.uint16)
            return data.reshape(msg.height, msg.width).copy()
        except Exception:
            return None


def parse_camera_info(msg):
    """sensor_msgs/CameraInfo → 핀홀 파라미터 dict."""
    K = list(msg.K) if hasattr(msg, "K") else [1.0] * 9
    return {
        "fx": float(K[0]),
        "fy": float(K[4]),
        "cx": float(K[2]),
        "cy": float(K[5]),
        "width": int(getattr(msg, "width", 640)),
        "height": int(getattr(msg, "height", 480)),
    }


# ──────────────────────────────────────────────────────────
# 핀홀 투영 & Bbox
# ──────────────────────────────────────────────────────────

def project_centroid_to_pixel(cent_x_fwd, cent_y_left, cam_info):
    """
    로봇 좌표계 centroid → 이미지 픽셀 좌표.

    로봇 좌표계: x=전방, y=좌측, z=위
    카메라 좌표계: Z=전방, X=우측, Y=아래
    변환: cam_Z=cent_x, cam_X=-cent_y, cam_Y≈0 (높이 근사)
    """
    if cent_x_fwd is None or float(cent_x_fwd) <= 0.05:
        return None

    cam_Z = float(cent_x_fwd)
    cam_X = -float(cent_y_left or 0.0)
    cam_Y = 0.0  # 카메라 높이 ≈ 장애물 중심 높이 근사

    fx = cam_info["fx"]
    fy = cam_info["fy"]
    cx = cam_info["cx"]
    cy = cam_info["cy"]

    u = int(round(fx * cam_X / cam_Z + cx))
    v = int(round(fy * cam_Y / cam_Z + cy))
    return u, v


def find_depth_bbox(depth_img, u_center, v_center, target_dist_mm,
                    tol_mm=700, search_radius=150, min_pixels=15):
    """
    depth 이미지에서 target 거리 근방 픽셀을 클러스터링하여 bbox 계산.
    반환값: (x0, y0, x1, y1) 또는 None
    """
    h, w = depth_img.shape
    u0 = max(0, u_center - search_radius)
    u1 = min(w, u_center + search_radius)
    v0 = max(0, v_center - search_radius)
    v1 = min(h, v_center + search_radius)

    roi = depth_img[v0:v1, u0:u1]
    lo = max(0, target_dist_mm - tol_mm)
    hi = target_dist_mm + tol_mm
    valid = (roi > 0) & (roi >= lo) & (roi <= hi)

    ys, xs = np.where(valid)
    if len(ys) < min_pixels:
        return None

    return (
        int(xs.min()) + u0,
        int(ys.min()) + v0,
        int(xs.max()) + u0,
        int(ys.max()) + v0,
    )


def angular_bbox(u_center, v_center, cam_info,
                 h_angle_deg=22.0, v_angle_deg=45.0):
    """
    거리 기반 각도로 bbox 계산 (depth 없을 때 fallback).
    사람 기준 약 22° × 45° 화각.
    """
    fx = cam_info["fx"]
    fy = cam_info["fy"]
    w_img = cam_info["width"]
    h_img = cam_info["height"]

    half_w = int(fx * math.tan(math.radians(h_angle_deg / 2)))
    half_h = int(fy * math.tan(math.radians(v_angle_deg / 2)))

    x0 = max(0, u_center - half_w)
    y0 = max(0, v_center - half_h)
    x1 = min(w_img - 1, u_center + half_w)
    y1 = min(h_img - 1, v_center + half_h)
    return x0, y0, x1, y1


def draw_bbox_hint(rgb_bgr, bbox, dist_text="", color=(0, 220, 0), thickness=2):
    """
    RGB 이미지(BGR)에 bbox + 거리 텍스트 오버레이.
    반환값: 오버레이된 이미지 (원본 변경 없음)
    """
    out = rgb_bgr.copy()
    x0, y0, x1, y1 = bbox
    cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)
    # 중심 점
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    cv2.circle(out, (cx, cy), 5, (0, 0, 255), -1)
    # 거리 텍스트
    if dist_text:
        font_scale = 0.7
        font_thickness = 2
        text_y = max(0, y0 - 10)
        cv2.putText(out, dist_text, (x0, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness)
    return out


def make_bbox_image(rgb_bgr, cent_x_fwd, cent_y_left, cam_info, depth_arr=None):
    """
    centroid + camera_info + (선택) depth → bbox 그린 이미지 반환.
    bbox를 그릴 수 없으면 원본 반환.
    반환값: (image_bgr, bbox_drawn: bool)
    """
    if cam_info is None or cent_x_fwd is None or float(cent_x_fwd) <= 0.05:
        return rgb_bgr.copy(), False

    uv = project_centroid_to_pixel(cent_x_fwd, cent_y_left, cam_info)
    if uv is None:
        return rgb_bgr.copy(), False

    u, v = uv
    bbox = None

    # depth로 정밀 bbox 시도
    if depth_arr is not None:
        target_mm = int(float(cent_x_fwd) * 1000)
        bbox = find_depth_bbox(depth_arr, u, v, target_mm)

    # fallback: 각도 기반
    if bbox is None:
        bbox = angular_bbox(u, v, cam_info)

    dist_cm = int(float(cent_x_fwd) * 100)
    lat_cm = int(abs(float(cent_y_left or 0.0)) * 100)
    side = "좌" if (cent_y_left or 0.0) > 0 else "우"
    dist_text = "{}cm {}{}cm".format(dist_cm, side, lat_cm)

    out = draw_bbox_hint(rgb_bgr, bbox, dist_text)
    return out, True


# ──────────────────────────────────────────────────────────
# 출력 문장 조립
# ──────────────────────────────────────────────────────────

def _josa(word, with_batchim, without_batchim):
    """한글 조사 선택 (받침 유무)."""
    text = str(word or "").strip()
    if not text:
        return without_batchim
    last = ord(text[-1])
    if 0xAC00 <= last <= 0xD7A3:
        return with_batchim if ((last - 0xAC00) % 28) != 0 else without_batchim
    return without_batchim


def build_position_text(cent_x_fwd, cent_y_left, closest_dist=None):
    """
    센서 데이터 → 위치 텍스트.
    예: "정면 62cm 오른쪽 17cm에"
    cent_x_fwd, cent_y_left 중 하나라도 없으면 None 반환.
    """
    # 전방 거리 결정
    fwd_m = None
    if cent_x_fwd is not None:
        fwd_m = float(cent_x_fwd)
    elif closest_dist is not None:
        fwd_m = float(closest_dist)

    if fwd_m is None or fwd_m <= 0:
        return None

    fwd_cm = int(round(fwd_m * 100))

    if cent_y_left is None:
        return "정면 {}cm에".format(fwd_cm)

    lat_m = float(cent_y_left)
    lat_cm = int(round(abs(lat_m) * 100))

    if lat_cm < 5:
        return "정면 {}cm에".format(fwd_cm)
    elif lat_m > 0:
        return "정면 {}cm 왼쪽 {}cm에".format(fwd_cm, lat_cm)
    else:
        return "정면 {}cm 오른쪽 {}cm에".format(fwd_cm, lat_cm)


def build_action_text(avoid_direction, action_taken, emergency_stop=False,
                      lateral_shift_m=None, path_change_dir=""):
    """
    주행 상태 → 행동 문구.
    lateral_shift_m/path_change_dir 있으면 경로 이동량(cm) 포함.
    예: "우측 23cm 경로로 회피 중입니다.", "좌측으로 회피 중입니다."
    """
    if emergency_stop:
        return "긴급 정지 중입니다."

    action    = str(action_taken or "").lower()
    av_dir    = str(avoid_direction or "").lower()
    pc_dir    = str(path_change_dir or "").lower()

    if action not in ("follow_avoidance",) and action not in ("emergency_stop", "stop"):
        if action:
            return "전방 주의가 필요합니다."

    if action in ("emergency_stop", "stop"):
        return "장애물 감지로 정지 중입니다."

    # follow_avoidance: 방향 + 이동량 결정
    # 방향 우선순위: path_change_dir > avoid_direction
    direction = pc_dir if pc_dir in ("left", "right") else av_dir

    if lateral_shift_m is not None and direction in ("left", "right"):
        cm = int(round(lateral_shift_m * 100))
        dir_ko = "좌측" if direction == "left" else "우측"
        return "{}{}cm 경로로 회피 중입니다.".format(dir_ko, cm)
    elif direction == "left":
        return "좌측으로 회피 중입니다."
    elif direction == "right":
        return "우측으로 회피 중입니다."
    else:
        return "회피 경로로 주행 중입니다."


def build_output_sentence(label, cent_x_fwd, cent_y_left,
                           closest_dist, avoid_direction, action_taken,
                           emergency_stop=False,
                           lateral_shift_m=None, path_change_dir=""):
    """
    최종 출력 문장 조립.
    형식: "정면 62cm 오른쪽 17cm에 사람이 존재합니다. 좌측으로 회피 중입니다."
    """
    pos_text = build_position_text(cent_x_fwd, cent_y_left, closest_dist)
    if pos_text is None:
        return None

    label_str = str(label or "장애물")
    josa_i = _josa(label_str, "이", "가")
    action_text = build_action_text(
        avoid_direction, action_taken, emergency_stop,
        lateral_shift_m=lateral_shift_m,
        path_change_dir=path_change_dir,
    )

    return "{} {}{} 존재합니다. {}".format(
        pos_text, label_str, josa_i, action_text
    )


# ──────────────────────────────────────────────────────────
# JSONL 유틸
# ──────────────────────────────────────────────────────────

def read_jsonl(path):
    rows = []
    with open(str(path), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def write_jsonl(path, rows):
    with open(str(path), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
