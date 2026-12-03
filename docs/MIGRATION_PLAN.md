# Kế hoạch chuyển đổi: backend → Go, lõi AI (runner) → C++ (2026-10-22)

Nền: `docs/MIGRATION_STUDY.md`. Quyết định của chủ dự án: API sang **Go**, lõi AI (runner Python) sang **C++**.
Ràng buộc an toàn: lõi C++ là **tiến trình riêng** `aibox-core` (không nhét vào `aibox-engine`) — engine giữ giải mã /
NPU / track, lõi chạy rules + sự kiện; lõi chết thì video không chết, systemd khởi động lại. Giữ nguyên: schema
PostgreSQL, đường dẫn storage, giao thức JSON-lines engine, hợp đồng HTTP (web và nginx không đổi).

## Kiến trúc đích

```
aibox-engine (C++, như hiện tại)  <-- stdio JSON-lines -->  aibox-core (C++, mới: rules, sự kiện, enroll, liveview)
                                                                   |  HTTP (hợp đồng /api/v1/runtime/*, /events)
                                                             aiboxd (Go, mới: thay api/)  <-->  PostgreSQL
                                                                   ^  nginx /api, /storage, /go2rtc
                                                                 web (React, không đổi)
```

## Giai đoạn

| Pha | Việc | Ai | Nghiệm thu |
|---|---|---|---|
| G1 | `server/` Go: config, pgx, JWT/bcrypt tương thích, storage, auth, `/runtime/*`, events, employees/faces, cameras, ai_rules + catalog, settings | agent Go | runner Python chạy với Go API; so JSON Go vs Python cùng DB |
| C1 | `core/` C++: spawn engine, tải config, rules face (FaceVoting/Recognition/Attendance/Unauthorized), CameraRules (skip_crop theo lớp, lịch sử box), pipeline sự kiện (snap, person_crop/overview, spool, upload), enroll khuôn mặt, status | agent C++ | test face của runner chuyển sang C++ xanh; replay cùng luồng engine qua Python và C++ ra cùng quyết định / sự kiện |
| G2 | Các router còn lại (dashboard, reports, attendance, plates, system/OTA, network, retention, clips, notifier, scan) | agent Go | 98 test API (chạy qua HTTP) xanh |
| C2 | Rules còn lại (zone, counting, people, traffic, plates, heatmap), counters, MQTT liveview | agent C++ | toàn bộ 152 test runner tương đương xanh |
| S | Shadow trên box: Go song song Python (chỉ đọc), core C++ song song runner (không đăng sự kiện) | — | diff = 0 / quyết định khớp ≥ 99 % |
| X | Chuyển hẳn (systemd + nginx), giữ bản Python để rollback 1 phút | — | 72 h ổn định |

Sau mỗi pha: test lại **tải** (bench_face16 head/person, bench_plates16) và **độ chính xác** (ChokePoint face, Xe 1 biển số
`eval/plates/score_xe1.py`) so với mốc hiện tại.

## Mốc hiện tại (v0.10.1, Python runner + FastAPI)

- Face, luồng đầu người (head_det → good → gom 1 s → face_det → ArcFace), 16 cam 2K HEVC 25 fps cảnh đông, 100 nhân viên:
  NPU 52 %, phần mặt 5.9 %, 0 rớt, p95 32 ms; nhận ra nhân viên sau ~2.3 s (clip pi5).
- Face, luồng người (coco6): 16 cam 2K NPU 88 %, rớt ~30 % lượt tìm mặt.
- Biển số Xe 1: 57/72 (ô tô 36/36, xe máy 21/36); 16 cam biển số NPU 69 %.
- Face ChokePoint (v0.6.7): 98 % nhận diện, 0 nhầm (cần tải lại bộ dữ liệu để đo lại).
