# Nghiên cứu chuyển đổi: API → Go, "db sang PostgREST", lõi AI → C++ (2026-10-21)

Nghiên cứu chỉ đọc mã (chưa làm). Làm khi phần hiện tại đã ổn định.

## Hiện trạng

| Thành phần | LOC | Tests |
|---|---|---|
| `api/app` (FastAPI + SQLAlchemy + PostgreSQL) | ~10 800 (+450 Alembic) | 98 case (`api/tests`) |
| `runner/aibox_runner` (rules, events, MQTT, enroll) | ~5 500 | 151 (`runner/tests`) |
| `engine/src` (C++: VPU, NPU, ByteTrack, crop, snap) | ~5 900 | `engine/tests` |
| `web/src` (React/TS) | ~25 600 | 175 e2e |

- API: 21 router, 128 endpoint, 19 bảng; nền retention / ONVIF scan / metrics; MQTT, Telegram/webhook, clip ffmpeg, go2rtc, OTA.
- Schema trên box: `create_all` + migration nhỏ lúc khởi động (Alembic không chạy trên box) — cần hợp nhất trước khi đổi ngôn ngữ.
- **Box thật sự đang chịu: ổ USB bão hoà ghi** (mỗi sự kiện ghi JPEG nhiều lần: spool runner → base64 POST → storage API →
  INSERT + WAL → clip). Đổi ngôn ngữ mà giữ nguyên luồng ghi thì đĩa vẫn bão hoà.

## 1. API Python → Go

- Lợi: 1 binary tĩnh, RSS ~30–50 MB (Python ~150 MB), không venv/pip khi OTA, goroutine thay asyncio/thread lẫn lộn.
- Rủi ro: 128 endpoint, web phụ thuộc đúng shape JSON / mã lỗi / thông báo tiếng Việt; hành vi ngầm của Pydantic.
- Công: 25–35 ngày-người + 5–8 kiểm chứng. Giữ nguyên schema DB, đường dẫn storage, nginx, web.
- Bẫy: JWT HS256 cùng secret + claim (`sub`, `exp`, scope `media`, role, token worker); bcrypt `$2b$` (test với hash thật);
  storage key / URL `/storage/...`; giờ địa phương; multipart (OTA, ảnh nhân viên).

## 2. "db sang PostgREST"

- (a) PostgREST thay CRUD: **không khuyến nghị** — auth phải thành role Postgres + RLS, shape JSON khác (web phải sửa nhiều),
  nghiệp vụ (retention, clip, notifier, ONVIF, go2rtc, licence, `/runtime/config`, OTA, upload) vẫn cần service riêng →
  3 tiến trình thay vì 1, logic chia đôi PL/pgSQL / code; không giúp gì cho IO.
- (b) **Giữ PostgreSQL, Go + pgx + sqlc** (khuyến nghị).
- Làm ngay được, độc lập: `synchronous_commit=off`, `wal_compression=on`, `checkpoint_timeout=15min`, `shared_buffers≈256MB`;
  journald `Storage=volatile`/giới hạn.

## 3. Lõi AI (runner Python) → C++

- Lợi: bỏ 1 tiến trình Python, bỏ hop JSON stdio, annotate trên buffer RGB.
- Rủi ro: rules có nhiều quy tắc tinh tế (bỏ phiếu face, người lạ, gộp track, best-shot); **lỗi C++ (segfault) làm sập cả
  pipeline video** (hiện runner chết không ảnh hưởng decode); HTTP/spool/MQTT bằng C++ tốn công.
- Công: 40–50 ngày-người.

## Khuyến nghị

Kiến trúc đích: `aibox-engine` (C++, giữ nguyên) + **`aiboxd` (Go, 1 binary thay cả `api/` lẫn `runner/`)**: HTTP API,
rules, event pipeline, MQTT, retention, clip, notifier. Sự kiện đi thẳng shm JPEG → annotate → ghi 1 lần vào storage →
INSERT (bỏ HTTP/base64/spool đôi). Rules không đưa vào C++ trừ đoạn nóng đã đo được.

Không làm: PostgREST; nhét rules/HTTP/MQTT vào cùng tiến trình engine; viết lại cả 3 cùng lúc; đổi schema/storage khi đổi ngôn ngữ.

| Pha | Nội dung | Mốc | Ngày-người |
|---|---|---|---|
| P0 | Tune IO (Postgres, journald, spool chỉ ghi khi POST lỗi), đo baseline (iostat, RSS) | %util USB giảm | 3 |
| P1 | Khung Go: config, JWT/bcrypt tương thích, migration baseline, storage, auth, `/runtime/*` | runner Python chạy với Go API | 8 |
| P2 | Các router còn lại, nền, clip, go2rtc, notifier, OTA/system | 98 test API xanh qua HTTP | 20–25 |
| P3 | Shadow trên box (Go :8001 chỉ đọc, so response) | diff = 0 trong 1–2 ngày | 4 |
| P4 | Chuyển nginx sang Go, giữ Python làm dự phòng | 1 tuần ổn định | 2 |
| P5 | Rules + events vào `aiboxd` (engine stdio giữ nguyên) | 151 test runner xanh | 30–35 |
| P6 | Shadow rules (Go không đăng sự kiện), so luồng sự kiện | khớp ≥ 99 % | 5 |

Tổng ~75–90 ngày-người (P0–P4 ~40). Kiểm chứng: chạy chính `api/tests` qua HTTP vào cả 2 bản; replay stdout engine thật
qua runner Python và Go, so payload sự kiện; chạy lại harness độ chính xác (face ChokePoint 98 %, biển số Xe 1 57/72);
rollback bằng đổi unit systemd / upstream nginx (schema không đổi).
