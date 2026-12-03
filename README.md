# ATIN AI Box

Box AI "cắm là chạy" — **bản Orange Pi 5 (RK3588)**, port từ bản Orange Pi 6 (CIX P1) v0.7.7: luồng xử lý, API, luật,
web giữ nguyên, chỉ khác tầng phần cứng (NPU RKNN, giải mã MPP + RGA) — xem [docs/PI5_PORT.md](docs/PI5_PORT.md).
Cắm nguồn + mạng → mở web `http://<IP box>` (pi5 dev: `http://192.168.1.179`)
→ thêm camera RTSP → bật chức năng AI cho từng camera → xem trực tiếp + bbox, sự kiện, cảnh báo Telegram.

Kiến trúc và hợp đồng giữa các phần: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Thư mục | Nội dung |
|---|---|
| `engine/` | C++ — decode MPP + RGA, NPU RKNN đa model (3 core), tracking (chỉ "nhìn") |
| `runner/` | Python — giữ engine, luật nghiệp vụ, bbox MQTT, sự kiện |
| `api/` | FastAPI — REST, Postgres, chức năng/ngân sách NPU, hệ thống, Telegram |
| `web/` | React — giao diện quản lý box |
| `models/` | `manifest.yaml` (file `.rknn` không đưa vào git); `models/build-rknn/` — chuyển ONNX → RKNN + kiểm chứng; `models/build/` — export ONNX từ trọng số gốc (bản pi6) |
| `deploy/` | `install.sh`, `push-to-box.sh`, systemd, nginx, mosquitto, go2rtc, `sys/aibox-sysctl` |
| `tools/` | luồng test 10 fps, đo MQTT/độ trễ |

## Triển khai
Trên PC (đã commit code):
```bash
deploy/push-to-box.sh pi5
```
Trên box:
```bash
sudo ./deploy/sys/migrate-to-nm.sh     # lần đầu, nếu image dùng netplan/networkd (tự quay lại sau 5 phút nếu mất mạng)
cd ~/aibox-src && sudo ./deploy/install.sh --models ~/aibox-models     # thư mục chứa *.rknn
```
`install.sh` cài Postgres/Mosquitto/nginx/ffmpeg, venv Python, build engine, sinh secret vào `/etc/aibox/aibox.env`,
ghi IP hiện tại làm IP gốc (`/etc/aibox/network.default`), bật các dịch vụ `aibox-go2rtc`, `aibox-api`, `aibox-runner`.
Chạy lại để nâng cấp (giữ dữ liệu).

## Thêm model mới
Copy `*.rknn` vào `/var/lib/aibox/models/`, khai báo trong `/var/lib/aibox/models/manifest.yaml` (xem ARCHITECTURE §2),
`sudo systemctl restart aibox-runner`. Chức năng cần model đó sẽ tự chuyển sang "khả dụng" trên web.

## Khôi phục
- Quên IP: cắm USB có file `aibox-reset` rồi khởi động lại → về IP gốc.
- Đổi IP sai: tự quay về IP cũ sau 120 s nếu không xác nhận từ IP mới.
- Khôi phục gốc: web → Hệ thống → Bảo trì (giữ model và mật khẩu gốc trên tem).

## Kết quả trên pi6 (2026-10-15, bản gốc CIX — tham chiếu)
Cài bằng `install.sh` (Ubuntu 24.04 Noble, NetworkManager/netplan, chrony). 32 camera 1080p H.264 10 fps (8 luồng test ×4),
mỗi camera 1 chức năng (vùng cấm / đếm người / vượt line / lảng vảng), toàn bộ dịch vụ chạy:

| | Kết quả |
|---|---|
| Camera | 32/32 lên (qua go2rtc) |
| Xử lý | ~316/322 fps, NPU ~81%, CPU ~59% |
| Độ trễ engine | p50 ~45 ms, p95 ~67 ms |
| RAM còn trống | ~1.2–1.5 GB (ffmpeg ~90 MB/cam là phần lớn) |
| Sự kiện / MQTT | gửi đủ, không lỗi, không rớt |

VPU mvx cần tối thiểu 12 capture buffer (`--vpu-capture-buffers`, 4–10 không giải mã được). Engine đơn lẻ 16 cam: 160 fps,
NPU 49%, e2e 21 ms.
