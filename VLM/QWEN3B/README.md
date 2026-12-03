# Qwen2-VL-2B Vision Local App

Ứng dụng AI Vision local dùng `Qwen/Qwen2-VL-2B-Instruct` với FastAPI + giao diện web hiện đại.

## Tính năng

- Visual QA bằng tiếng Việt tự nhiên
- Grounding/BBox bằng prompt tự do (không hardcode object names)
- Upload ảnh + preview trực tiếp
- Vẽ nhiều bbox lên ảnh bằng OpenCV
- Trả JSON bbox và ảnh kết quả ngay trên web
- Giao diện chat-like, drag & drop, dark/light mode

## Cấu trúc

- `app.py`: FastAPI app và API endpoints
- `model_loader.py`: lazy loading model + processor
- `inference.py`: pipeline suy luận QA/detection
- `utils.py`: parse JSON, detect intent, vẽ bbox
- `templates/index.html`: UI chính
- `static/css/style.css`: giao diện
- `static/js/app.js`: tương tác frontend

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy local

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Mở trình duyệt: `http://localhost:8000`

Trên giao diện, chọn **Hỏi đáp ảnh** hoặc **Detect (bbox)** trước khi gửi. API nhận form field `task_mode`: `qa` | `detection`.

## Lưu ý hiệu năng

- Khi có GPU CUDA: tự dùng `float16` + `device_map="auto"`
- Khi không có GPU: chạy CPU (chậm hơn)
- Lần chạy đầu sẽ tải model từ Hugging Face

## Chạy khi không có Internet (offline)

### Cách 1: Dùng cache Transformers sau khi đã tải 1 lần

Chạy app khi có mạng một lần để model vào cache. Sau đó:

```bash
export TRANSFORMERS_OFFLINE=1
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### Cách 2: Dùng thư mục model local

Tải model trước vào thư mục local (ví dụ `/data/models/Qwen2-VL-2B-Instruct`), sau đó:

```bash
export QWEN_MODEL_LOCAL_PATH=/data/models/Qwen2-VL-2B-Instruct
export TRANSFORMERS_OFFLINE=1
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Nếu cần đổi model id:

```bash
export QWEN_MODEL_ID=Qwen/Qwen2-VL-2B-Instruct
```

## Ví dụ prompt

- `Người này đang làm gì?`
- `Có bao nhiêu xe máy trong ảnh?`
- `Mô tả ảnh này`
- `Vẽ bbox người đội nón bảo hiểm`
- `Tìm tất cả xe máy`
- `Đánh dấu người đang dùng điện thoại`
