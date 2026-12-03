# Central mode = mẫu `sample_mqtt` trên engine/core aibox

`aibox-core` chạy `AIBOX_MODE=central` dùng `VmsPlane` — cùng hợp đồng Smart VMS với DeepStream `sample_mqtt`.

| Việc | sample_mqtt | aibox central |
|---|---|---|
| Lấy camera | `mqtt_cameras.load_cameras_from_mqtt` → `smart_vms/cameras/zone/{id}` | `vms_config.Directory` subscribe retained |
| Polygon / line | `mqtt_polygons` → `.../ai_zones`, `.../lines` | cùng topic (+ module suffix) |
| Bắn bbox | `mqtt_bbox` → `smart_vms/ai/bbox/{camera_code}` | `vms_encode.encode_bbox` |
| Bắn event | `vehicle_event_publisher` → `smart_vms/ai_events/PLATE` | `encode_event` → `smart_vms/ai_events/{MODULE}` |
| Snapshot | HTTP `storage_api_url` (18649) | S3 PUT `VMS_S3_*` rồi gắn `snapshot_url` / `plate_crop_url` |
| AI | DeepStream + YOLO TensorRT | `aibox-engine` (RKNN) + rules trong `aibox-core` |

## Chạy

```bash
# build (đã build sẵn trên box này)
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release && cmake --build engine/build -j
cmake -S core -B core/build -DCMAKE_BUILD_TYPE=Release -DAIBOX_CORE_TESTS=OFF && cmake --build core/build -j

# chỉnh central/central.env — quan trọng:
#   VMS_MQTT_HOST / VMS_ZONE_IDS  = giống sample_mqtt mqtt.yaml
#   VMS_RTSP_HOST                 = host go2rtc thật (VMS hay đưa 127.0.0.1:18555)

# dry-run (nhận camera/polygon, bắn event ra log, không publish/S3)
VMS_DRY_RUN=1 ./central/run.sh

# chạy thật
./central/run.sh

# giới hạn cam khi thử NPU
AIBOX_MAX_CAMERAS=2 ./central/run.sh -- # hoặc:
./core/build/aibox-core --env-file central/central.env --models-dir models \
  --engine-cmd engine/build/aibox-engine --cameras 1,2
```

Camera có `ai_modules` `PLATE`/`ZONE`/`FIRE`/... **và** đã vẽ polygon trên VMS mới vào pipeline.

## Smoke đã xác nhận (2026-12-01, Orange Pi 5)

- MQTT `192.168.1.200:18648` zone `90` → 22 cam + polygon
- 10 model RKNN load NPU OK (`failed=[]`)
- Dry-run event `smart_vms/ai_events/PLATE` đúng schema sample_mqtt
- `VMS_RTSP_HOST` rewrite `127.0.0.1:18555` → `192.168.1.200:18555`
- RTSP go2rtc đôi lúc timeout ffprobe (phía broker) — nếu cam down, kiểm tra `ffprobe` tay tới `VMS_RTSP_HOST`
