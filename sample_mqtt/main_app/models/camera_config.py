from dataclasses import dataclass, field
import json
from typing import Any, Dict, List, Optional


@dataclass()
class CameraConfig:
    index: Optional[int] = None
    id: Optional[str] = None
    name: Optional[str] = None
    rtsp: Optional[str] = None
    code: Optional[str] = None
    status: Optional[str] = None
    ai_modules: List[str] = field(default_factory=list)
    restream_urls: Optional[Dict[str, Any]] = None
    stream_url: Optional[str] = None
    compName: Optional[str] = None
    comp_id: Optional[str] = None
    area_id: Optional[str] = None
    event_type_id: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    polygon: Optional[List[List[float]]] = None
    zones: Optional[List[dict]] = None
    zone_id: Optional[str] = None
    zone_name: Optional[str] = None

    def set_config(self, index: int, config: Dict[str, Any]):
        self.index = index
        self.id = config.get("id")
        self.name = config.get("name")
        self.code = config.get("code") or config.get("name") or str(config.get("id"))
        self.status = config.get("status")
        self.ai_modules = config.get("ai_modules") or config.get("aiModules") or []
        self.restream_urls = config.get("restream_urls") or config.get("restreamUrls")
        self.stream_url = config.get("stream_url") or config.get("streamUrl")
        self.compName = (
            config.get("compId")
            or config.get("compName")
            or config.get("parameters", {}).get("customGroupId")
            or config.get("customGroupId")
            or "Unknown"
        )
        self.comp_id = config.get("comp_id") or config.get("compId") or config.get("company_id")
        self.area_id = config.get("area_id") or config.get("areaId")
        self.event_type_id = config.get("event_type_id") or config.get("eventTypeId")
        self.latitude = config.get("latitude")
        self.longitude = config.get("longitude")
        self.polygon = config.get("polygon") or config.get("parameters", {}).get("polygon")
        self.rtsp = config.get("link") or config.get("rtsp") or config.get("url")

    def __str__(self):
        return json.dumps(self.__dict__, indent=4, sort_keys=True)
