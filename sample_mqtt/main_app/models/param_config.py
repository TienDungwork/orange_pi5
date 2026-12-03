import yaml
from dataclasses import dataclass


@dataclass
class ModelConfig:
    min_confidence: float
    max_confidence: float
    class_id: list

@dataclass
class ReconnectConfig:
    interval: int
    attempts: int
    drop_on_latency: bool
    source_latency: int = 50


@dataclass
class EventConfig:
    send_all_events: bool = False
    recognize: bool = True
    plate_dedupe_seconds: float = 300.0
    plate_request_interval: float = 0.5
    max_plate_attempts: int = 10
    no_plate_dedupe_seconds: float = 30.0


@dataclass
class StreamMuxConfig:
    width: int
    height: int
    batch_size: int
    batched_push_timeout: int
    config_file_path: str
    # After decode, before mux. 0 keeps camera fps; 15 normalizes every source.
    process_fps: float = 0.0


@dataclass
class ParamConfig:
    model: ModelConfig
    reconnect: ReconnectConfig
    event: EventConfig
    streammux: StreamMuxConfig


def load_param_config(config_path: str) -> ParamConfig:
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return ParamConfig(
        model=ModelConfig(**config['model']),
        reconnect=ReconnectConfig(**config['reconnect']),
        event=EventConfig(**(config.get('event') or {})),
        streammux=StreamMuxConfig(**config['streammux'])
    )


paramConfig = load_param_config("resources/param_config.yaml")
