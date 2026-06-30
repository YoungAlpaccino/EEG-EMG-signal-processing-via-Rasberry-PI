"""
Reporting - where detected anomalies go.

Two reporters behind one interface (.report(event) / .close()):
  - ConsoleReporter: always works, just prints. The default.
  - MQTTReporter:    publishes events to an MQTT broker so a central dashboard /
                     other Pis can subscribe. This is the "fleet" layer.

make_reporter() picks MQTT if a broker is given AND paho-mqtt is installed,
otherwise falls back to console - so the pipeline never crashes for lack of a broker.
"""

import json


class ConsoleReporter:
    def __init__(self, device_id: str):
        self.device_id = device_id

    def report(self, event: dict):
        print(f"  >> REPORT [{self.device_id}] {json.dumps(event)}")

    def close(self):
        pass


class MQTTReporter:
    """Publishes anomaly events to topic  biosignal/<device_id>/anomaly."""

    def __init__(self, device_id: str, broker: str, port: int = 1883,
                 topic_prefix: str = "biosignal"):
        import paho.mqtt.client as mqtt  # imported lazily so it's optional

        self.device_id = device_id
        self.topic = f"{topic_prefix}/{device_id}/anomaly"

        # paho-mqtt v2 needs a callback API version; v1 doesn't take that arg.
        try:
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=device_id)
        except (AttributeError, TypeError):
            self.client = mqtt.Client(client_id=device_id)

        self.client.connect(broker, port, keepalive=60)
        self.client.loop_start()
        print(f"  MQTT connected -> {broker}:{port}, publishing to '{self.topic}'")

    def report(self, event: dict):
        self.client.publish(self.topic, json.dumps(event), qos=1)

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


def make_reporter(device_id: str, broker: str | None = None):
    """Return an MQTT reporter if possible, else a console reporter."""
    if broker:
        try:
            return MQTTReporter(device_id, broker)
        except Exception as e:  # paho missing, broker unreachable, etc.
            print(f"  (MQTT unavailable: {e}. Falling back to console.)")
    return ConsoleReporter(device_id)
