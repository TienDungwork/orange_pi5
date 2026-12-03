// MQTT bus (port of test_events_mqtt.py test_mqtt_bus_callbacks_without_broker, C2's real-broker test) and the
// byte format of the LiveView payload.
#include <atomic>
#include <cstdlib>

#include "helpers.hpp"
#include "liveview.hpp"
#include "mqtt.hpp"

using namespace t;

TEST_CASE("mqtt_bus_callbacks_without_broker") {
    int fired = 0;
    // enabled=false: start() creates no client (no broker needed); the callbacks are driven by hand
    MosquittoBus bus("127.0.0.1", 1883, std::string("aibox"), std::string("x"), "aibox", [&] { fired++; }, false);
    bus.start();
    CHECK(!bus.connected());
    bus.handle_connect(5, nullptr);  // refused: not connected
    CHECK(!bus.connected());
    bus.handle_connect(0, nullptr);  // Python _on_connect: subscribes <prefix>/config/changed
    CHECK(bus.connected());
    CHECK(bus.subscriptions() == std::vector<std::string>{"aibox/config/changed"});
    bus.handle_message("aibox/camera/3/metadata");  // not the config topic: ignored
    CHECK(fired == 0);
    bus.handle_message("aibox/config/changed");
    CHECK(fired == 1);
    CHECK(bus.config_notifications() == 1);
    CHECK(bus.metadata_topic("3") == "aibox/camera/3/metadata");
    bus.publish_json("aibox/camera/3/metadata", {{"label", "Nguyễn Văn A"}});  // no client: no-op
    CHECK(bus.published() == 0);
    bus.handle_disconnect(0);
    CHECK(!bus.connected());
}

// A real broker started by tools/verify.sh inside the build container (its own network namespace, never the box's
// broker): AIBOX_TEST_MQTT_PORT=<port>. The config/changed notification published by one bus reaches the other's
// callback (libmosquitto loop thread); close() joins the loop threads (no callback after it).
TEST_CASE("mqtt_bus_with_a_real_broker") {
    const char* port_s = std::getenv("AIBOX_TEST_MQTT_PORT");
    if (!port_s || !mqtt_available()) {
        MESSAGE("AIBOX_TEST_MQTT_PORT not set or no libmosquitto: skipped");
        return;
    }
    int port = std::atoi(port_s);
    Signal changed, nap;  // nap: never set (sleeps)
    std::atomic<int> fired{0};
    MosquittoBus a("127.0.0.1", port, std::nullopt, std::nullopt, "aiboxtest", [&] {
        fired++;
        changed.set();
    }, true, "core-test-a");
    MosquittoBus b("127.0.0.1", port, std::nullopt, std::nullopt, "aiboxtest", nullptr, true, "core-test-b");
    a.start();
    b.start();
    for (int i = 0; i < 200 && !(a.connected() && b.connected() && !a.subscriptions().empty()); ++i) nap.wait(0.05);
    REQUIRE(a.connected());
    REQUIRE(b.connected());
    nap.wait(0.3);  // the SUBACK
    for (int i = 0; i < 40 && !fired; ++i) {
        b.publish_json("aiboxtest/config/changed", json::object(), 1);
        nap.wait(0.25);
    }
    CHECK(fired >= 1);
    a.publish(a.metadata_topic("3"), liveview_dumps({{"camera_id", 3}, {"bounding_boxes", json::array()}}));
    CHECK(a.published() == 1);
    a.close();
    b.close();
    a.close();  // idempotent
    CHECK(!a.connected());
    int after = fired;
    b.start();  // restart after close
    for (int i = 0; i < 80 && !b.connected(); ++i) nap.wait(0.05);
    b.publish_json("aiboxtest/config/changed", json::object(), 1);
    nap.wait(0.3);
    CHECK(fired == after);  // a is closed: no callback any more
}

TEST_CASE("liveview payload bytes follow the Python runner's key order") {
    std::shared_ptr<FaceRecognition> r =
        mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "known"}, {"min_votes", 2}}, 1, ctx_rules());
    CameraRules cr("3", {r});
    Boxes msg{"3", T0, 1920, 1080, {person(2)}};
    cr.on_boxes(msg);
    for (int i = 0; i < 2; ++i) cr.on_attr(face(2, unit(2), T0 + i));
    auto p = LiveView(0.0).build(msg, &cr, 1.0);
    REQUIRE(p);
    std::string s = liveview_dumps(*p);
    // byte for byte what the Python runner publishes for this scenario (printed by runner/aibox_runner LiveView + json.dumps),
    // plus the box "rules" of aibox-core (2026-10-28, after "identity": the whole-frame face function concerns the person)
    CHECK(s == R"({"camera_id":3,"timestamp":1760000000.0,"event_type":"aibox","bounding_boxes":[{"x":0.475,"y":0.4,"w":0.05,"h":0.2,"label":"Trần Thị B · NV02","confidence":0.9,"class_id":0,"color":"#22c55e","track_id":2,"identity":{"status":"known","category":"staff","employee_id":12,"name":"Trần Thị B"},"rules":[{"rule_id":1,"type":"face_recognition"}]}],"polygons":[],"texts":[],"labels":["person"],"alert":true})");
    CHECK(json::parse(s) == *p);
}
