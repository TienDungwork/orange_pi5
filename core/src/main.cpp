// aibox-core: C++ replacement of the Python runner (runner/aibox_runner), same environment / protocols.
//   aibox-core [--env-file /etc/aibox/aibox.env] [--engine-cmd "python3 runner/tools/fake_engine.py"] [--no-mqtt]
#include <signal.h>

#include <cstdio>
#include <stdexcept>
#include <thread>

#include "core.hpp"
#include "image.hpp"
#include "vms/vms_plane.hpp"

int main(int argc, char** argv) {
    using namespace aibox;
    std::vector<std::string> args(argv + 1, argv + argc);
    Settings s;
    try {
        s = Settings::load(args);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
    log_set_level(log_level_from(s.log_level));
    // SIGPIPE: a dead engine must not kill the core (writes return EPIPE); SIGTERM / SIGINT: handled by sigwait below
    signal(SIGPIPE, SIG_IGN);
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGTERM);
    sigaddset(&set, SIGINT);
    pthread_sigmask(SIG_BLOCK, &set, nullptr);  // inherited by every thread created below

    LOGI("aibox.core", "aibox-core %s (jpeg %s), mode %s, api %s, engine %s, spool %s", CORE_VERSION, jpeg_backend(),
         s.mode.c_str(), s.api_url.c_str(), s.engine_cmd.empty() ? "-" : s.engine_cmd[0].c_str(), s.spool_dir.c_str());
    // central mode: the Smart VMS is the control plane (no aiboxd); box mode: aiboxd (Core's default)
    std::unique_ptr<vms::VmsPlane> central;
    if (s.mode == "central") {
        vms::VmsSettings vs = vms::VmsSettings::from_env(s.env);
        vs.state_dir = s.spool_dir;
        central = std::make_unique<vms::VmsPlane>(vs);
    }
    Core core(s, nullptr, nullptr, nullptr, true, central.get());
    if (central) central->set_on_change([&core] { core.config_changed.set(); });
    std::thread runner([&] { core.run(); });
    std::thread waiter([&] {  // SIGTERM / SIGINT -> stop; polls the stop flag so it ends on its own too
        while (!core.stop_event.is_set()) {
            struct timespec tmo {0, 200 * 1000 * 1000};
            if (sigtimedwait(&set, nullptr, &tmo) > 0) core.stop_event.set();
        }
    });
    core.stop_event.wait_forever();
    runner.join();  // run() returns once stop_event is set: its thread list is complete
    core.shutdown();
    waiter.join();
    log_flush();
    return 0;
}
