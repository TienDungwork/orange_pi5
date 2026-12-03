#define DOCTEST_CONFIG_IMPLEMENT
#include <signal.h>

#include <doctest.h>
#include "util.hpp"

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    aibox::log_set_level(aibox::LogLevel::Warning);
    doctest::Context ctx(argc, argv);
    return ctx.run();
}
