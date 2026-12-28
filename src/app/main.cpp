/// \file
/// \brief CLI entry point.
#include <csignal>
#include <cstdio>
#include <exception>
#include <memory>
#include "../util/print.hpp"

#include "options.hpp"
#include "runner.hpp"
#include "version.h"

namespace
{
ygg_genkeys::Runner* g_runner = nullptr;

void signal_handler(int signal)
{
    if (signal == SIGINT and g_runner != nullptr) {
        g_runner->RequestStop();
    }
}
}  // namespace

using ygg_genkeys::println;

int main(int argc, char** argv)
{
    try {
        const auto parsed = ygg_genkeys::ParseOptions(argc, argv, argv[0]);
        if (not parsed.ok) {
            if (not parsed.help) {
                println(stderr, "error: {}", parsed.error);
            }
            println("{}", ygg_genkeys::get_version_string());
            println("{}", parsed.settings.help_text.empty()
                                       ? "usage: see --help"
                                       : parsed.settings.help_text);
            return parsed.help ? 0 : 1;
        }
        if (parsed.help) {
            println("{}", ygg_genkeys::get_version_string());
            println("{}", parsed.settings.help_text);
            return 0;
        }

        ygg_genkeys::Runner runner(parsed.settings);
        g_runner = &runner;
        [[maybe_unused]] const auto prev = std::signal(SIGINT, signal_handler);
        const int rc = runner.Run();
        g_runner = nullptr;
        return rc;
    } catch (const std::exception& e) {
        // The catch path reports via std::fputs (which cannot throw): the
        // throwing reporters (println/std::format) are exactly what
        // could escape main otherwise.
        std::fputs("error: unhandled exception: ", stderr);
        std::fputs(e.what(), stderr);
        std::fputc('\n', stderr);
        return 2;
    } catch (...) {
        std::fputs("error: unknown exception\n", stderr);
        return 2;
    }
}
