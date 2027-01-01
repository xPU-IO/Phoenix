// SPDX-License-Identifier: Apache-2.0
#include "../libphoenix/stream_workers.h"

#include <cstdio>
#include <functional>
#include <latch>
#include <thread>

namespace {
int failures = 0;
#define CHECK(expr) do { if (!(expr)) {                                    \
    std::fprintf(stderr, "failed: %s at line %d\n", #expr, __LINE__);       \
    ++failures;                                                             \
} } while (0)

using Function = void (*)(void *);
struct Stream {
    Function callback = nullptr;
    void *arg = nullptr;
    bool ready = false, fallback = false;
    int rc = 0;
    std::function<void()> before_return;
    void sync() { callback(arg); }
};

struct Gate {
    int launch(void *p, Function fn, void *arg, bool *ready) {
        auto &s = *static_cast<Stream *>(p);
        s.callback = fn;
        s.arg = arg;
        *ready = s.ready;
        if (s.before_return)
            s.before_return();
        return s.rc;
    }
};

int fallback(void *p, Function fn, void *arg) {
    auto &s = *static_cast<Stream *>(p);
    s.fallback = true;
    s.callback = fn;
    s.arg = arg;
    return 0;
}

using Workers = phx::StreamWorkers<Gate>;
struct Transfer {
    std::latch entered{1}, release{1};
    int done = 0;
    static void run(void *arg) {
        auto &io = *static_cast<Transfer *>(arg);
        io.entered.count_down();
        io.release.wait();
        ++io.done;
    }
};

void increment(void *p) { ++*static_cast<int *>(p); }

// Pending transfers hold a slot until their callback has finished.
void check_capacity(Workers &workers, int available) {
    Stream streams[5];
    int done = 0;
    for (int i = 0; i <= available; ++i) {
        CHECK(workers.launch(fallback, &streams[i], increment, &done) == 0);
        CHECK(streams[i].fallback == (i == available));
    }
    CHECK(done == 0);
    for (int i = 0; i <= available; ++i)
        streams[i].sync();
    CHECK(done == available + 1);
}

// A callback can start on either side of the return from Gate::launch.
// While its I/O is blocked, only three other slots may be reused.
void inline_io(Workers &workers, bool early) {
    Stream s;
    Transfer io;
    std::thread callback;
    auto start = [&] {
        callback = std::thread([&] { s.sync(); });
        io.entered.wait();
    };
    if (early)
        s.before_return = start;
    CHECK(workers.launch(fallback, &s, Transfer::run, &io) == 0);
    if (!early)
        start();
    check_capacity(workers, 3);
    io.release.count_down();
    callback.join();
    CHECK(io.done == 1);
    check_capacity(workers, 4);
}
} // namespace

int main() {
    Workers workers;
    Stream s;
    int done = 0;
    s.rc = -1;
    CHECK(workers.launch(fallback, &s, increment, &done) == -1 && done == 0);
    // The reverse race: the callback has finished but launch is still
    // using the gate. A late error must not transfer ownership back.
    s.before_return = [&] {
        s.sync();
        check_capacity(workers, 3);
    };
    CHECK(workers.launch(fallback, &s, increment, &done) == 0 && done == 1);
    inline_io(workers, false);
    inline_io(workers, true);

    // Both ready transfers must start before the first stream callback.
    Stream a, b;
    Transfer x, y;
    a.ready = b.ready = true;
    CHECK(workers.launch(fallback, &a, Transfer::run, &x) == 0);
    CHECK(workers.launch(fallback, &b, Transfer::run, &y) == 0);
    x.entered.wait();
    y.entered.wait();
    x.release.count_down();
    y.release.count_down();
    a.sync();
    b.sync();
    CHECK(x.done == 1 && y.done == 1);
    return failures != 0;
}
