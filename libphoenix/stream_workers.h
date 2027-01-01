// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <pthread.h>

namespace phx {

// Dedicated CPU-only workers. The batch pool can run staging hooks that enter
// CUDA, so waiting for that pool from a CUDA callback could deadlock.
// Each slot reuses a Gate whose launch() enqueues the marker and completion
// together. The Gate must report ready only for this specific submission.
template <class Gate>
class StreamWorkers {
    using Function = void (*)(void *);
    using Launch = int (*)(void *, Function, void *);
    enum State { Free, Pending, Inline, Queued, Done, Stop };
    struct Slot {
        Gate gate;
        pthread_t thread{};
        pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
        State state = Free;
        // A callback may finish while the submitter is still using the gate.
        bool launching = false;
        Function fn = nullptr;
        void *arg = nullptr;
    };

    Slot slots[4];
    unsigned count = 0;

    static void *worker(void *p) {
        auto &s = *static_cast<Slot *>(p);
        pthread_mutex_lock(&s.lock);
        for (;;) {
            while (s.state != Queued && s.state != Stop)
                pthread_cond_wait(&s.changed, &s.lock);
            if (s.state == Stop)
                break;
            pthread_mutex_unlock(&s.lock);
            s.fn(s.arg);
            pthread_mutex_lock(&s.lock);
            s.state = Done;
            pthread_cond_broadcast(&s.changed);
        }
        pthread_mutex_unlock(&s.lock);
        return nullptr;
    }

    static void complete(void *p) {
        auto &s = *static_cast<Slot *>(p);
        pthread_mutex_lock(&s.lock);
        // Never wait for a submitter that may still be in the driver.
        // If the worker hasn't taken the job, the stream is ready now.
        if (s.state == Pending) {
            s.state = Inline;
            pthread_mutex_unlock(&s.lock);
            s.fn(s.arg);
            pthread_mutex_lock(&s.lock);
        } else {
            while (s.state != Done)
                pthread_cond_wait(&s.changed, &s.lock);
        }
        s.state = Free;
        pthread_mutex_unlock(&s.lock);
    }

public:
    StreamWorkers() {
        for (auto &s : slots) {
            if (pthread_create(&s.thread, nullptr, worker, &s))
                break;
            ++count;
        }
    }
    StreamWorkers(const StreamWorkers &) = delete;
    StreamWorkers &operator=(const StreamWorkers &) = delete;

    // As with buffer deregistration, callers must drain streams before unload.
    ~StreamWorkers() {
        for (unsigned i = 0; i < count; ++i) {
            auto &s = slots[i];
            pthread_mutex_lock(&s.lock);
            s.state = Stop;
            pthread_cond_signal(&s.changed);
            pthread_mutex_unlock(&s.lock);
            pthread_join(s.thread, nullptr);
            pthread_cond_destroy(&s.changed);
            pthread_mutex_destroy(&s.lock);
        }
    }

    // The marker and completion callback must be one ordered submission.
    // A stream query *before* enqueue cannot establish this dependency.
    int launch(Launch fallback, void *stream, Function fn, void *arg) {
        for (unsigned i = 0; i < count; ++i) {
            auto &s = slots[i];
            pthread_mutex_lock(&s.lock);
            if (s.launching || s.state != Free) {
                pthread_mutex_unlock(&s.lock);
                continue;
            }
            s.launching = true;
            s.state = Pending;
            s.fn = fn;
            s.arg = arg;
            pthread_mutex_unlock(&s.lock);

            bool ready = false;
            int rc = s.gate.launch(stream, complete, &s, &ready);
            pthread_mutex_lock(&s.lock);
            s.launching = false;
            if (s.state != Pending) {
                // The callback has already taken ownership of the job.
                rc = 0;
            } else if (rc) {
                s.state = Free;
            } else if (ready) {
                s.state = Queued;
                pthread_cond_signal(&s.changed);
            }
            pthread_mutex_unlock(&s.lock);
            return rc;
        }
        return fallback(stream, fn, arg);
    }
};
} // namespace phx
