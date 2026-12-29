#include "task/sequence_event.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace std::chrono_literals;

namespace {
using Clock = std::chrono::steady_clock;
using task::runtime::SequenceEvent;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void published_before_wait() {
    SequenceEvent ready;
    ready.notify(2);
    const auto started = Clock::now();
    require(ready.wait_until({}, 1, started + 2s),
            "Publication before entering wait was lost");
    require(Clock::now() - started < 500ms,
            "Existing publication waited for a timeout instead of waking immediately");
}

void delayed_old_notification() {
    SequenceEvent ready;
    ready.notify(1);
    // 消费者已读到序号2的数据，但生产者的notify(2)尚未执行。
    std::promise<bool> completed;
    auto result = completed.get_future();
    std::jthread waiter([&](std::stop_token stop) {
        completed.set_value(ready.wait_until(stop, 2, Clock::now() + 2s));
    });
    ready.notify(2);
    ready.notify(1);
    require(result.wait_for(30ms) == std::future_status::timeout,
            "Old/delayed notification duplicated an already-consumed publication");
    ready.notify(3);
    require(result.wait_for(500ms) == std::future_status::ready && result.get(),
            "Next publication failed to wake the waiting sender");
    waiter.join();
}

void publication_between_read_and_wait() {
    SequenceEvent ready;
    std::atomic<std::uint64_t> mailbox{1};
    ready.notify(1);
    std::promise<void> read_done, publish_done;
    auto read = read_done.get_future();
    auto published = publish_done.get_future();
    std::promise<bool> completed;
    auto result = completed.get_future();
    std::jthread consumer([&](std::stop_token stop) {
        const auto consumed = mailbox.load();
        read_done.set_value();
        published.wait();
        const bool woke = ready.wait_until(stop, consumed, Clock::now() + 2s);
        completed.set_value(woke && mailbox.load() == 2);
    });
    const bool input_was_read = read.wait_for(500ms) == std::future_status::ready;
    mailbox = 2;
    ready.notify(2);
    publish_done.set_value();
    require(input_was_read, "Consumer did not read input");
    require(result.wait_for(500ms) == std::future_status::ready && result.get(),
            "Publication between read and wait was lost");
    consumer.join();
}

void actual_thread_notifications() {
    SequenceEvent ready;
    std::atomic<std::uint64_t> mailbox{0};
    std::atomic<std::uint64_t> acknowledged{0};
    std::promise<bool> completed;
    auto result = completed.get_future();
    constexpr std::uint64_t count = 100;
    std::jthread consumer([&](std::stop_token stop) {
        std::uint64_t consumed = 0;
        for (std::uint64_t expected = 1; expected <= count; ++expected) {
            if (!ready.wait_until(stop, consumed, Clock::now() + 2s)) {
                completed.set_value(false);
                return;
            }
            consumed = mailbox.load();
            if (consumed != expected) {
                completed.set_value(false);
                return;
            }
            acknowledged = consumed;
        }
        completed.set_value(true);
    });
    for (std::uint64_t sequence = 1; sequence <= count; ++sequence) {
        mailbox = sequence;
        ready.notify(sequence);
        const auto deadline = Clock::now() + 500ms;
        while (acknowledged != sequence && Clock::now() < deadline)
            std::this_thread::yield();
        require(acknowledged == sequence, "Thread notification was not acknowledged");
    }
    require(result.wait_for(500ms) == std::future_status::ready && result.get(),
            "Notification stream lost or repeated a publication");
    consumer.join();
}

void cancellation_and_heartbeat() {
    SequenceEvent ready;
    std::promise<bool> completed;
    auto result = completed.get_future();
    std::jthread waiter([&](std::stop_token stop) {
        completed.set_value(ready.wait_until(stop, 0, Clock::now() + 10s));
    });
    waiter.request_stop();
    require(result.wait_for(500ms) == std::future_status::ready && !result.get(),
            "Stop token did not cancel an idle input wait");
    waiter.join();
    require(!ready.wait_until({}, 0, Clock::now() + 20ms),
            "Idle heartbeat deadline was incorrectly reported as new data");
}
} // namespace

int main() {
    try {
        published_before_wait();
        delayed_old_notification();
        publication_between_read_and_wait();
        actual_thread_notifications();
        cancellation_and_heartbeat();
        std::cout << "PASS event wakeups, publication/read/wait interleavings, "
                     "old notifications, stop cancellation and heartbeat\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
