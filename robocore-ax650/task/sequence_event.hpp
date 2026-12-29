#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stop_token>

namespace task::runtime {

// 数据必须先发布到 mailbox，再通知同一序号。消费者用已读快照序号等待，
// 即使通知先于 wait，也不会丢唤醒；迟到的旧通知不会重复唤醒已消费的快照。
class SequenceEvent {
  public:
    void notify(std::uint64_t published_sequence) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (published_sequence <= published_sequence_)
                return;
            published_sequence_ = published_sequence;
        }
        changed_.notify_all();
    }

    bool wait_until(std::stop_token stop, std::uint64_t consumed_sequence,
                    std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_until(lock, stop, deadline,
                                   [&] { return published_sequence_ > consumed_sequence; });
    }

  private:
    std::mutex mutex_;
    std::condition_variable_any changed_;
    std::uint64_t published_sequence_ = 0;
};

} // namespace task::runtime
