#pragma once
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace asp {

// A fixed set of threads for one kind of work: do job(i) for every i, and wait until all are done.
class ThreadPool {
 public:
  static constexpr unsigned kMaxThreads = 64;
  // threads: how many work at once, the caller included. 0 = one for each processor.
  explicit ThreadPool(unsigned threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ThreadPool(ThreadPool&&) = delete;
  ThreadPool& operator=(ThreadPool&&) = delete;

  // Every job runs even if another throws; then the first exception is thrown here. Not to be called from inside a job.
  void for_each(std::size_t count, const std::function<void(std::size_t)>& job);
  [[nodiscard]] unsigned size() const { return static_cast<unsigned>(threads_.size()) + 1U; }

 private:
  void worker();
  void drain(std::unique_lock<std::mutex>& lock);

  std::mutex mutex_;
  std::condition_variable wake_, done_;
  const std::function<void(std::size_t)>* job_ = nullptr;
  std::size_t next_ = 0, count_ = 0, unfinished_ = 0;
  std::exception_ptr error_;
  bool stop_ = false;
  std::vector<std::thread> threads_;
};

}  // namespace asp
