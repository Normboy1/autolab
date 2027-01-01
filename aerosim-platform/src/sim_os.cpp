#include "asp/sim_os.hpp"

#include <algorithm>
#include <cmath>

namespace asp {

namespace {
constexpr std::uint64_t kNever = ~std::uint64_t{0};
}

bool SimOs::add(const fsw::Task& task) {
  if (count_ >= kTasks || task.period_us == 0 || task.budget_us == 0 || task.begin == nullptr || task.end == nullptr) return false;
  tasks_[count_].task = task;
  tasks_[count_].next = now_ + task.offset_us;
  ++count_;
  return true;
}

void SimOs::slow_down(std::size_t task, double factor) { tasks_.at(task).factor = factor; }

void SimOs::run_to(std::uint64_t time_us) {
  while (true) {
    Entry* run = nullptr;
    std::uint64_t next = kNever;
    for (std::size_t i = 0; i < count_; ++i) {
      Entry& e = tasks_[i];
      while (e.next <= now_) {
        if (e.ready) {
          ++e.stats.missed;  // the job before is still at it: this one is skipped
        } else {
          e.ready = true;
          e.begun = false;
          e.released = e.next;
        }
        e.next += e.task.period_us;
      }
      next = std::min(next, e.next);
      if (e.ready && (run == nullptr || e.task.priority > run->task.priority)) run = &e;
    }
    if (now_ >= time_us) return;
    if (run == nullptr) {
      now_ = std::min(next, time_us);
      continue;
    }
    if (!run->begun) {
      run->begun = true;
      run->left = run->factor > 0.0 ? std::max<std::uint64_t>(1, static_cast<std::uint64_t>(std::llround(run->task.budget_us * run->factor))) : kNever;
      run->task.begin(run->task.arg);
    }
    const std::uint64_t slice = std::min({run->left, next - now_, time_us - now_});
    now_ += slice;
    busy_ += slice;
    if (run->left != kNever) run->left -= slice;
    if (run->left == 0) {
      run->task.end(run->task.arg);
      run->ready = false;
      const auto took = static_cast<std::uint32_t>(now_ - run->released);
      ++run->stats.finished;
      run->stats.worst_us = std::max(run->stats.worst_us, took);
      if (took > run->task.deadline_us) ++run->stats.missed;
    }
  }
}

}  // namespace asp
